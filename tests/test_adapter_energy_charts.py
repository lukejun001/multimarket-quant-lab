"""Energy-Charts day-ahead power prices against real history. Nothing here is mocked.

The source allows two /price requests a minute, so a cold run makes five requests and waits about two minutes;
the seven-year DE-LU frame is one request and is shared (through the cache) with the example.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.energy_charts import LICENCE, hourly_from_native
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread
from mqlab.types import DataKind

pytestmark = pytest.mark.live

TZ = "Europe/Berlin"
WINDOW = dict(start="2019-01-01", end="2026-01-01", interval="1h")      # the example's window: same cache file


def utc(text):
    return pd.Timestamp(text, tz="UTC")


def local(text):
    return pd.Timestamp(text, tz=TZ)


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("energy_charts")


@pytest.fixture(scope="module")
def de(adapter):
    return adapter.history("DE-LU", "curve", **WINDOW)


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_energy_charts", Path(__file__).resolve().parents[1] / "examples" / "energy_charts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    august, switch = result.checks
    assert august["rows"] == 744 and august["first_ts"].startswith("2022-08-01T00:00") and august["last_ts"].startswith("2022-08-31T23:00")
    assert switch["rows"] == 246 and switch["first_ts"].startswith("2025-09-29T00:00") and switch["last_ts"].startswith("2025-10-02T23:45")


def test_hourly_curve_is_canonical_and_complete_with_23_and_25_hour_days(de):
    assert isinstance(de.index, pd.DatetimeIndex) and str(de.index.tz) == "UTC" and de.index.name == "ts"
    assert de.index.is_monotonic_increasing and de.index.is_unique and de["day_ahead"].notna().all()
    assert len(de) == 2557 * 24 == de.attrs["manifest"]["rows"] and de.attrs["manifest"]["sha256"]
    assert de.index[0] == utc("2019-01-01") and de.index[-1] == utc("2025-12-31 23:00")                  # end is exclusive
    assert (de.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()                            # no gap in seven years
    assert (de["day_ahead"] < 0).any()                                                                   # the series is signed
    per_day = de.groupby(de.index.tz_convert(TZ).tz_localize(None).normalize()).size().iloc[1:-1]        # drop the two partial edge days
    last_sunday = lambda year, month: max(d for d in pd.date_range(f"{year}-{month:02d}-01", periods=31) if d.month == month and d.weekday() == 6)
    short = {last_sunday(y, 3) for y in range(2019, 2026)}
    long = {last_sunday(y, 10) for y in range(2019, 2026)}
    assert set(per_day.index[per_day == 23]) == short and set(per_day.index[per_day == 25]) == long
    assert (per_day.drop(list(short | long)) == 24).all()


def test_change_from_hourly_to_quarter_hourly_is_explicit(adapter, de):
    switch = utc("2025-09-30 22:00")       # delivery day 2025-10-01 in CEST
    assert (de.loc[de.index < switch, "resolution_minutes"] == 60).all() and (de.loc[de.index >= switch, "resolution_minutes"] == 15).all()
    native = adapter.history("FR", "curve", "2025-09-29", "2025-10-03", "native")                        # the verify window (cached by verify)
    before, after = native[native.index < switch], native[native.index >= switch]
    assert len(before) == 46 and (before["resolution_minutes"] == 60).all() and (before.index.minute == 0).all()
    assert len(after) == 200 and (after["resolution_minutes"] == 15).all() and (after.index.to_series().diff().dropna() == pd.Timedelta("15min")).all()
    hourly = hourly_from_native(native)
    assert len(hourly) == 96 and (hourly.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    assert hourly.loc[switch, "day_ahead"] == pytest.approx(after["day_ahead"].iloc[:4].mean())
    assert hourly_from_native(native.drop(after.index[1])).index.isin([switch]).sum() == 0               # an incomplete hour is dropped, not estimated
    quarters = adapter.history("FR", "curve", "2025-09-30", "2025-10-02", "15m")
    assert len(quarters) == 104 and quarters.index[0] == switch and (quarters["resolution_minutes"] == 15).all()


def test_prices_reproduce_facts_on_public_record(adapter, de):
    """Published figures for the German zone, none of which the adapter knows about."""
    price = de["day_ahead"].tz_convert(TZ)
    # The 2022 energy crisis: the August 2022 average was about 465 EUR/MWh, against a 2020 average of 30.47 EUR/MWh.
    assert price["2022-08-01":"2022-08-31"].mean() == pytest.approx(465.18, abs=0.5)
    assert price["2020-01-01":"2020-12-31"].mean() == pytest.approx(30.47, abs=0.05)
    # Hours with a negative price per year, as reported by the regulator's market data platform.
    negative = (price < 0).groupby(price.index.year).sum()
    assert {y: int(negative[y]) for y in (2019, 2020, 2023, 2024)} == {2019: 211, 2020: 298, 2023: 301, 2024: 457}
    # Sunday 2 July 2023, 14:00-15:00: the auction cleared at the harmonised floor of -500 EUR/MWh.
    assert price[local("2023-07-02 14:00")] == -500.0 and price.min() == -500.0
    # Sunny, windy public holidays: Labour Day 2024 and Whit Sunday 2023 both had hours far below zero around midday.
    for day in ("2024-05-01", "2023-05-28"):
        assert (price[day] < 0).sum() >= 6 and price[day].idxmin().hour in range(11, 16) and price[day].min() < -100
    # The windless evening of 12 December 2024, 17:00-18:00: 936.28 EUR/MWh.
    assert price[local("2024-12-12 17:00")] == pytest.approx(936.28) and price["2024-01-01":"2025-12-31"].idxmax() == local("2024-12-12 17:00")
    # A second zone: France, Monday 4 April 2022, 08:00-09:00, cleared at 2987.78 EUR/MWh (cold snap, nuclear outages).
    fr = adapter.fetch("FR", DataKind.CURVE, utc("2022-04-03 22:00"), utc("2022-04-04 22:00"), "native")
    assert len(fr) == 24 and fr.attrs["allow_nonpositive"] and fr.attrs["license"] == LICENCE
    assert fr["day_ahead"].idxmax() == utc("2022-04-04 06:00") and fr["day_ahead"].max() == pytest.approx(2987.78)


def test_only_cc_by_zones_are_served_and_metadata_and_costs_are_real(adapter):
    inst = adapter.instrument("DE-LU")
    assert (inst.market_type.value, inst.quote, inst.base, inst.tradable) == ("power", "EUR", "MWh", False)
    assert inst.meta["license"] == LICENCE and "CC BY 4.0" in LICENCE and "SMARD" in inst.meta["attribution"]
    listed = {i.symbol for i in adapter.list_instruments(all=True)}
    assert len(listed) == 16 and {"DE-LU", "FR"} <= listed and not {"ES", "SE3", "IT-South"} & listed
    for restricted in ("ES", "SE3"):                              # "private and internal use only" at the source: refused without a request
        with pytest.raises(KeyError, match="CC BY 4.0"):
            adapter.instrument(restricted)
        with pytest.raises(KeyError, match="CC BY 4.0"):
            adapter.fetch(restricted, DataKind.CURVE, utc("2024-05-01"), utc("2024-05-02"), "1h")
    cost = adapter.cost_model(inst)
    assert 0.01 <= cost.fee_per_unit <= 0.2 and cost.sources and "ESTIMATE" in cost.notes
    assert "individual cannot trade" in adapter.limitations[inst.market_type]


def test_storage_backtest_charges_costs_and_never_looks_ahead(adapter, de, example):
    actual = example.day_matrix(de)
    forecast = example.forecast_matrix(actual)
    day = pd.Timestamp("2023-07-02")
    # The forecast for a day depends only on earlier days: wreck that day and everything after it, and nothing moves.
    wrecked = actual.copy()
    wrecked.loc[day:] = wrecked.loc[day:] * -3.0 + 1000.0
    pd.testing.assert_frame_equal(example.forecast_matrix(wrecked).loc[:day], forecast.loc[:day])
    pd.testing.assert_frame_equal(example.forecast_matrix(actual.loc[:day]), forecast.loc[:day], check_freq=False)
    entry, settle, quantity, chosen = example.legs(forecast, actual)
    w_entry, _, _, w_chosen = example.legs(example.forecast_matrix(wrecked), wrecked)
    upto = chosen.index <= day.tz_localize(TZ).tz_convert("UTC")
    pd.testing.assert_frame_equal(chosen[upto], w_chosen[w_chosen.index <= day.tz_localize(TZ).tz_convert("UTC")])    # same hours chosen
    assert (chosen.filter(regex="^charge").max(axis=1) < chosen.filter(regex="^discharge").min(axis=1)).all()         # charge strictly before discharge
    # On 2 July 2023 the hours came from four earlier Sundays, and were settled at the real prices of that day.
    row = chosen.loc[day.tz_localize(TZ).tz_convert("UTC")]
    assert entry.loc[row.name, "mwh_1"] == actual.loc[day, row["charge_1"]]
    assert settle.loc[row.name, "mwh_2"] == pytest.approx(example.EFFICIENCY * actual.loc[day, row["discharge_2"]])

    costs = adapter.cost_model(adapter.instrument("DE-LU")).with_(fee_per_unit=5.0925)
    net = run_spread(entry, settle, quantity, costs, capital=example.CAPITAL, periods_per_year=365.0)
    free = run_spread(entry, settle, quantity, ZERO, capital=example.CAPITAL, periods_per_year=365.0)
    assert net.engine == "spread" and net.metrics["n_periods"] == len(entry) == 2535 and net.n_trades == 2 * 2535
    assert net.costs["fees"] == pytest.approx(5.0925 * 2 * 2535) and free.costs["fees"] == 0.0
    assert net.metrics["total_pnl"] == pytest.approx(free.metrics["total_pnl"] - net.costs["fees"])
    assert np.isfinite(net.metrics["pnl_per_unit"])

    summary = example.main()
    comparison = summary["comparison"]
    assert summary["engines"] == ["spread"] and summary["metrics"]["n_periods"] == 2535 and summary["costs"]["fees"] > 0
    assert summary["metrics"]["total_pnl"] == pytest.approx(net.metrics["total_pnl"])
    assert comparison["no_look_ahead_net"]["total_pnl_eur"] < comparison["no_look_ahead_no_fees_no_degradation"]["total_pnl_eur"]
    assert comparison["no_look_ahead_net"]["total_pnl_eur"] < comparison["perfect_foresight_net_UPPER_BOUND_NOT_ACHIEVABLE"]["total_pnl_eur"]
