"""NYISO zonal LBMPs against the real monthly archives. Nothing here is mocked.

The 2022-2023 N.Y.C. window is the one the example uses, so it is downloaded once and then served from the cache.
"""
import io
import runpy
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.base import AdapterUnavailable
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread
from mqlab.http import http

pytestmark = pytest.mark.live

TZ = "America/New_York"
WINDOW = ("2022-01-01T05:00", "2024-01-01T05:00")          # 2022-01-01 00:00 EST .. 2024-01-01 00:00 EST
YEAR_2022 = ("2022-01-01T05:00", "2023-01-01T05:00")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nyiso.py"


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("nyiso")


@pytest.fixture(scope="module")
def curve(adapter):
    return adapter.history("N.Y.C.", "curve", *WINDOW, "1h")


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(EXAMPLE), run_name="mqlab_example")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    hourly, native = result.checks
    assert hourly["rows"] == 30 * 24 and hourly["first_ts"].startswith("2022-11-01T00:00") and hourly["last_ts"].startswith("2022-11-30T23:00")
    assert native["rows"] >= 3 * 288 and native["first_ts"].startswith("2022-03-12T00:00") and native["last_ts"].startswith("2022-03-14T23:55")


def test_hourly_curve_is_complete_and_in_utc(curve):
    assert list(curve.columns) == ["day_ahead", "real_time"] and curve.attrs["allow_nonpositive"] is True
    assert isinstance(curve.index, pd.DatetimeIndex) and str(curve.index.tz) == "UTC" and curve.index.name == "ts"
    assert len(curve) == 2 * 8760 and curve.index[0] == utc(WINDOW[0]) and curve.index[-1] == utc("2024-01-01T04:00")
    assert curve.index.equals(pd.date_range(curve.index[0], curve.index[-1], freq="h", name="ts"))     # no hour missing, none repeated
    assert curve.notna().all().all()
    assert curve.attrs["manifest"]["rows"] == len(curve) and curve.attrs["manifest"]["sha256"]


def test_local_days_have_24_hours_except_the_daylight_saving_days(curve):
    local = curve.index.tz_convert(TZ)
    hours = pd.Series(1, index=local).groupby(local.date).sum()
    odd = {str(day): int(n) for day, n in hours.items() if n != 24}
    assert odd == {"2022-03-13": 23, "2022-11-06": 25, "2023-03-12": 23, "2023-11-05": 25}
    assert len(hours) == 730


def test_daylight_saving_hours_land_on_the_right_utc_instants(adapter):
    """Expected prices were read off NYISO's own daily CSVs by hand. The files have no repeated-hour flag: on the
    fall-back day "01:00" is listed twice and only row order tells the EDT hour from the EST hour."""
    fall = adapter.history("N.Y.C.", "curve", "2021-11-07T04:00", "2021-11-07T09:00", "1h")
    # 00:00 EDT = 04:00Z, 01:00 EDT = 05:00Z, 01:00 EST (second listing) = 06:00Z, 02:00 EST = 07:00Z, 03:00 EST = 08:00Z
    assert fall["day_ahead"].tolist() == [61.65, 58.36, 65.42, 60.06, 58.58]
    assert fall["real_time"].tolist()[:4] == [59.57, 86.34, 64.16, 41.08]
    assert list(fall.index) == list(pd.date_range("2021-11-07T04:00", periods=5, freq="h", tz="UTC"))
    spring = adapter.history("N.Y.C.", "curve", "2021-03-14T05:00", "2021-03-14T08:00", "1h")
    # 00:00 EST = 05:00Z, 01:00 EST = 06:00Z, then 03:00 EDT = 07:00Z (the 02:00 hour does not exist)
    assert spring["day_ahead"].tolist() == [25.51, 24.00, 22.16] and spring["real_time"].tolist() == [22.93, 20.29, 15.05]


@pytest.mark.parametrize("start, end, minutes_per_local_day", [
    ("2022-11-05T04:00", "2022-11-08T05:00", [1440.0, 1500.0, 1440.0]),      # around the 25-hour day, 6 Nov 2022
    ("2022-03-12T05:00", "2022-03-15T04:00", [1440.0, 1380.0, 1440.0]),      # around the 23-hour day, 13 Mar 2022
])
def test_five_minute_series_rebuilds_nyisos_integrated_hourly_price(adapter, curve, start, end, minutes_per_local_day):
    """Two separately published NYISO files must agree: time-weighting the RTD intervals (stamped at their END in the
    source) over each hour reproduces the hourly time-weighted/integrated LBMP (stamped at the hour's BEGINNING).
    A one-interval or one-hour slip in either conversion, or a wrong pass through the repeated hour, breaks this."""
    native = adapter.history("N.Y.C.", "curve", start, end, "5m")
    assert list(native.columns) == ["real_time", "minutes"] and native.attrs["allow_nonpositive"] is True
    assert native.index.is_monotonic_increasing and native.index.is_unique and native.attrs["duplicate_stamps_resolved_keep_last"] == 0
    assert native.index[0] == utc(start) and (native["minutes"] > 0).all() and native["minutes"].max() <= 15
    assert (native["minutes"].round(6) == 5.0).mean() > 0.9                    # nominally 5 minutes; corrective runs are shorter, and the
    #                                                                            source skips a stamp now and then (a real 10-minute interval
    #                                                                            at 23:05 EDT on 5 Nov 2022) - the weighting below covers both
    ends = native.index + pd.to_timedelta(native["minutes"].to_numpy(), unit="m")
    assert np.abs((ends[:-1] - native.index[1:]).total_seconds()).max() < 1e-3  # intervals tile time: each starts where the last ended
    local = native.index.tz_convert(TZ)
    assert native["minutes"].groupby(local.date).sum().round(6).tolist() == minutes_per_local_day
    hour = native.index.floor("h")
    weighted = (native["real_time"] * native["minutes"]).groupby(hour).sum() / native["minutes"].groupby(hour).sum()
    assert native["minutes"].groupby(hour).sum().round(6).eq(60.0).all() and len(weighted) == sum(minutes_per_local_day) / 60
    published = curve.loc[weighted.index, "real_time"]
    assert (weighted - published).abs().max() < 0.0051                         # agreement to NYISO's rounding (cents)
    assert (native["real_time"].groupby(hour).mean() - published).abs().max() > 0.05   # a plain mean of the prints is NOT the settlement price


def test_monthly_averages_track_nyisos_official_2022_figures(adapter):
    """Independent check on levels and month attribution. NYISO's monthly report to its Management Committee
    (CEO/COO report, January 2023, 'Market Performance Highlights') lists the 2022 monthly average LBMP in $/MWh.
    That figure is statewide and LOAD-weighted (day-ahead plus balancing energy), so a plain average over the 11
    zones and all hours must sit a little below it — every month — and move with it."""
    reported = [134.79, 94.06, 56.78, 56.46, 70.60, 76.72, 99.47, 108.85, 78.91, 53.11, 52.47, 110.17]
    zones = [i.symbol for i in adapter.list_instruments()]
    day_ahead = pd.DataFrame({z: adapter.history(z, "curve", *YEAR_2022, "1h")["day_ahead"] for z in zones})
    assert day_ahead.shape == (8760, 11) and day_ahead.notna().all().all()
    local = day_ahead.tz_convert(TZ)
    ours = local.groupby(local.index.month).mean()
    ratio = ours.mean(axis=1).to_numpy() / np.array(reported)
    assert ratio.min() > 0.80 and ratio.max() < 0.97, ratio
    assert np.corrcoef(ours.mean(axis=1).to_numpy(), reported)[0, 1] > 0.99
    city = ours["N.Y.C."].to_numpy() / np.array(reported)                      # the biggest load zone alone is within 15 % every month
    assert np.abs(city - 1).max() < 0.15 and abs(city.mean() - 1) < 0.05, city


def test_winter_storm_elliott_is_the_real_time_extreme(curve):
    """December 2022: NYISO's report gives the month's peak load on 24 December and a monthly LBMP of $110.17 against
    $52.47 in November. In the data the real-time price peaks on the morning of 24 December local time."""
    rt, da = curve["real_time"], curve["day_ahead"]
    assert rt.idxmax() == utc("2022-12-24T12:00") and rt.max() == pytest.approx(3121.07)     # 07:00-08:00 EST on 24 December
    assert rt.idxmax().tz_convert(TZ).strftime("%Y-%m-%d %H:%M") == "2022-12-24 07:00"
    local_day = rt.groupby(rt.index.tz_convert(TZ).date).mean()
    assert str(local_day.idxmax()) == "2022-12-24" and local_day.max() > 800
    assert da[utc("2022-12-24T12:00")] < 250                                   # the day-ahead market did not see it coming
    december = (curve.index >= utc("2022-12-01T05:00")) & (curve.index < utc("2023-01-01T05:00"))
    november = (curve.index >= utc("2022-11-01T04:00")) & (curve.index < utc("2022-12-01T05:00"))
    assert rt[december].mean() > da[december].mean() > 1.5 * da[november].mean()


def test_negative_prices_exist_and_survive_the_round_trip(adapter):
    north = adapter.history("NORTH", "curve", *YEAR_2022, "1h")                # Zone D: wind and hydro behind a constraint
    assert (north["real_time"] < 0).sum() > 500 and (north["day_ahead"] < 0).sum() >= 1 and north["real_time"].min() < -100
    again = adapter.history("NORTH", "curve", *YEAR_2022, "1h")                # read back from the parquet cache
    assert again.attrs["manifest"]["cache"] == "hit" and again.attrs["allow_nonpositive"] is True
    pd.testing.assert_frame_equal(again, north)
    worst = north["real_time"].idxmin()
    native = adapter.history("NORTH", "curve", worst, worst + pd.Timedelta("1h"), "5m")
    weighted = (native["real_time"] * native["minutes"]).sum() / native["minutes"].sum()
    assert native["minutes"].sum() == pytest.approx(60.0) and native["real_time"].min() < 0
    assert weighted == pytest.approx(north.loc[worst, "real_time"], abs=0.0051)


def test_instruments_and_cost_model_are_explicit(adapter):
    zones, everything = adapter.list_instruments(), adapter.list_instruments(all=True)
    assert len(zones) == 11 and len(everything) == 15 and all(i.meta["node_type"] == "load_zone" for i in zones)
    archive = zipfile.ZipFile(io.BytesIO(http.get_bytes("http://mis.nyiso.com/public/csv/damlbmp/20220101damlbmp_zone_csv.zip")))
    listed = pd.read_csv(io.BytesIO(archive.read("20220101damlbmp_zone.csv")))[["Name", "PTID"]].drop_duplicates()
    assert {i.symbol: i.meta["ptid"] for i in everything} == dict(zip(listed["Name"], listed["PTID"].astype(int)))   # NYISO's own names and ids
    city, proxy = adapter.instrument("N.Y.C."), adapter.instrument("PJM")
    assert (city.market_type.value, city.settlement, city.quote, city.base, city.tradable) == ("power", "cash", "USD", "MWh", True)
    assert city.meta["price_unit"] == "USD/MWh" and city.meta["zone_letter"] == "J" and city.id == "nyiso:N.Y.C."
    assert city.meta["buy_and_hold"] is False and city.meta["storable"] is False and "cannot be stored" in city.meta["note"]
    assert proxy.meta["node_type"] == "external_proxy" and proxy.tradable is False and proxy.settlement == "none"
    cost = adapter.cost_model(city)
    assert cost.fee_per_unit == 0.1333 and cost.fee(40.0, 100.0) == pytest.approx(13.33) and cost.sources
    assert "PUBLISHED FACT" in cost.notes and "ESTIMATE" in cost.notes and "COLLATERAL" in cost.notes
    assert "market-participant" in adapter.limitations[city.market_type] and adapter.fidelity == "settlement"
    with pytest.raises(KeyError):
        adapter.instrument("NYC")
    with pytest.raises(AdapterUnavailable):
        adapter.live_quote("N.Y.C.")


def test_spread_backtest_charges_the_schedule_1_rate(curve, adapter, example):
    cost = adapter.cost_model(adapter.instrument("N.Y.C."))
    quantity = example["virtual_quantities"](curve)
    assert set(np.unique(quantity)) <= {-1.0, 0.0, 1.0} and (quantity != 0).sum() > 16000
    net = run_spread(curve["day_ahead"], curve["real_time"], quantity, cost, periods_per_year=8760.0)
    free = run_spread(curve["day_ahead"], curve["real_time"], quantity, ZERO, periods_per_year=8760.0)
    assert net.engine == "spread" and net.metrics["n_periods"] == len(curve) and net.n_trades == int((quantity != 0).sum())
    assert net.costs["fees"] == pytest.approx(0.1333 * quantity.abs().sum()) and free.costs["fees"] == 0
    assert net.metrics["total_pnl"] == pytest.approx(free.metrics["total_pnl"] - net.costs["fees"])
    assert net.metrics["gross_pnl"] == pytest.approx((quantity * (curve["real_time"] - curve["day_ahead"])).sum())
    summary = example["main"]()                                                # the reproducible example itself, on the same cached data
    assert summary["engines"] == ["spread"] and summary["metrics"]["n_periods"] == 17520 and summary["costs"]["fees"] > 0
    assert summary["headline"]["total_pnl_usd"] == pytest.approx(net.metrics["total_pnl"])
    long_, short_ = summary["comparison"]["always_long_da_net"], summary["comparison"]["always_short_da_net"]
    assert long_["gross_pnl_usd"] == pytest.approx(-short_["gross_pnl_usd"]) and long_["mwh_traded"] == 17520


def test_quantities_for_day_d_do_not_use_day_d_minus_1_or_later(curve, example):
    """Remove every price from local day D-1 onward (day D keeps only its empty rows): the quantities for D must not move."""
    decide = example["virtual_quantities"]
    full = decide(curve)
    local_day = pd.DatetimeIndex(curve.index.tz_convert(TZ).tz_localize(None).normalize())
    days = pd.to_datetime(["2022-02-20", "2022-03-13", "2022-03-14", "2022-07-04", "2022-11-06", "2022-11-07", "2022-12-24", "2023-06-01", "2023-12-31"])
    for day in days:
        on_day = local_day == day
        history_only = curve[local_day < day - pd.Timedelta(days=1)]
        blank_day = pd.DataFrame(np.nan, index=curve.index[on_day], columns=curve.columns)
        cut = decide(pd.concat([history_only, blank_day]))
        pd.testing.assert_series_equal(cut[cut.index.isin(curve.index[on_day])], full[on_day], check_freq=False)
        assert full[on_day].abs().sum() > 0                                    # the rule really was in the market that day
    # The rule does respond to the last day it is allowed to see (D-2), and not to D-1.
    day = pd.Timestamp("2023-06-01")
    seen, unseen = local_day == day - pd.Timedelta(days=2), local_day == day - pd.Timedelta(days=1)
    poisoned = curve.copy()
    poisoned.loc[seen, "real_time"] = poisoned.loc[seen, "day_ahead"] + 1e6     # an absurd D-2 must flip day D to long everywhere
    assert (decide(poisoned)[local_day == day] == 1.0).all()
    poisoned = curve.copy()
    poisoned.loc[unseen, "real_time"] = poisoned.loc[unseen, "day_ahead"] + 1e6  # the same shock on D-1 must not reach day D
    pd.testing.assert_series_equal(decide(poisoned)[local_day == day], full[local_day == day])
