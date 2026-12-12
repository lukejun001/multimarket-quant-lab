"""Elexon GB market index and system (imbalance) prices against real history. Nothing here is mocked.

System prices cost one request per settlement day, so the tests share one cached month (January 2021, 32 requests on a
cold run) and two single clock-change days; a cold run makes about 40 requests in total.
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread
from mqlab.types import DataKind

pytestmark = pytest.mark.live

HALF_HOUR = pd.Timedelta("30min")


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("elexon")


@pytest.fixture(scope="module")
def january(adapter):
    return adapter.history("GB", "curve", "2021-01-01", "2021-02-01", "30m")


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_elexon", Path(__file__).resolve().parents[1] / "examples" / "elexon.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    both, index_only = result.checks
    assert both["rows"] == 144 and both["first_ts"].startswith("2021-01-07T00:00") and both["last_ts"].startswith("2021-01-09T23:30")
    assert index_only["rows"] == 31 * 48 and index_only["first_ts"].startswith("2023-10-01T00:00") and index_only["last_ts"].startswith("2023-10-31T23:30")


def test_curve_is_canonical_and_complete(january):
    df = january
    assert isinstance(df.index, pd.DatetimeIndex) and str(df.index.tz) == "UTC" and df.index.name == "ts"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert {"market_index", "market_index_volume", "system_price", "net_imbalance_volume", "settlement_period", "settlement_date"} <= set(df.columns)
    assert len(df) == 31 * 48 == df.attrs["manifest"]["rows"] and df.attrs["manifest"]["sha256"]
    assert df.index[0] == utc("2021-01-01") and df.index[-1] == utc("2021-01-31 23:30")                 # end is exclusive
    assert (df.index.to_series().diff().dropna() == HALF_HOUR).all()
    assert (df.groupby("settlement_date").size() == 48).all()
    assert (df["settlement_period"] == df.index.hour * 2 + df.index.minute // 30 + 1).all()             # January: UK time is UTC
    # Gaps in the source stay gaps: one system price is missing at the source (7 January, period 21); nothing is filled.
    assert df["system_price"].isna().sum() == 1 and pd.isna(df.loc[utc("2021-01-07 10:00"), "system_price"])
    assert df["market_index"].notna().sum() >= 1470 and (df["market_index_volume"].dropna() >= 0).all()
    assert df.loc[df["market_index_volume"] == 0, "market_index"].isna().all()                          # no volume: no index, never a zero price


def test_settlement_days_have_48_periods_and_46_or_50_on_clock_change_days(adapter):
    spring = adapter.history("GB-SYS", "curve", "2021-03-28T00:00Z", "2021-03-28T23:00Z", "30m")       # UK local day 28 March 2021 (clocks forward)
    assert len(spring) == 46 and list(spring["settlement_period"]) == list(range(1, 47)) and set(spring["settlement_date"]) == {"2021-03-28"}
    autumn = adapter.history("GB-SYS", "curve", "2021-10-30T23:00Z", "2021-11-01T00:00Z", "30m")       # UK local day 31 October 2021 (clocks back)
    assert len(autumn) == 50 and list(autumn["settlement_period"]) == list(range(1, 51)) and set(autumn["settlement_date"]) == {"2021-10-31"}
    assert (autumn.index.to_series().diff().dropna() == HALF_HOUR).all()
    october = adapter.history("GB-MID", "curve", "2023-10-01", "2023-11-01", "30m")                    # the verify window (cached by verify)
    per_day = october.groupby("settlement_date").size()
    assert per_day["2023-10-29"] == 50 and october.loc[october["settlement_date"] == "2023-10-29", "settlement_period"].max() == 50
    assert (per_day.drop(["2023-10-01", "2023-10-29"]) == 48).all() and per_day["2023-10-01"] == 46    # the UTC window starts an hour into 1 October (BST)


def test_prices_reproduce_documented_events(january):
    """Friday 8 January 2021: tight margins, and the System Price reached GBP 4,000/MWh for the 19:00-20:00 hour
    (settlement periods 39 and 40), at the time the highest since the single price began."""
    df = january
    day = df[df["settlement_date"] == "2021-01-08"]
    peak = day[day["system_price"] == day["system_price"].max()]
    assert day["system_price"].max() == 4000.0 and list(peak["settlement_period"]) == [39, 40]
    assert list(peak.index) == [utc("2021-01-08 19:00"), utc("2021-01-08 19:30")] and (peak["net_imbalance_volume"] > 0).all()   # system short
    assert df["system_price"].max() == 4000.0 and df["system_price"].idxmax() == utc("2021-01-08 19:00")
    assert day["market_index"].max() == pytest.approx(830.0, abs=1.0) and day["market_index"].idxmax() == utc("2021-01-08 17:00")
    # The two prices are separate series that describe the same market: over the month they agree on average.
    both = df.dropna(subset=["market_index", "system_price"])
    assert len(both) >= 1470
    assert 0.85 < both["system_price"].mean() / both["market_index"].mean() < 1.15
    assert 0.80 < both["system_price"].median() / both["market_index"].median() < 1.25
    assert both["market_index"].corr(both["system_price"], method="spearman") > 0.5
    assert 30 < both["market_index"].median() < 120                                                    # GBP/MWh, winter 2021


def test_instrument_metadata_and_cost_model_are_real(adapter):
    inst = adapter.instrument("GB")
    assert (inst.market_type.value, inst.quote, inst.base, inst.tradable) == ("power", "GBP", "MWh", False)
    assert "Elexon Limited" in inst.meta["attribution"] and inst.meta["license_url"].startswith("https://www.elexon.co.uk/")
    assert {i.symbol for i in adapter.list_instruments()} == {"GB", "GB-MID", "GB-SYS"}
    cost = adapter.cost_model(inst)
    assert 0.01 <= cost.fee_per_unit <= 0.5 and cost.slippage_bps > 0 and cost.sources and "ESTIMATE" in cost.notes and "BSUoS" in cost.notes
    assert "individual cannot trade" in adapter.limitations[inst.market_type]
    with pytest.raises(ValueError, match="one request per settlement day"):
        adapter.fetch("GB", DataKind.CURVE, utc("2019-01-01"), utc("2021-01-01"), "30m")               # refused before any system-price request
    with pytest.raises(KeyError):
        adapter.instrument("FR")


def test_spread_backtest_charges_costs_and_never_looks_ahead(adapter, january, example):
    quantity = example.quantity(january)
    assert set(quantity.unique()) <= {-1.0, 0.0, 1.0} and (quantity != 0).sum() > 500
    assert quantity[quantity != 0].index[0] == utc("2021-01-15")                                        # 14 earlier settlement days are needed
    # The decision for a day uses earlier days only: wreck that day and everything after it, and nothing up to it moves.
    cut = utc("2021-01-22")
    day_after = cut + pd.Timedelta(days=1)
    wrecked = january.copy()
    wrecked.loc[wrecked.index >= cut, "system_price"] = -5000.0
    wrecked.loc[wrecked.index >= cut, "market_index"] = 5000.0
    again = example.quantity(wrecked)
    pd.testing.assert_series_equal(again[again.index < day_after], quantity[quantity.index < day_after])
    assert (again[again.index >= day_after] == -1.0).mean() > 0.9                                       # and later days do react to it

    costs = adapter.cost_model(adapter.instrument("GB"))
    args = dict(capital=example.CAPITAL, periods_per_year=example.PERIODS_PER_YEAR)
    net = run_spread(january["market_index"], january["system_price"], quantity, costs, **args)
    free = run_spread(january["market_index"], january["system_price"], quantity, ZERO, **args)
    assert net.engine == "spread" and net.metrics["n_periods"] == 1488 and 500 < net.n_trades <= (quantity != 0).sum()
    assert net.costs["fees"] == pytest.approx(0.05 * net.metrics["units_traded"]) and net.costs["spread_slippage_impact"] > 0
    assert net.metrics["total_pnl"] == pytest.approx(free.metrics["total_pnl"] - net.costs["fees"] - net.costs["spread_slippage_impact"])
    assert net.metrics["total_pnl"] < free.metrics["total_pnl"] and net.metrics["worst_period_pnl"] < 0
    traded = (quantity != 0) & january["market_index"].notna() & january["system_price"].notna()
    expected = (quantity * (january["system_price"] - january["market_index"]))[traded].sum()
    assert free.metrics["gross_pnl"] == pytest.approx(expected)
