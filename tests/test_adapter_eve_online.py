"""EVE Online regional markets against the real ESI API. Nothing here is mocked.

ESI keeps a rolling window of about 13.5 months of daily history, so the fixed windows below (2026) age out about a
year after they were written and then need moving forward; that is a property of the source, stated in the adapter.
"""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.eve_online import BROKER_FEE_BASE, JITA_4_4, PLEX, SALES_TAX_BASE, sales_tax
from mqlab.types import DataKind
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

TRITANIUM, PYERITE, MEGACYTE = "10000002:34", "10000002:35", "10000002:40"


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("eve_online")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    tritanium, plex = result.checks
    assert tritanium["rows"] == 304 and tritanium["first_ts"].startswith("2026-01-01") and tritanium["last_ts"].startswith("2026-10-31")
    assert plex["rows"] == 153 and plex["first_ts"].startswith("2026-06-01") and plex["last_ts"].startswith("2026-10-31")


def test_daily_bars_are_complete_and_follow_the_documented_rule(adapter):
    df = adapter.history(TRITANIUM, "bars", "2026-03-01", "2026-09-01", "1d")
    assert_canonical_bars(df, min_rows=184)
    assert len(df) == 184 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()        # no gaps, no duplicates
    assert df.index[0] == pd.Timestamp("2026-03-01", tz="UTC") and df.index[-1] == pd.Timestamp("2026-08-31", tz="UTC")   # end is exclusive
    assert (df["open"] == df["close"]).all() and (df["close"] == df["average"]).all()                   # no true open/close: both are the average
    assert (df["low"] <= df["average"]).all() and (df["average"] <= df["high"]).all()
    assert (df["volume"] > 1e9).all() and (df["order_count"] > 100).all()                               # billions of units of Tritanium a day
    assert 1.0 < df["close"].min() and df["close"].max() < 20.0                                         # a few ISK per unit


def test_liquid_types_trade_every_day_with_positive_volume(adapter):
    for symbol in (PLEX, PYERITE, MEGACYTE):
        df = adapter.history(symbol, "bars", "2026-03-01", "2026-09-01", "1d")
        assert len(df) == 184 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all(), symbol   # no missing days
        assert (df["volume"] > 0).all() and (df[["open", "high", "low", "close"]] > 0).all().all(), symbol


def test_the_rolling_window_is_about_thirteen_months_of_completed_days(adapter):
    df = adapter.fetch(TRITANIUM, DataKind.BARS, None, None, "1d")
    assert 380 <= len(df) <= 460 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()
    assert df.index[-1] < pd.Timestamp.now(tz="UTC").normalize()                                        # today's unfinished day is never served
    with pytest.raises(ValueError, match="no market history"):
        adapter.fetch("10000002:44992", DataKind.BARS, None, None, "1d")                                # PLEX does not trade in The Forge


def test_live_order_book_brackets_the_latest_daily_average(adapter):
    """Independent property: the live book (a different ESI endpoint, built from open orders) must sit around the latest daily
    average from the history endpoint (built from completed trades). The average is one to two days old, hence the 15 % band."""
    for symbol, scope in ((TRITANIUM, "Jita IV - Moon 4 - Caldari Navy Assembly Plant"), (PLEX, "region")):
        quote = adapter.live_quote(symbol)
        average = float(adapter.fetch(symbol, DataKind.BARS, pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10), None, "1d")["close"].iloc[-1])
        assert quote["source"] == "book" and quote["scope"] == scope
        assert 0 < quote["bid"] < quote["ask"] and quote["ask"] / quote["bid"] < 1.15, quote              # a real two-sided market, a few percent wide
        assert quote["bid"] * 0.85 <= average <= quote["ask"] * 1.15, (symbol, quote, average)
        assert quote["bid_size"] > 0 and quote["ask_size"] > 0
    book = adapter.order_book(TRITANIUM)
    assert {"price", "volume_remain", "is_buy_order", "location_id"} <= set(book.columns) and (book["location_id"] == JITA_4_4).sum() > 20


def test_instrument_metadata_and_fees_are_the_games(adapter):
    trit, plex = adapter.instrument(TRITANIUM), adapter.instrument(PLEX)
    assert (trit.name, trit.base, trit.quote, trit.market_type.value) == ("Tritanium (The Forge)", "Tritanium", "ISK", "virtual_economy")
    assert trit.meta["packaged_volume_m3"] == 0.01 and trit.meta["hub_station_id"] == JITA_4_4 and "open = close" in trit.meta["bars"]
    assert plex.base == "PLEX" and plex.meta["region_id"] == 19000001 and plex.meta["hub_station_id"] is None
    curated = adapter.list_instruments()
    assert len(curated) >= 20 and {"PLEX", "Tritanium", "Megacyte", "Large Skill Injector", "Rifter"} <= {i.base for i in curated}
    with pytest.raises(KeyError):
        adapter.instrument("Tritanium")
    assert (SALES_TAX_BASE, BROKER_FEE_BASE) == (0.075, 0.03) and sales_tax(5) == pytest.approx(0.03375)
    cost = adapter.cost_model(trit)
    assert cost.fee_bps == pytest.approx(675.0) and cost.min_fee == 100.0 and cost.max_participation == 0.05 and cost.sources
    assert cost.fee(4.0, 1_000_000) == pytest.approx(270_000.0) and cost.fee(4.0, 10) == 100.0          # 6.75 % per side; 100 ISK minimum
    assert "base, unskilled rates" in cost.notes and "Relist".lower() in cost.notes.lower()
    assert adapter.cost_model(trit, accounting_level=5, broker_fee=0.01).fee_bps == pytest.approx(268.75)   # 1 % + half of 3.375 %


def test_backtest_runs_on_real_data_and_fees_reduce_returns(lab):
    from mqlab.costs import ZERO
    ids = [f"eve_online:{s}" for s in (PLEX, TRITANIUM, PYERITE, MEGACYTE)]
    args = dict(start="2026-01-01", end="2026-11-01", interval="1d", params={"lookback": 60, "allow_short": False}, capital=10_000_000_000.0)
    net = lab.backtest("ts_momentum", ids, **args)
    free = lab.backtest("ts_momentum", ids, costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] == 303 and net.n_trades > 5
    assert net.costs["fees"] > 0 and net.equity.iloc[-1] < free.equity.iloc[-1]
    turnover_isk = float((net.turnover * net.equity).sum())
    assert net.costs["fees"] / turnover_isk == pytest.approx(0.0675, rel=0.15)                          # broker fee + half the sales tax per side
    assert net.meta["periods_per_year"] == 365.0 and net.meta["liquidity_constrained"] and (net.weights.to_numpy() >= -1e-12).all()
    assert len(net.meta["data_manifests"]) == 4 and all(m["sha256"] for m in net.meta["data_manifests"])
