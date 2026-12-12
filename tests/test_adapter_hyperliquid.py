"""Hyperliquid perpetuals against real history: bars, the real funding series, and funding applied in a backtest."""
from dataclasses import replace

import pandas as pd
import pytest

from mqlab import adapters
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("hyperliquid")


def test_verify_fetches_real_bars_and_funding(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    bars, funding = result.checks
    assert bars["rows"] == 366 and bars["first_ts"].startswith("2024-01-01") and bars["last_ts"].startswith("2024-12-31")
    assert funding["rows"] == 14 * 24                                    # one payment per hour for 14 days


def test_daily_bars_are_complete_and_only_real_trading_is_returned(adapter):
    df = adapter.history("BTC", "bars", "2024-01-01", "2024-07-01", "1d")
    assert_canonical_bars(df, min_rows=182)
    assert len(df) == 182 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()
    assert (df["trades"] > 0).all() and (df["volume"] > 0).all()
    early = adapter.history("BTC", "bars", "2021-01-01", "2021-02-01", "1d")   # before the venue existed: the API serves index prints
    assert len(early) == 0                                                      # with zero trades; they are not passed off as history


def test_perp_tracks_spot_on_an_independent_exchange(adapter):
    perp = adapter.history("BTC", "bars", "2024-03-01", "2024-04-01", "1d")["close"]
    spot = adapters.get("binance_spot").history("BTCUSDT", "bars", "2024-03-01", "2024-04-01", "1d")["close"]
    joined = pd.concat([perp, spot], axis=1, keys=["perp", "spot"]).dropna()
    assert len(joined) == 31 and ((joined["perp"] / joined["spot"] - 1).abs() < 0.005).all(), joined   # basis under 0.5 %


def test_funding_series_is_hourly_and_plausible(adapter):
    f = adapter.history("BTC", "funding", "2024-03-01", "2024-03-11", "native")
    assert len(f) == 240 and str(f.index.tz) == "UTC"
    gaps = f.index.to_series().diff().dropna()
    assert ((gaps - pd.Timedelta("1h")).abs() < pd.Timedelta("5s")).all()
    assert f["rate"].abs().max() < 0.04 and f["rate"].abs().sum() > 0          # within the venue's 4 %/hour cap, and not all zero
    assert f["rate"].mean() > 0                                                # March 2024 was a strongly bullish, long-paying month


def test_backtest_charges_the_real_funding(lab, adapter):
    ids = ["hyperliquid:BTC"]
    window = dict(start="2024-03-01", end="2024-04-01", interval="1d")
    with_funding = lab.backtest("buy_and_hold", ids, **window)
    model = replace(adapter.cost_model(adapter.instrument("BTC")), has_funding=False)
    without = lab.backtest("buy_and_hold", ids, costs=model, **window)
    assert with_funding.meta["funding_applied"] and not without.meta["funding_applied"]
    assert with_funding.costs["funding"] > 0 and without.costs["funding"] == 0
    assert with_funding.equity.iloc[-1] < without.equity.iloc[-1]
    # The funding charged must equal the real payments accrued while the position was held (entered at the close of bar 1).
    rate = adapter.history("BTC", "funding", window["start"], window["end"], "native")["rate"]
    held_from = with_funding.equity.index[1] + pd.Timedelta("1D")
    expected = rate[rate.index > held_from].sum()
    assert with_funding.costs["funding"] / 1_000_000.0 == pytest.approx(expected, rel=0.15)   # equity drifts from 1.0, hence the tolerance


def test_instrument_and_live_book(adapter):
    inst = adapter.instrument("ETH")
    assert inst.market_type.value == "crypto_perp" and inst.lot_size and inst.meta["funding_interval_hours"] == 1
    cost = adapter.cost_model(inst)
    assert cost.has_funding and cost.fee_bps == 4.5 and cost.sources
    book = adapter.live_quote("ETH")
    assert book["source"] == "book" and 0 < book["bid"] < book["ask"]
