"""Binance spot against real history. Nothing here is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("binance_spot")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    daily = result.checks[0]
    assert daily["rows"] == 1095 and daily["first_ts"].startswith("2021-01-01") and daily["last_ts"].startswith("2023-12-31")


def test_daily_bars_are_complete_and_canonical(adapter):
    df = adapter.history("BTCUSDT", "bars", "2022-01-01", "2023-01-01", "1d")
    assert_canonical_bars(df, min_rows=365)
    assert len(df) == 365 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()   # no gaps, no duplicates
    assert df.index[0] == pd.Timestamp("2022-01-01", tz="UTC") and df.index[-1] == pd.Timestamp("2022-12-31", tz="UTC")   # end is exclusive


def test_prices_agree_with_an_independent_exchange(adapter):
    """BTC daily closes on Binance (USDT) and Coinbase (USD) are different books; they must still agree within 1 %."""
    ours = adapter.history("BTCUSDT", "bars", "2023-06-01", "2023-06-11", "1d")["close"]
    raw = http.get_json("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                        params={"granularity": 86400, "start": "2023-06-01T00:00:00Z", "end": "2023-06-10T00:00:00Z"})
    theirs = pd.Series({pd.Timestamp(r[0], unit="s", tz="UTC"): float(r[4]) for r in raw}).sort_index()
    joined = pd.concat([ours, theirs], axis=1, keys=["binance", "coinbase"]).dropna()
    assert len(joined) >= 9
    assert ((joined["binance"] / joined["coinbase"] - 1).abs() < 0.01).all(), joined


def test_instrument_metadata_comes_from_the_venue(adapter):
    inst = adapter.instrument("BTCUSDT")
    assert (inst.base, inst.quote, inst.market_type.value) == ("BTC", "USDT", "crypto_spot")
    assert inst.tick_size and inst.lot_size and inst.min_notional
    cost = adapter.cost_model(inst)
    assert cost.fee_bps == 10.0 and 0 < cost.max_participation <= 0.1 and cost.sources


def test_backtest_runs_on_real_data_and_costs_reduce_returns(lab):
    from mqlab.costs import ZERO
    args = dict(start="2022-01-01", end="2024-01-01", interval="1d", params={"lookback": 60})
    net = lab.backtest("ts_momentum", ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"], **args)
    free = lab.backtest("ts_momentum", ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"], costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] == 729 and net.n_trades > 5
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0
    assert net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["periods_per_year"] == 365.0 and net.meta["liquidity_constrained"]
    assert len(net.meta["data_manifests"]) == 2 and all(m["sha256"] for m in net.meta["data_manifests"])
