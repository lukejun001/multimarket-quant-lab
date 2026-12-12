"""Cross-engine validation on real data: NautilusTrader (independent order matching and accounting) must reproduce
the built-in bar engine when both are given the same decisions and the same proportional costs."""
import pytest

from mqlab import CostModel

pytest.importorskip("nautilus_trader", reason="NautilusTrader is not installed")
pytestmark = [pytest.mark.live, pytest.mark.engine]

IDS = ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"]
WINDOW = dict(start="2022-01-01", end="2024-01-01", interval="1d")
PROPORTIONAL = CostModel(fee_bps=10.0, half_spread_bps=1.0, slippage_bps=1.0)   # costs both engines can express exactly


@pytest.mark.parametrize("strategy, params", [
    ("ts_momentum", {"lookback": 60}),
    ("ts_momentum", {"lookback": 60, "allow_short": True}),     # exercises short positions and margin accounting
    ("buy_and_hold", {}),                                       # exercises NaN = hold
])
def test_nautilus_reproduces_the_bar_engine_on_real_binance_history(lab, strategy, params):
    ours = lab.backtest(strategy, IDS, params=params, costs=PROPORTIONAL, liquidity=False, **WINDOW)
    theirs = lab.backtest(strategy, IDS, params=params, costs=PROPORTIONAL, liquidity=False, engine="nautilus", **WINDOW)
    assert theirs.engine == "nautilus" and theirs.metrics["n_periods"] == ours.metrics["n_periods"] == 729
    assert theirs.equity.iloc[-1] == pytest.approx(ours.equity.iloc[-1], rel=0.002)            # final equity within 0.2 %
    assert (theirs.equity / ours.equity - 1).abs().max() < 0.005                               # and never more than 0.5 % apart
    assert ours.returns.corr(theirs.returns) > 0.999
    assert abs(theirs.n_trades - ours.n_trades) <= max(5, 0.02 * ours.n_trades)
    assert sum(theirs.costs.values()) == pytest.approx(sum(ours.costs.values()), rel=0.01)     # same total friction charged


def test_bridge_reports_which_frictions_it_does_not_model(lab):
    res = lab.backtest("ts_momentum", IDS, params={"lookback": 60}, engine="nautilus", **WINDOW)   # venue default cost model
    assert res.meta["not_modelled"] == ["market impact", "participation cap"]
