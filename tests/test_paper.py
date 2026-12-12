"""Paper trading against the real, live Binance order book. Fills are simulated in memory; nothing is sent to any venue."""
import pytest

from mqlab import adapters
from mqlab.paper import PaperBroker

pytestmark = pytest.mark.live
BTC, ETH = "binance_spot:BTCUSDT", "binance_spot:ETHUSDT"


def test_simulated_order_fills_at_the_live_ask_and_pays_the_venue_fee(tmp_path):
    broker = PaperBroker("t", capital=100_000.0, state_dir=tmp_path)
    book = adapters.get("binance_spot").live_quote("BTCUSDT")
    assert book["source"] == "book" and 0 < book["bid"] < book["ask"]
    fill = broker.simulate_order(BTC, 0.1)
    assert fill["mode"] == "paper" and fill["price"] >= fill["quote"]["ask"]              # bought at the ask plus slippage
    assert abs(fill["price"] / book["ask"] - 1) < 0.01                                     # and that ask is the real market
    assert fill["fee"] == pytest.approx(fill["notional"] * 0.001)                          # Binance base-tier taker fee
    status = broker.status()
    assert status["positions"][BTC]["quantity"] == pytest.approx(0.1)
    assert status["equity"] < 100_000.0 and status["equity"] > 99_000.0                   # down by fee + spread, nothing else
    reloaded = PaperBroker("t", state_dir=tmp_path)                                        # state survives a restart
    assert reloaded.state["positions"] == {BTC: 0.1} and len(reloaded.state["fills"]) == 1


def test_paper_account_cannot_overspend_or_short(tmp_path):
    broker = PaperBroker("t", capital=1_000.0, state_dir=tmp_path)
    with pytest.raises(ValueError, match="insufficient paper cash"):
        broker.simulate_order(BTC, 1.0)
    with pytest.raises(ValueError, match="long-only"):
        broker.rebalance({BTC: 0.8, ETH: 0.5})


def test_run_strategy_steps_once_per_completed_bar(tmp_path):
    broker = PaperBroker("t", capital=50_000.0, state_dir=tmp_path)
    first = broker.run_strategy("equal_weight_rebalanced", [BTC, ETH])
    assert first["acted"] and len(first["fills"]) == 2
    weights = {k: v["value"] / first["status"]["equity"] for k, v in first["status"]["positions"].items()}
    assert weights[BTC] == pytest.approx(0.5, abs=0.02) and weights[ETH] == pytest.approx(0.5, abs=0.02)
    again = broker.run_strategy("equal_weight_rebalanced", [BTC, ETH])
    assert again["acted"] is False                                                         # same bar: no double trading
