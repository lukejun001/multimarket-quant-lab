"""The event-contract engine's bankroll arithmetic, and expiry settlement in the bar engine, on hand-computed cases.

Synthetic by design (see tests/test_core_engine.py): the right answer has to be known exactly.
"""
import math

import numpy as np
import pandas as pd
import pytest

from mqlab.costs import ZERO, CostModel
from mqlab.engines.event import kelly_fraction, run_bets
from mqlab.engines.vector import run_weights


def bets(rows):
    cols = ["entry_ts", "settle_ts", "price", "side", "payoff"]
    df = pd.DataFrame([dict(zip(cols, r[:5]), **(r[5] if len(r) > 5 else {})) for r in rows])
    return df


def test_back_bet_wins_and_loses():
    won = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 1.0)]), ZERO, capital=1000.0, stake_frac=0.1)
    lost = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 0.0)]), ZERO, capital=1000.0, stake_frac=0.1)
    assert won.metrics["final_bankroll"] == pytest.approx(1100.0)       # risk 100 at evens -> +100
    assert lost.metrics["final_bankroll"] == pytest.approx(900.0)
    assert won.metrics["roi_on_stakes"] == pytest.approx(1.0) and won.n_trades == 1


def test_lay_bet_risks_the_liability():
    # Lay at price 0.25 (decimal odds 4.0): risking 100 of liability wins 33.33 if the outcome does NOT happen.
    safe = run_bets(bets([("2024-01-01", "2024-01-02", 0.25, -1, 0.0)]), ZERO, capital=1000.0, stake_frac=0.1)
    hit = run_bets(bets([("2024-01-01", "2024-01-02", 0.25, -1, 1.0)]), ZERO, capital=1000.0, stake_frac=0.1)
    assert safe.metrics["final_bankroll"] == pytest.approx(1000.0 + 100.0 / 3.0)
    assert hit.metrics["final_bankroll"] == pytest.approx(900.0)


def test_commission_is_charged_on_net_winnings_only():
    cost = CostModel(profit_fee_frac=0.05)
    won = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 1.0)]), cost, capital=1000.0, stake_frac=0.1)
    lost = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 0.0)]), cost, capital=1000.0, stake_frac=0.1)
    assert won.metrics["final_bankroll"] == pytest.approx(1095.0) and won.costs["profit_commission"] == pytest.approx(5.0)
    assert lost.metrics["final_bankroll"] == pytest.approx(900.0) and lost.costs["profit_commission"] == 0.0


def test_commission_is_netted_across_bets_in_the_same_market():
    # Two bets in one race: +100 on the winner, -60 on a loser. An exchange charges 5 % of the NET 40, not 5 % of the 100.
    rows = [("2024-01-01", "2024-01-02", 0.5, 1, 1.0, {"market_id": "race-1", "max_stake": 100.0}),
            ("2024-01-01", "2024-01-02", 0.5, 1, 0.0, {"market_id": "race-1", "max_stake": 60.0})]
    netted = run_bets(bets(rows), CostModel(profit_fee_frac=0.05), capital=10_000.0, stake_frac=0.5)
    assert netted.costs["profit_commission"] == pytest.approx(2.0) and netted.metrics["final_bankroll"] == pytest.approx(10_038.0)
    separate = run_bets(bets(rows).drop(columns="market_id"), CostModel(profit_fee_frac=0.05), capital=10_000.0, stake_frac=0.5)
    assert separate.costs["profit_commission"] == pytest.approx(5.0)          # without a market_id each bet is its own market
    losing = [("2024-01-01", "2024-01-02", 0.5, 1, 0.0, {"market_id": "race-2", "max_stake": 100.0}),
              ("2024-01-01", "2024-01-03", 0.5, 1, 1.0, {"market_id": "race-2", "max_stake": 60.0})]
    assert run_bets(bets(losing), CostModel(profit_fee_frac=0.05), capital=10_000.0, stake_frac=0.5).costs["profit_commission"] == 0.0   # net loss: none


def test_formula_fee_and_spread_worsen_the_entry():
    kalshi_like = CostModel(fee_fn=lambda p, q: math.ceil(round(0.07 * q * p * (1 - p) * 100, 6)) / 100, half_spread_bps=100.0)
    res = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 1.0)]), kalshi_like, capital=1000.0, stake_frac=0.101)
    trade = res.trades.iloc[0]
    assert trade["fill"] == pytest.approx(0.505) and trade["units"] == pytest.approx(200.0)      # paid 1 % more than the quote
    assert trade["fee"] == pytest.approx(3.5)                                                    # ceil(0.07*200*0.505*0.495*100)/100
    assert res.metrics["final_bankroll"] == pytest.approx(1000.0 + 200.0 * (1 - 0.505) - 3.5)
    assert res.costs["spread_slippage_impact"] == pytest.approx(1.0)


def test_stakes_are_locked_until_settlement_so_overlapping_bets_compete_for_cash():
    rows = [("2024-01-01", "2024-01-10", 0.5, 1, 1.0), ("2024-01-02", "2024-01-03", 0.5, 1, 1.0), ("2024-01-11", "2024-01-12", 0.5, 1, 1.0)]
    res = run_bets(bets(rows), ZERO, capital=1000.0, stake_frac=0.6)
    assert res.metrics["n_bets"] == 2 and res.metrics["skipped_no_cash"] == 1      # the second bet could not be funded
    assert res.metrics["final_bankroll"] == pytest.approx(1600.0 + 0.6 * 1600.0)


def test_void_bet_returns_the_stake():
    res = run_bets(bets([("2024-01-01", "2024-01-02", 0.4, 1, 0.4)]), CostModel(profit_fee_frac=0.05), capital=1000.0, stake_frac=0.1)
    assert res.metrics["final_bankroll"] == pytest.approx(1000.0)


def test_kelly_sizing_uses_the_model_edge_and_skips_bets_without_one():
    assert kelly_fraction(0.5, 0.6, 1) == pytest.approx(0.2) and kelly_fraction(0.5, 0.4, -1) == pytest.approx(0.2)
    assert kelly_fraction(0.5, 0.4, 1) == 0.0
    rows = [("2024-01-01", "2024-01-02", 0.5, 1, 1.0, {"p_model": 0.6}), ("2024-01-03", "2024-01-04", 0.5, 1, 1.0, {"p_model": 0.45})]
    res = run_bets(bets(rows), ZERO, capital=1000.0, sizing="kelly", kelly_mult=0.5, max_stake_frac=0.5)
    assert res.metrics["n_bets"] == 1 and res.metrics["skipped_no_edge"] == 1
    assert res.trades.iloc[0]["risk"] == pytest.approx(100.0)                      # half Kelly of 0.2 on 1000


def test_per_bet_liquidity_limit_caps_the_stake():
    res = run_bets(bets([("2024-01-01", "2024-01-02", 0.5, 1, 1.0, {"max_stake": 20.0})]), ZERO, capital=1000.0, stake_frac=0.1)
    assert res.trades.iloc[0]["risk"] == pytest.approx(20.0)


def test_invalid_bets_are_rejected():
    with pytest.raises(ValueError, match="price outside"):
        run_bets(bets([("2024-01-01", "2024-01-02", 1.2, 1, 1.0)]), ZERO)
    with pytest.raises(ValueError, match="missing columns"):
        run_bets(pd.DataFrame({"price": [0.5]}), ZERO)


def test_spread_engine_profit_is_quantity_times_settle_minus_entry_less_per_unit_fees():
    from mqlab.engines.spread import run_spread
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC", name="ts")
    day_ahead = pd.DataFrame({"HUB": [30.0, -5.0, 40.0, np.nan]}, index=idx)      # prices may be negative
    real_time = pd.DataFrame({"HUB": [35.0, -20.0, 40.0, 50.0]}, index=idx)
    quantity = pd.DataFrame({"HUB": [10.0, -10.0, 10.0, 10.0]}, index=idx)        # buy DA / sell RT when positive
    res = run_spread(day_ahead, real_time, quantity, CostModel(fee_per_unit=0.5), capital=1000.0)
    # hour 0: 10*(35-30)=50; hour 1: -10*(-20+5)=150; hour 2: 0; hour 3: no day-ahead price -> no position. Fees: 3 hours * 10 MWh * 0.5
    assert res.metrics["gross_pnl"] == pytest.approx(200.0) and res.costs["fees"] == pytest.approx(15.0)
    assert res.equity.tolist() == pytest.approx([1045.0, 1190.0, 1185.0, 1185.0]) and res.n_trades == 3
    assert res.metrics["pnl_per_unit"] == pytest.approx(185.0 / 30.0)


def test_spread_engine_stops_at_ruin():
    from mqlab.engines.spread import run_spread
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC", name="ts")
    res = run_spread(pd.Series([30.0, 30.0, 30.0], index=idx), pd.Series([30.0, 2000.0, 0.0], index=idx), pd.Series([-1.0, -1.0, -1.0], index=idx),
                     ZERO, capital=1000.0)
    assert res.equity.tolist() == [1000.0, 0.0, 0.0] and res.metrics["ruined"]     # a short through a price spike wipes the account; no recovery is invented


def test_bar_engine_settles_an_expired_instrument_to_cash_at_its_final_price():
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC", name="ts")
    prices = pd.DataFrame({"YES": [0.5, 0.5, 1.0, np.nan, np.nan, np.nan], "OTHER": [10.0] * 6}, index=idx)   # contract resolves YES on bar 2
    weights = pd.DataFrame({"YES": 0.5, "OTHER": 0.0}, index=idx)
    res = run_weights(prices, weights, ZERO, capital=1000.0, lag=0)
    assert res.equity.iloc[2] == pytest.approx(1500.0) and res.equity.iloc[-1] == pytest.approx(1500.0)
    assert res.weights["YES"].iloc[2:].tolist() == [0.0, 0.0, 0.0, 0.0]      # nothing is left stranded in a dead contract
    assert res.meta["positions_settled_at_series_end"] == 1 and res.n_trades == 1   # settlement is not a trade and costs nothing
