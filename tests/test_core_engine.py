"""The bar engine's arithmetic, checked against hand-computed answers on tiny synthetic series.

Synthetic inputs are right for THIS file only: it tests the simulator's maths, where the correct answer must be
known exactly. Whether a market is supported is tested elsewhere, against real history (tests/test_adapter_*.py).
"""
import math

import numpy as np
import pandas as pd
import pytest

from mqlab.costs import ZERO, CostModel
from mqlab.engines.vector import run_weights


def frame(values, col="X"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC", name="ts")
    return pd.DataFrame({col: values}, index=idx)


def test_buy_and_hold_tracks_price_when_frictionless():
    prices = frame([100.0, 110.0, 99.0, 121.0])
    res = run_weights(prices, prices * 0 + 1.0, ZERO, capital=1000.0, lag=0)
    assert res.equity.tolist() == pytest.approx([1000.0, 1100.0, 990.0, 1210.0])
    assert res.n_trades == 1 and sum(res.costs.values()) == 0.0


def test_default_lag_trades_one_bar_after_the_signal():
    prices = frame([100.0, 100.0, 200.0, 200.0, 400.0])
    weights = frame([0.0, 1.0, 1.0, 1.0, 1.0])  # the signal appears on bar 1
    res = run_weights(prices, weights, ZERO, capital=1000.0)  # lag=1: bought at the close of bar 2
    assert res.equity.tolist() == pytest.approx([1000.0, 1000.0, 1000.0, 1000.0, 2000.0])  # the 100->200 jump is NOT captured


def test_proportional_fee_and_spread_are_charged_on_traded_notional():
    prices = frame([50.0, 50.0, 50.0])
    cost = CostModel(fee_bps=10.0, half_spread_bps=5.0)
    res = run_weights(prices, prices * 0 + 1.0, cost, capital=10_000.0, lag=0)
    # The order is sized for the equity left after costs: 10,000 * (1 - 15 bps) = 9,985 of notional.
    assert res.costs["fees"] == pytest.approx(9.985) and res.costs["spread_slippage_impact"] == pytest.approx(4.9925)
    assert res.equity.iloc[-1] == pytest.approx(10_000.0 - 14.9775)
    assert res.weights.iloc[0, 0] == pytest.approx(1.0, abs=1e-5)       # lands on target, not above it
    assert res.n_trades == 1                                             # and no dust rebalances afterwards


def test_per_share_fee_with_minimum_and_cap():
    cost = CostModel(fee_per_unit=0.005, min_fee=1.0, max_fee_frac=0.01)
    assert cost.fee(100.0, 1000) == pytest.approx(5.0)       # 1000 shares * $0.005
    assert cost.fee(100.0, 10) == pytest.approx(1.0)         # minimum applies
    assert cost.fee(0.50, 100) == pytest.approx(0.5)         # capped at 1% of a $50 order


def test_venue_fee_formula_overrides_proportional_fee():
    # Kalshi-style: ceil(0.07 * contracts * p * (1 - p) * 100) / 100
    # (rounded before the ceil: 0.07*100*0.5*0.5*100 is 175.00000000000003 in floating point and must not become 176 cents)
    cost = CostModel(fee_bps=999.0, fee_fn=lambda price, qty: math.ceil(round(0.07 * qty * price * (1 - price) * 100, 6)) / 100)
    assert cost.fee(0.5, 100) == pytest.approx(1.75)
    assert cost.fee(0.9, 10) == pytest.approx(0.07)


def test_liquidity_cap_limits_fill_to_a_share_of_bar_volume():
    prices = frame([10.0, 10.0, 10.0, 10.0])
    volumes = frame([1000.0, 1000.0, 1000.0, 1000.0])       # $10,000 traded per bar
    cost = CostModel(max_participation=0.10)                 # may take $1,000 per bar
    res = run_weights(prices, prices * 0 + 1.0, cost, volumes=volumes, capital=10_000.0, lag=0)
    assert res.weights["X"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])   # fills 10% of equity per bar
    assert res.metrics["unfilled_turnover"] == pytest.approx(0.9 + 0.8 + 0.7 + 0.6)


def test_contract_multiplier_scales_the_tradable_value_of_a_bar():
    prices = frame([20.0, 20.0, 20.0])
    volumes = frame([10.0, 10.0, 10.0])                       # 10 contracts a bar
    cost = CostModel(max_participation=0.10)
    as_shares = run_weights(prices, prices * 0 + 1.0, cost, volumes=volumes, capital=10_000.0, lag=0)                           # 10 x $20 = $200 traded: cap $20
    as_futures = run_weights(prices, prices * 0 + 1.0, cost, volumes=volumes, multipliers={"X": 1000.0}, capital=10_000.0, lag=0)  # 10 x $20,000: cap $20,000
    assert as_shares.weights["X"].iloc[0] == pytest.approx(0.002) and as_futures.weights["X"].iloc[0] == pytest.approx(1.0)
    assert as_futures.metrics["unfilled_turnover"] == 0.0


def test_absolute_half_spread_costs_more_of_a_cheap_price():
    cost = CostModel(half_spread_abs=0.005)                   # half a cent
    assert cost.execution_frac(price=0.50) == pytest.approx(0.01) and cost.execution_frac(price=0.05) == pytest.approx(0.10)
    res = run_weights(frame([0.05, 0.05, 0.05]), frame([1.0, 1.0, 1.0]), cost, capital=1000.0, lag=0)
    # Buying a 5-cent contract costs 10 % of what is bought: 1000 of cash ends up as 909.09 of position and 90.91 of spread.
    assert res.costs["spread_slippage_impact"] == pytest.approx(1000.0 * 0.10 / 1.10, rel=1e-3)


def test_a_binary_contract_that_resolves_to_zero_loses_the_whole_stake():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC", name="ts")
    prices = pd.DataFrame({"NO": [0.4, 0.3, 0.0, np.nan], "CASHLIKE": [1.0, 1.0, 1.0, 1.0]}, index=idx)     # resolves against the holder on bar 2
    res = run_weights(prices, pd.DataFrame({"NO": 0.2, "CASHLIKE": 0.0}, index=idx), ZERO, capital=1000.0, lag=0)
    # 200 staked: -25 % on bar 1 (950), topped back up to 20 % of 950 = 190, all of which is lost when the contract resolves to zero.
    assert res.equity.iloc[1] == pytest.approx(950.0) and res.equity.iloc[2] == pytest.approx(760.0)
    assert res.weights["NO"].iloc[2] == 0.0 and res.equity.iloc[3] == pytest.approx(760.0)


def test_sqrt_impact_grows_with_participation():
    cost = CostModel(impact_coeff=0.1)
    assert cost.execution_frac(0.01) == pytest.approx(0.01)
    assert cost.execution_frac(0.04) == pytest.approx(0.02)


def test_perp_funding_is_paid_by_longs_and_received_by_shorts():
    prices = frame([100.0] * 4)
    funding = frame([0.0, 0.001, 0.001, 0.001])
    cost = CostModel(has_funding=True)
    long = run_weights(prices, prices * 0 + 1.0, cost, funding=funding, capital=1000.0, lag=0)
    short = run_weights(prices, prices * 0 - 1.0, cost, funding=funding, capital=1000.0, lag=0)
    assert long.equity.iloc[-1] == pytest.approx(1000.0 * 0.999 ** 3)
    assert short.equity.iloc[-1] > 1000.0 and short.costs["funding"] < 0     # negative cost = income
    assert long.costs["funding"] == pytest.approx(1000.0 - long.equity.iloc[-1])


def test_short_borrow_is_charged_only_on_short_notional():
    prices = frame([100.0] * 253)
    cost = CostModel(borrow_bps_annual=252.0)                # 1 bp per trading day
    short = run_weights(prices, prices * 0 - 1.0, cost, capital=1000.0, lag=0, periods_per_year=252)
    long = run_weights(prices, prices * 0 + 1.0, cost, capital=1000.0, lag=0, periods_per_year=252)
    assert long.equity.iloc[-1] == pytest.approx(1000.0)
    assert short.equity.iloc[-1] == pytest.approx(1000.0 * (1 - 1e-4) ** 252, rel=1e-6)


def test_account_cannot_go_below_zero():
    prices = frame([100.0, 150.0, 400.0, 100.0])
    res = run_weights(prices, prices * 0 - 1.0, ZERO, capital=1000.0, lag=0)   # short 1x into a 4x rally
    assert res.equity.min() == 0.0 and res.equity.iloc[-1] == 0.0
    assert res.returns.iloc[2] == pytest.approx(-1.0)


def test_missing_prices_do_not_create_trades_or_returns():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC", name="ts")
    prices = pd.DataFrame({"A": [10.0, 11.0, np.nan, 12.0, 12.0], "B": [np.nan, np.nan, 5.0, 5.0, 10.0]}, index=idx)
    weights = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
    res = run_weights(prices, weights, ZERO, capital=1000.0, lag=0)
    assert res.weights["B"].iloc[:2].tolist() == [0.0, 0.0]      # B has no price yet: cannot be bought
    assert res.returns.iloc[2] == pytest.approx(0.0)              # A has no price on bar 2: no return invented
    assert np.isfinite(res.equity).all()


def test_nan_weight_means_hold_and_drift_so_buy_and_hold_trades_once():
    from mqlab import strategies
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC", name="ts")
    prices = pd.DataFrame({"A": [10.0, 20.0, 20.0, 40.0], "B": [10.0, 10.0, 10.0, 10.0]}, index=idx)
    res = run_weights(prices, strategies.run("buy_and_hold", prices), CostModel(fee_bps=10.0), capital=1000.0, lag=0)
    assert res.n_trades == 2                                             # one purchase per instrument, never rebalanced
    assert res.weights.iloc[-1].tolist() == pytest.approx([0.8, 0.2], abs=1e-3)   # A quadrupled: weights drifted to 80/20
    rebalanced = run_weights(prices, strategies.run("equal_weight_rebalanced", prices), CostModel(fee_bps=10.0), capital=1000.0, lag=0)
    assert rebalanced.n_trades > 2 and rebalanced.weights.iloc[-1].tolist() == pytest.approx([0.5, 0.5], abs=1e-3)


def test_a_negative_price_books_the_full_loss_and_closes_the_position():
    # Shaped like WTI crude in April 2020: 18.27 -> -37.63 -> 10.01. A long loses 306 % of its notional on the crash day.
    idx = pd.date_range("2020-04-17", periods=4, freq="D", tz="UTC", name="ts")
    prices = pd.DataFrame({"CL": [18.27, -37.63, 10.01, 13.78], "CASHLIKE": [100.0, 100.0, 100.0, 100.0]}, index=idx)
    weights = pd.DataFrame({"CL": 0.1, "CASHLIKE": 0.0}, index=idx)
    res = run_weights(prices, weights, ZERO, capital=1000.0, lag=0)
    assert res.equity.iloc[1] == pytest.approx(1000.0 * (1 + 0.1 * (-37.63 / 18.27 - 1)))    # -30.6 % of the account from a 10 % position
    assert res.weights["CL"].iloc[1] == 0.0 and res.meta["positions_closed_at_nonpositive_price"] == 1
    assert res.equity.iloc[2] == pytest.approx(res.equity.iloc[1])                           # no phantom gain on the rebound: it was closed out
    assert res.weights["CL"].iloc[2] == pytest.approx(0.1)                                   # re-entered only once the price is positive
    wiped = run_weights(prices, pd.DataFrame({"CL": 0.5, "CASHLIKE": 0.0}, index=idx), ZERO, capital=1000.0, lag=0)
    assert wiped.equity.iloc[1] == 0.0 and wiped.equity.iloc[-1] == 0.0                      # a 50 % position loses more than the account


def test_a_position_held_through_bars_with_no_price_earns_the_whole_move():
    # A stock in a panel that also holds something trading every day: no price on the weekend, then Monday's close.
    idx = pd.date_range("2024-01-05", periods=5, freq="D", tz="UTC", name="ts")          # Fri, Sat, Sun, Mon, Tue
    prices = pd.DataFrame({"STOCK": [100.0, np.nan, np.nan, 110.0, 110.0], "DAILY": [50.0, 50.0, 50.0, 50.0, 50.0]}, index=idx)
    res = run_weights(prices, pd.DataFrame({"STOCK": 1.0, "DAILY": 0.0}, index=idx), ZERO, capital=1000.0, lag=0)
    assert res.equity.tolist() == pytest.approx([1000.0, 1000.0, 1000.0, 1100.0, 1100.0])    # Friday-to-Monday gain is booked on Monday
    assert res.n_trades == 1


def test_total_return_includes_costs_paid_on_the_first_bar():
    prices = frame([100.0, 100.0, 100.0])
    res = run_weights(prices, prices * 0 + 1.0, CostModel(fee_bps=100.0), capital=1000.0, lag=0)   # buys on bar 0, paying about 1 %
    assert res.metrics["total_return"] == pytest.approx(res.equity.iloc[-1] / 1000.0 - 1.0) and res.metrics["total_return"] < -0.009
    assert res.metrics["n_periods"] == 2


def test_weights_for_unknown_instruments_are_rejected():
    with pytest.raises(ValueError):
        run_weights(frame([1.0, 2.0]), frame([1.0, 1.0], col="Y"), ZERO)
