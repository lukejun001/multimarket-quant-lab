"""Bar-level portfolio engine: target weights in, net equity curve out, with market-specific frictions.

This is the lowest-common-denominator engine — it runs on any market that has bars, so every adapter can be
backtested the same day it lands, and it serves as an independent cross-check on the event-driven engines.
It is deliberately conservative and simple:

  * No look-ahead: a weight computed from bar t is traded at the close of bar t+`lag` (default 1).
  * A NaN weight means "hold and drift": nothing is traded for that instrument on that bar.
  * A price at or below zero (it happens: WTI crude, 20 April 2020) books the full loss — which can exceed the
    position's value — then closes the position; nothing can be traded in that instrument until its price is positive.
  * Every trade pays the instrument's `CostModel`: fee + half-spread + slippage + sqrt impact.
  * Liquidity: a trade may take at most `max_participation` of that bar's traded volume; the rest stays unfilled
    and is retried on later bars (reported as `unfilled_turnover`).
  * Carry: short borrow, financing on leverage above 1x, and perpetual funding from the venue's real series.

What it does NOT model: intrabar paths, queue position, order types, margin calls and liquidation mechanics,
option exercise. Use an event-driven engine (NautilusTrader, LEAN) when those matter. Fidelity tier: "bars".
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from mqlab.costs import CostModel
from mqlab.engines.base import BacktestResult
from mqlab.metrics import summarize


def run_weights(prices: pd.DataFrame, weights: pd.DataFrame, costs: CostModel | Mapping[str, CostModel], *,
                volumes: pd.DataFrame | None = None, funding: pd.DataFrame | None = None, multipliers: Mapping[str, float] | None = None,
                capital: float = 1_000_000.0,
                periods_per_year: float = 252.0, lag: int = 1, tolerance: float = 1e-4, meta: dict | None = None,
                gross_target_limit: float | None = None, bars_per_day: float = 1.0, spreads: pd.DataFrame | None = None) -> BacktestResult:
    """Simulate holding `weights` (fractions of equity per column; negative = short) on `prices` (closes).

    `volumes` are unit volumes per bar (same columns) and switch on the liquidity constraint and impact.
    `multipliers` give the currency value of one volume unit per 1.0 of price (1000 for a VX contract, 50 for ES;
    1 for shares and coins), so that traded value per bar = volume x price x multiplier.
    `funding` is the funding rate accrued over each bar as a fraction of notional, positive = longs pay.
    `tolerance` is the smallest weight change worth trading (1e-4 = 1 bp of equity); smaller gaps are left alone.
    `gross_target_limit` sizes new instructions against the budget left after held or untradable positions.
    `bars_per_day` is how many bars make a trading day (1 for daily bars). The square-root impact coefficient is
    calibrated on a day's volume, so on intraday bars the trade is measured against the bar's volume times this; the
    cap on how much of a bar can be traded still applies to the bar itself.
    `spreads` are half-spreads in basis points per bar (same columns), for venues whose spread changed over the years.
    Where a value is given it replaces the cost model's `half_spread_bps` for a trade on that bar; where it is NaN (or
    no frame is given) the cost model's figure is charged. Values are matched on the exact bar: nothing is filled.
    """
    if lag < 0:
        raise ValueError("lag must be >= 0")
    prices = prices.sort_index()
    cols = list(prices.columns)
    extra = [c for c in weights.columns if c not in cols]
    if extra:
        raise ValueError(f"weights for instruments with no prices: {extra}")
    models = [costs if isinstance(costs, CostModel) else costs[c] for c in cols]
    P = prices.to_numpy(dtype=float)
    # A NaN weight means "no instruction: keep what is held and let it drift" (a true buy-and-hold, or the days
    # between scheduled rebalances). Instruments missing from `weights` altogether are never held.
    W = weights.reindex(index=prices.index).reindex(columns=cols, fill_value=0.0).shift(lag).to_numpy(dtype=float)
    V = None if volumes is None else volumes.reindex(index=prices.index, columns=cols).to_numpy(dtype=float)
    F = None if funding is None else funding.reindex(index=prices.index, columns=cols).fillna(0.0).to_numpy(dtype=float)
    S = None
    if spreads is not None:      # exact labels only: a figure is never carried to another bar (no look-ahead, no staleness)
        S = spreads.reindex(index=prices.index, columns=cols).to_numpy(dtype=float)
        if (S[np.isfinite(S)] < 0).any():
            raise ValueError("half-spreads must be >= 0 basis points (NaN = use the cost model's figure)")
        if np.isfinite(spreads.to_numpy(dtype=float)).any() and not np.isfinite(S).any():
            raise ValueError("spreads share no bar and instrument with prices (check the index and column names)")
    static_half = np.array([c.half_spread_bps for c in models])
    n_dated = 0
    n, m = P.shape
    valid = np.isfinite(P)                 # a price was published
    positive = valid & (P > 0)             # ... and it is a price a position can be sized and traded at
    borrow = np.array([c.borrow_bps_annual for c in models]) / 1e4 / periods_per_year
    financing = np.array([c.financing_bps_annual for c in models]) / 1e4 / periods_per_year
    funded = np.array([c.has_funding for c in models])
    cap_part = np.array([c.max_participation for c in models])
    unit_value = np.array([float((multipliers or {}).get(c, 1.0)) for c in cols])
    # The bar on which each instrument prints its last price. If that is before the end of the panel the instrument
    # has expired, resolved or been delisted: any position is settled to cash at that final price, with no trading cost.
    last_valid = np.where(valid.any(axis=0), n - 1 - np.argmax(valid[::-1], axis=0), -1)
    n_settled = n_liquidated = 0
    # The last published price BEFORE each bar. A return is measured from it, so a position held through bars with no
    # price (a weekend for a stock in a panel that also holds crypto, a day an option was not quoted) still earns the
    # whole move when the next price arrives, instead of losing it.
    previous = pd.DataFrame(np.where(valid, P, np.nan), index=prices.index).ffill().shift(1).to_numpy()

    equity_path, ret_path, turn_path, gross_path = np.empty(n), np.zeros(n), np.zeros(n), np.zeros(n)
    held_path = np.zeros((n, m))
    held = np.zeros(m)
    equity, n_trades, unfilled = float(capital), 0, 0.0
    totals = {"fees": 0.0, "spread_slippage_impact": 0.0, "funding": 0.0, "borrow": 0.0, "financing": 0.0}

    for t in range(n):
        start_equity = equity
        drift = held
        if t > 0 and equity > 0:
            both = valid[t] & (previous[t] > 0)   # a move to a zero or negative price is a real (possibly worse than -100 %) return
            r = np.zeros(m)
            r[both] = P[t, both] / previous[t, both] - 1.0
            gross = float(held @ r)
            fund = float(held[funded] @ F[t, funded]) if F is not None and funded.any() else 0.0
            bor = float(np.clip(-held, 0.0, None) @ borrow)
            lev = float(np.abs(held).sum())
            fin = max(lev - 1.0, 0.0) * (float(np.abs(held) @ financing) / lev) if lev > 0 else 0.0
            net = gross - fund - bor - fin
            totals["funding"] += fund * equity
            totals["borrow"] += bor * equity
            totals["financing"] += fin * equity
            if 1.0 + net <= 0.0:  # wiped out: the account cannot go below zero; stop trading
                equity, held, drift = 0.0, np.zeros(m), np.zeros(m)
            else:
                equity *= 1.0 + net
                drift = held * (1.0 + r) / (1.0 + net)
        if equity > 0:
            settling = (last_valid == t) & (t < n - 1)
            if settling.any():
                n_settled += int(np.count_nonzero(drift[settling]))
                drift = np.where(settling, 0.0, drift)         # position becomes cash at the final price
            broken = valid[t] & ~positive[t]
            if broken.any():                                   # price at or below zero: the loss is already booked above;
                n_liquidated += int(np.count_nonzero(drift[broken]))   # the position is closed out there and cannot be re-opened
                drift = np.where(broken, 0.0, drift)           # until the price is positive again
            instructed = positive[t] & np.isfinite(W[t]) & ~settling
            target = np.where(instructed, W[t], drift)  # no price or no instruction this bar: keep the position
            if gross_target_limit is not None:
                budget = max(0.0, gross_target_limit - float(np.abs(drift[~instructed]).sum()))
                requested = float(np.abs(target[instructed]).sum())
                if requested > budget:
                    target[instructed] *= budget / requested
            trading = np.abs(target - drift) >= tolerance   # ignore dust: differences below the rebalance tolerance are not traded
            dollar_volume = None if V is None else np.where(positive[t] & np.isfinite(V[t]), V[t] * np.where(positive[t], P[t], 0.0) * unit_value, 0.0)

            def plan(goal: np.ndarray) -> tuple[np.ndarray, float, float, float]:
                delta = np.where(trading, goal - drift, 0.0)
                part, short = np.zeros(m), 0.0
                if dollar_volume is not None:
                    room = cap_part * dollar_volume / equity
                    filled = np.clip(delta, -room, room)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        part = np.where(dollar_volume > 0, np.abs(filled) * equity / dollar_volume, 0.0)
                    short, delta = float(np.abs(delta - filled).sum()), filled
                fees = execution = 0.0
                for i in np.flatnonzero(delta):
                    notional = abs(delta[i]) * equity
                    fees += models[i].fee(P[t, i], notional / P[t, i])
                    frac = models[i].execution_frac(float(part[i]) / bars_per_day, float(P[t, i]))
                    if S is not None and np.isfinite(S[t, i]):     # this bar's own half-spread in place of the model's static one
                        frac += (S[t, i] - static_half[i]) / 1e4
                    execution += notional * frac
                return delta, fees, execution, short

            delta, fee_cost, exec_cost, short = plan(target)
            if fee_cost + exec_cost > 0:  # costs come out of equity: size the trades for the equity left after paying them
                delta, fee_cost, exec_cost, short = plan(target * (1.0 - min((fee_cost + exec_cost) / equity, 1.0)))
            unfilled += short
            n_trades += int(np.count_nonzero(delta))
            if S is not None:
                n_dated += int(np.count_nonzero((delta != 0) & np.isfinite(S[t])))
            cost = min(fee_cost + exec_cost, equity)
            totals["fees"] += fee_cost
            totals["spread_slippage_impact"] += exec_cost
            turn_path[t] = float(np.abs(delta).sum())
            new_equity = equity - cost
            held = (drift + delta) * equity / new_equity if new_equity > 0 else np.zeros(m)
            equity = new_equity
        equity_path[t] = equity
        ret_path[t] = equity / start_equity - 1.0 if start_equity > 0 else 0.0
        held_path[t] = held
        gross_path[t] = float(np.abs(held).sum())

    idx = prices.index
    returns = pd.Series(ret_path, index=idx, name="returns")
    turnover = pd.Series(turn_path, index=idx, name="turnover")
    # Statistics run over the n-1 bar-to-bar periods. Costs paid on the very first bar (possible with lag=0) are folded
    # into the first period so that total return always equals final equity over starting capital.
    periods = returns.iloc[1:].copy()
    if len(periods):
        periods.iloc[0] = (1.0 + ret_path[0]) * (1.0 + periods.iloc[0]) - 1.0
    metrics = summarize(periods, periods_per_year, turnover, pd.Series(gross_path, index=idx))
    metrics["unfilled_turnover"] = unfilled
    metrics["total_cost_frac_of_capital"] = sum(totals.values()) / capital if capital else 0.0
    return BacktestResult(
        engine="vector", fidelity="bars", equity=pd.Series(equity_path, index=idx, name="equity"), returns=returns, metrics=metrics,
        costs=totals, n_trades=n_trades, weights=pd.DataFrame(held_path, index=idx, columns=cols), turnover=turnover,
        meta={"capital": capital, "lag": lag, "tolerance": tolerance, "periods_per_year": periods_per_year, "liquidity_constrained": V is not None,
              "funding_applied": bool(F is not None and funded.any()), "positions_settled_at_series_end": n_settled, "positions_closed_at_nonpositive_price": n_liquidated,
              "cost_models": {c: mdl.describe() for c, mdl in zip(cols, models)},
              **({} if S is None else {"trades_at_dated_half_spread": n_dated}), **(meta or {})})
