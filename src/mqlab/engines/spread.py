"""Settlement-spread engine: each period you hold a quantity whose profit is `quantity x (settle - entry)`.

For markets that are not "buy an asset and watch its price": a position is opened at one published price and
settled against another, period by period, and prices may be zero or negative. Examples:
  * electricity virtual bids — entry = day-ahead price, settle = real-time price, quantity in MWh per hour;
  * weather or index contracts — entry = contract price, settle = the realised index;
  * any fixed-for-floating swap leg observed per period.

Profit is additive (currency), so percentage-return engines do not apply. The account is `capital` plus the
running sum of period profits, less costs from the `CostModel`: `fee_per_unit` per unit of |quantity| (uplift,
clearing or exchange fee), `fee_bps` on |entry x quantity|, and half-spread/slippage on the same notional.

NO LOOK-AHEAD IS ENFORCED HERE: `quantity` for a period must have been decided before that period's entry price
was known (a day-ahead bid is submitted the day before). Build it with a shift; the tests of each adapter that
uses this engine check that. Fidelity tier: "settlement" — published clearing prices; no bid curve, no rejection
of bids, no credit/collateral rules.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from mqlab.costs import CostModel
from mqlab.engines.base import BacktestResult
from mqlab.metrics import summarize


def run_spread(entry: pd.DataFrame, settle: pd.DataFrame, quantity: pd.DataFrame, costs: CostModel | Mapping[str, CostModel], *,
               capital: float = 1_000_000.0, periods_per_year: float = 8760.0, multiplier: float = 1.0, meta: dict | None = None) -> BacktestResult:
    """`entry`, `settle`, `quantity`: same index (periods) and columns (locations/contracts). Positive quantity profits when settle > entry."""
    if isinstance(entry, pd.Series):
        entry, settle, quantity = entry.to_frame("x"), settle.to_frame("x"), quantity.to_frame("x")
    cols = list(entry.columns)
    settle, quantity = settle.reindex(index=entry.index, columns=cols), quantity.reindex(index=entry.index, columns=cols)
    E, S = entry.to_numpy(dtype=float), settle.to_numpy(dtype=float)
    Q = np.where(np.isfinite(E) & np.isfinite(S), np.nan_to_num(quantity.to_numpy(dtype=float)), 0.0)   # no price on either leg: no position
    models = [costs if isinstance(costs, CostModel) else costs[c] for c in cols]
    gross = Q * (np.nan_to_num(S) - np.nan_to_num(E)) * multiplier
    notional = np.abs(np.nan_to_num(E) * Q) * multiplier
    fees = np.column_stack([np.abs(Q[:, i]) * m.fee_per_unit + notional[:, i] * m.fee_bps / 1e4 for i, m in enumerate(models)])
    execution = np.column_stack([notional[:, i] * m.execution_frac() + np.abs(Q[:, i]) * multiplier * m.half_spread_abs for i, m in enumerate(models)])
    pnl = (gross - fees - execution).sum(axis=1)

    equity = np.empty(len(pnl))
    level, ruined = float(capital), False
    for t, p in enumerate(pnl):
        if not ruined:
            level += p
            if level <= 0:
                level, ruined = 0.0, True      # the account is gone; later periods are not traded
        equity[t] = level
    eq = pd.Series(equity, index=entry.index, name="equity")
    previous = eq.shift(1).fillna(capital)
    returns = (eq / previous - 1.0).where(previous > 0, 0.0).rename("returns")
    traded = np.abs(Q) > 0
    active = pnl[traded.any(axis=1)]
    metrics = summarize(returns, periods_per_year)
    metrics.update({
        "total_pnl": float(eq.iloc[-1] - capital) if len(eq) else 0.0, "gross_pnl": float(gross.sum()), "units_traded": float(np.abs(Q).sum()),
        "pnl_per_unit": float(pnl.sum() / np.abs(Q).sum()) if np.abs(Q).sum() else 0.0,
        "period_win_rate": float((active > 0).mean()) if len(active) else 0.0, "worst_period_pnl": float(pnl.min()) if len(pnl) else 0.0,
        "ruined": ruined})
    return BacktestResult(engine="spread", fidelity="settlement", equity=eq, returns=returns, metrics=metrics,
                          costs={"fees": float(fees.sum()), "spread_slippage_impact": float(execution.sum())}, n_trades=int(traded.sum()),
                          weights=pd.DataFrame(Q, index=entry.index, columns=cols),
                          meta={"capital": capital, "periods_per_year": periods_per_year, "multiplier": multiplier,
                                "cost_models": {c: m.describe() for c, m in zip(cols, models)}, **(meta or {})})
