"""Reproducible example — rate rotation across USDC supply markets on Ethereum, from DefiLlama's free API.

These are yields, not prices, so the natural backtest is a rotation: keep one USDC deposit in whichever of Aave v3,
Compound v3, Fluid, the Morpho Steakhouse vault and Spark Savings published the best base rate, and pay gas to move.

Engine: `mqlab.engines.vector.run_weights` on DEPOSIT-VALUE INDICES built by compounding each pool's real daily
rate (`deposit_index`). It was chosen over the settlement-spread engine because (a) a deposit compounds, which
the index does naturally and the additive spread engine does not, and (b) a move is two orders — a withdrawal and a
deposit — each paying the cost model's fixed gas (`min_fee`), which is exactly how the bar engine charges, whereas
the spread engine's per-unit fee is charged every period held.

No look-ahead: the index level for day D is the value at the END of D after earning the rate published at the end
of D (about 23:00 UTC). Target weights for day t use rates published up to the end of t, and the engine trades them
one bar later (`lag=1`): choose on the rate published at the end of day t, move during day t+1, earn from day t+2.
The rate earned on any day is therefore one published after the decision. "immediate_move" is the same strategy
moved at the snapshot itself (`lag=0`: decide on day t's published rate, earn day t+1's), still without look-ahead.

Reward-token APY is excluded (100 % haircut). Fixed window 2024-07-01..2026-11-01 (Morpho and Spark Savings join in
December 2025 when their histories start). Nothing is tuned: "rotate_daily" takes any better rate, "rotate_1pp"
moves only for more than one percentage point (a round number, not a fitted one).

    python examples/defillama.py
"""
import json

import pandas as pd

from mqlab import adapters
from mqlab.adapters import defillama as dl
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

START, END = "2024-07-01", "2026-11-01"
CANDIDATES = {"aave_v3_usdc": dl.AAVE_USDC, "compound_v3_usdc": dl.COMPOUND_USDC, "fluid_usdc": dl.FLUID_USDC,
              "morpho_steakhouse_usdc": dl.MORPHO_USDC, "spark_savings_usdc": dl.SPARK_SAVINGS_USDC}
BENCHMARK = "aave_v3_usdc"
CAPITALS = (10_000.0, 1_000_000.0)
KEYS = ("total_return", "cagr", "max_drawdown", "annual_turnover")


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict, list]:
    """Real daily curves -> (rates in percent, deposit indices, cost models, data manifests), one column per pool."""
    adapter = adapters.get("defillama")
    rates, indices, costs, manifests = {}, {}, {}, []
    for name, pool in CANDIDATES.items():
        curve = adapter.history(pool, "curve", START, END, "1d")
        rates[name], indices[name] = dl.net_rate(curve), dl.deposit_index(curve)
        costs[name] = adapter.cost_model(adapter.instrument(pool))
        manifests.append({k: curve.attrs["manifest"].get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")})
    return pd.DataFrame(rates).sort_index(), pd.DataFrame(indices).sort_index(), costs, manifests


def moves(result) -> int:
    """Switches from one pool to another (the first deposit is not a move)."""
    held = result.weights.idxmax(axis=1).where(result.weights.sum(axis=1) > 0).dropna()
    return int((held != held.shift(1)).iloc[1:].sum())


def main() -> dict:
    rates, indices, costs, manifests = load()
    daily, sticky = dl.rotation_weights(rates), dl.rotation_weights(rates, min_advantage_pp=1.0)
    hold = pd.DataFrame(0.0, index=indices.index, columns=indices.columns)
    hold[BENCHMARK] = 1.0
    run = lambda w, capital, model=costs, lag=1: run_weights(indices, w, model, capital=capital, periods_per_year=365.0, lag=lag)

    table, results = {}, {}
    for capital in CAPITALS:
        runs = {"rotate_daily": run(daily, capital), "rotate_1pp": run(sticky, capital), "rotate_daily_immediate_move": run(daily, capital, lag=0),
                "rotate_daily_frictionless": run(daily, capital, ZERO), f"hold_{BENCHMARK}": run(hold, capital)}
        results[capital] = runs
        table[f"{capital:,.0f} USD"] = {name: {**{k: r.metrics[k] for k in KEYS}, "final_usd": round(float(r.equity.iloc[-1]), 2), "moves": moves(r),
                                                "orders": r.n_trades, "gas_paid_usd": round(r.costs["fees"], 2)} for name, r in runs.items()}
    headline = results[CAPITALS[1]]["rotate_daily"]
    held = headline.weights.idxmax(axis=1).where(headline.weights.sum(axis=1) > 0)
    return {
        "market": "lending_rate", "engines": [headline.engine], "fidelity": headline.fidelity, "window": {"start": START, "end": END, "interval": "1d"},
        "instruments": {name: f"defillama:{pool}" for name, pool in CANDIDATES.items()}, "rows": int(headline.metrics["n_periods"]),
        "n_trades": headline.n_trades, "metrics": headline.metrics, "costs": headline.costs,
        "headline": f"rotate_daily at {CAPITALS[1]:,.0f} USD",
        "metrics_caveat": "Sharpe, volatility and drawdown are near-meaningless here: a compounded rate index barely moves, which is exactly "
                          "the risk a rate series hides (see risks_a_rate_series_hides). Read the returns and the gas, not the Sharpe.",
        "comparison": table,
        "share_of_days_in_each_pool": {k: round(float(v), 3) for k, v in held.value_counts(normalize=True).items()},
        "mean_base_apy_pct": {k: round(float(v), 3) for k, v in rates.mean().items()},
        "gas_per_transaction_usd": {name: round(c.min_fee, 4) for name, c in costs.items()},
        "timing": "weights for day t use rates published by the end of day t; the engine trades one bar later (lag=1) and the deposit then "
                  "earns the following days' published rates; immediate_move uses lag=0 (deposit at the snapshot)",
        "assumptions": ["reward-token APY excluded (100 % haircut)", "the day's 23:00 UTC snapshot is the rate earned over that day",
                        "gas is a stated constant per transaction (long-run mean; see the cost model notes)",
                        "the deposit is small against the pool: its own effect on the supply rate is ignored",
                        "USDC is valued at 1.00 throughout; the result is in USDC, not in USD"],
        "risks_a_rate_series_hides": list(dl.RISKS),
        "cost_model_notes": costs[BENCHMARK].notes,
        "data": manifests,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
