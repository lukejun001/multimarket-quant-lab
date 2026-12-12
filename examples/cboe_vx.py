"""Reproducible example — VIX futures with real individual contracts, explicit rolls and cash settlement.

The volatility risk premium, 2013-2024, traded the way it has to be traded: a position in the actual front-month
contract, rolled five trading days before expiry by selling one contract and buying the next (both legs pay half a
tick plus fees), sized at a quarter of the account.

  1. Always short the front month.
  2. Short the front month only when the curve was in contango at the PREVIOUS close (front settle below the second
     month's); otherwise flat.
  3. Always long the front month (what buying "protection" and rolling it costs).

February 2018 ("Volmageddon") and March 2020 are in the window on purpose.

    python examples/cboe_vx.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.adapters.cboe_vx import held_contract, roll_weights
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

START, END = "2013-03-01", "2025-01-01"
SIZE = 0.25
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def main() -> dict:
    lab = Lab()
    vx = lab.adapter("cboe_vx")
    symbols = vx.contract_symbols(START, "2025-04-01")                       # monthly contracts expiring through the window, plus the next ones to roll into
    ids = [f"cboe_vx:{s}" for s in symbols]
    closes = lab.panel(ids, "2012-06-01", END, "1d", "close")
    closes = closes[closes.index >= pd.Timestamp(START, tz="UTC")]
    volumes = lab.panel(ids, "2012-06-01", END, "1d", "volume").reindex(closes.index)
    days = closes.index
    instruments = {i: vx.instrument(i.split(":", 1)[1]) for i in ids}
    models = {i: vx.cost_model(inst) for i, inst in instruments.items()}
    multipliers = {i: inst.multiplier for i, inst in instruments.items()}          # one contract = $1,000 per point

    front = held_contract(days, symbols, rank=0)
    second = held_contract(days, symbols, rank=1)
    front_px = pd.Series([closes.at[d, f"cboe_vx:{s}"] if s else float("nan") for d, s in zip(days, front)], index=days)
    second_px = pd.Series([closes.at[d, f"cboe_vx:{s}"] if s else float("nan") for d, s in zip(days, second)], index=days)
    contango = (front_px < second_px)                                        # known at each close; the engine trades it one bar later (lag=1)

    def run(exposure, costs=models, liquidity=True):
        weights = roll_weights(days, symbols, exposure)
        return run_weights(closes, weights, costs, volumes=volumes if liquidity else None, multipliers=multipliers, capital=1_000_000.0,
                           periods_per_year=252.0, lag=1)

    short = run(-SIZE)
    short_free = run(-SIZE, ZERO, liquidity=False)
    filtered = run(contango.map({True: -SIZE, False: 0.0}))
    long = run(SIZE)

    def pick(r):
        worst = r.returns.idxmin()
        return {**{k: r.metrics[k] for k in KEYS}, "n_trades": r.n_trades, "fees_and_spread": r.costs["fees"], "impact": r.costs["spread_slippage_impact"],
                "worst_day": str(worst.date()), "worst_day_return": float(r.returns.min())}

    return {
        "market": "volatility futures", "engines": [short.engine], "fidelity": short.fidelity, "window": [START, END],
        "contracts_used": len(symbols), "position_size": SIZE, "share_of_days_in_contango": float(contango.mean()),
        "n_trades": short.n_trades, "metrics": short.metrics, "costs": short.costs,
        "comparison": {"always_short_front_net": pick(short), "always_short_front_frictionless": pick(short_free),
                       "short_only_in_contango_net": pick(filtered), "always_long_front_net": pick(long)},
        "return_on_2018-02-05": {"always_short": float(short.returns.loc[pd.Timestamp("2018-02-05", tz="UTC")]),
                                 "front_contract_settle_move": float(front_px.loc[pd.Timestamp("2018-02-05", tz="UTC")] / front_px.loc[pd.Timestamp("2018-02-02", tz="UTC")] - 1)},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
