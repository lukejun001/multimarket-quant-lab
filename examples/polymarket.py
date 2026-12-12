"""Reproducible example — the favourite-longshot bias on Polymarket's resolved binary markets.

The classic betting-market finding is that favourites are under-priced and longshots over-priced. Tested here on
every resolved binary market whose scheduled end date fell in the first half of 2025 and that traded at least
2,000,000 USD: each outcome token's price 24 hours before the market's scheduled time (real 1-minute price
history; see the adapter docstring for why the schedule, not the actual close, is the anchor) and its real payoff.

  * favourites: back every token priced 0.80-0.95;   * longshots: back every token priced 0.05-0.20.

Both bands were fixed before looking at any result and nothing is tuned. Bets go through the event engine with a
flat 0.5 % of bankroll per bet, capped by the adapter's liquidity rule (`max_stake`), paying TODAY's top taker fee
coefficient (0.05; these markets were actually fee-free in 2025) and the assumed spread and slippage. Each run is
shown next to its frictionless twin, with the win rate against the average price paid and how many standard errors
apart they are. Only tokens still open 24 hours before their schedule can be bet, which leaves a few dozen bets per
band: read the result as an illustration of the method, not as evidence of an edge in either direction.

Caveats: no historical book exists, so fills at the sampled price plus an assumed spread are optimistic for thin
markets; the two tokens of one market (and the legs of one multi-outcome event) are not independent bets; and the
minimum-volume filter uses lifetime volume. International Polymarket is closed to US persons — research only.

    python examples/polymarket.py
"""
import json
import math

import pandas as pd

from mqlab import Lab
from mqlab.adapters.polymarket import DEFAULT_FEE_RATE, fee_model
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets

EVENTS = "polymarket:all@v2000000"
WINDOW = dict(start="2025-01-01", end="2025-07-01", interval="1d")     # scheduled end dates; entry 24 hours before the schedule
BANDS = {"favourites": (0.80, 0.95), "longshots": (0.05, 0.20)}
SIZING = dict(capital=100_000.0, sizing="flat", stake_frac=0.005)
BUCKETS = [0.0, 0.05, 0.20, 0.40, 0.60, 0.80, 0.95, 1.0]


def _summary(result) -> dict:
    trades = result.trades
    won, quoted, n = trades["payoff"] > 0.5, float(trades["price"].mean()), len(trades)
    return {"n_bets": int(n), "roi_on_stakes": result.metrics["roi_on_stakes"], "total_staked": result.metrics["total_staked"],
            "win_rate": float(won.mean()), "avg_price_quoted": quoted, "avg_price_paid": float(trades["fill"].mean()),
            # how many standard errors the win rate is from the quoted price, treating bets as independent (they are not quite)
            "win_rate_minus_price_z": float((won.mean() - quoted) / math.sqrt(quoted * (1.0 - quoted) / n)),
            "fees": result.costs["fees"], "spread_slippage": result.costs["spread_slippage_impact"],
            "final_bankroll": result.metrics["final_bankroll"], "skipped_no_cash": result.metrics["skipped_no_cash"]}


def main() -> dict:
    lab = Lab()
    events = lab.history(EVENTS, "events", **WINDOW)
    cost = fee_model(DEFAULT_FEE_RATE)
    runs, results = {}, {}
    for name, (low, high) in BANDS.items():
        bets = events[(events["price"] >= low) & (events["price"] <= high)].assign(side=1).reset_index(drop=True)
        results[name] = run_bets(bets, cost, **SIZING)
        runs[f"{name}_net"] = _summary(results[name])
        runs[f"{name}_frictionless"] = _summary(run_bets(bets, ZERO, **SIZING))
    buckets = pd.cut(events["price"], BUCKETS)
    calibration = [{"price_bucket": str(bucket), "tokens": int(len(group)), "avg_price": float(group["price"].mean()), "win_rate": float(group["payoff"].mean())}
                   for bucket, group in events.groupby(buckets, observed=True)]
    main_run = results["favourites"]
    return {
        "market": "prediction_market", "engines": [main_run.engine], "fidelity": main_run.fidelity, "events": EVENTS, "window": WINDOW,
        "bands": BANDS, "sizing": SIZING, "rows": int(len(events)), "markets": int(events["event_id"].nunique()),
        "first_entry": str(events["entry_ts"].min()), "last_settlement": str(events["settle_ts"].max()),
        "selection": events.attrs.get("selection"), "n_trades": main_run.n_trades, "metrics": main_run.metrics, "costs": main_run.costs,
        "comparison": runs, "calibration_24h_before_schedule": calibration, "cost_model": cost.describe(),
        "data": {k: events.attrs["manifest"].get(k) for k in ("rows", "first_ts", "last_ts", "sha256", "fetched_at")},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
