"""Reproducible example — calibration of Manifold Markets (PLAY MONEY: every number below is in mana, not dollars).

Universe: every resolved binary market created 1-10 June 2023 that attracted at least 20 unique bettors.
For each, the probability 24 hours before the market closed is compared with how it resolved.

Rule (fixed, not tuned): trust the crowd at the extremes — buy YES when the probability is above 80 %, buy NO when it
is below 20 %, 1 % of the bankroll per bet, never more than 5 % of the market's liquidity, hold to resolution.
A lay is a purchase of NO shares at 1 - p, so it is entered as a back of NO: the assumed AMM price impact (2.5 %) then
applies to the price actually paid. Cancelled markets are voids (stake returned), partial (`MKT`) resolutions pay the
resolution probability. Compared with the frictionless run and with the opposite rule (fade the crowd).

Caveat built into the data: the 24 hours are measured back from the actual close, and creators often resolve early,
so part of this "edge" is knowing when the market would end. See the adapter's limitations.

    python examples/manifold.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets

UNIVERSE, WINDOW = "resolved@24+20", dict(start="2023-06-01", end="2023-06-11")
HIGH, LOW, STAKE = 0.80, 0.20, 0.01
KEYS = ("n_bets", "bet_win_rate", "avg_price", "roi_on_stakes", "total_return", "max_drawdown", "skipped_no_cash")


def as_purchases(events: pd.DataFrame, buy_yes: pd.Series, buy_no: pd.Series) -> pd.DataFrame:
    """Bets as purchases: YES shares at p, or NO shares at 1 - p (payoff 1 - YES payoff; a void still pays the price)."""
    yes = events[buy_yes].assign(side=1, bought="YES")
    no = events[buy_no].assign(side=1, bought="NO")
    no = no.assign(price=1.0 - no["price"], payoff=1.0 - no["payoff"])
    return pd.concat([yes, no]).sort_values(["entry_ts", "event_id"])


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("manifold")
    events = adapter.history(UNIVERSE, "events", WINDOW["start"], WINDOW["end"])
    costs = adapter.cost_model(adapter.instrument(events["event_id"].iloc[0]))
    crowd = as_purchases(events, events["price"] > HIGH, events["price"] < LOW)
    fade = as_purchases(events, events["price"] < LOW, events["price"] > HIGH)

    def run(bets: pd.DataFrame, model=costs):
        return run_bets(bets, model, capital=10_000.0, sizing="flat", stake_frac=STAKE)

    net, frictionless, faded = run(crowd), run(crowd, ZERO), run(fade)
    decided = events[events["resolution"].isin(["YES", "NO"])]
    buckets = pd.cut(decided["price"], [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    calibration = [{"probability_24h_before_close": str(k), "markets": int(len(g)), "mean_probability": float(g["price"].mean()),
                    "resolved_yes": float(g["payoff"].mean())} for k, g in decided.groupby(buckets, observed=True)]
    return {
        "market": "prediction_market", "currency": "MANA (play money)", "engines": [net.engine], "fidelity": net.fidelity,
        "universe": UNIVERSE, "window_markets_created": WINDOW,
        "rule": f"buy YES above {HIGH:.0%}, buy NO below {LOW:.0%}, 24h before close; flat {STAKE:.0%} of bankroll capped at 5% of liquidity",
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs, "cost_model": costs.describe(),
        "data": {"resolved_markets": int(len(events)), "resolutions": {k: int(v) for k, v in events["resolution"].value_counts().items()},
                 "voids": int(events["void"].sum()), "first_entry": str(events["entry_ts"].min()), "last_settlement": str(events["settle_ts"].max()),
                 "brier_score_24h_before_close": float(((decided["price"] - decided["payoff"]) ** 2).mean()),
                 "median_unique_bettors": float(events["unique_bettors"].median()), "median_max_stake_mana": float(events["max_stake"].median())},
        "calibration": calibration,
        "comparison": {
            "follow_the_crowd_net": {k: net.metrics[k] for k in KEYS},
            "follow_the_crowd_frictionless": {k: frictionless.metrics[k] for k in KEYS},
            "fade_the_crowd_net": {k: faded.metrics[k] for k in KEYS},
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
