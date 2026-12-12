"""Reproducible example — ForecastEx event contracts (economic releases), settled September-December 2024.

Rule (fixed, not tuned): seven days before a contract settles, buy whichever side (YES or NO — nothing can be sold
short on ForecastEx) closed at $0.80 or more, 2 % of the bankroll per bet, and hold to settlement. Fifteen
economic-indicator products (Fed funds, CPI, payrolls, unemployment, GDP, jobless claims, ...).

The entry price is the exchange's daily closing price. On days the contract did not trade that is a carried-forward
last match, so the same rule is also run on the subset whose price really printed that day, at zero cost, and
inverted (buy the long shots priced $0.20 or less). In this window the exchange's $0.01 was inside the prices
(every matched pair cost $1.01), so the cost model charges no separate fee, only the assumed spread.

    python examples/forecastex.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets

PRODUCTS = ["FF", "CPIY", "CPIC", "UNR", "PREMP", "RGDP", "PCEY", "PPIY", "RSM", "IJC", "HS", "BPMI", "CS", "USDR", "OP"]
WINDOW = dict(start="2024-09-01", end="2025-01-01")
FAVOURITE, LONGSHOT, STAKE = 0.80, 0.20, 0.02
KEYS = ("n_bets", "bet_win_rate", "avg_price", "roi_on_stakes", "total_return", "max_drawdown")


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("forecastex")
    events = pd.concat([adapter.history(p, "events", WINDOW["start"], WINDOW["end"]) for p in PRODUCTS], ignore_index=True)
    events["side"] = 1                                           # every position on this exchange is a purchase
    costs = adapter.cost_model(adapter.instrument("FF_091924_4.875"))      # a 2024 contract: the fee-inside-price regime

    def run(bets: pd.DataFrame, model=costs):
        return run_bets(bets, model, capital=10_000.0, sizing="flat", stake_frac=STAKE)

    favourites = events[events["price"] >= FAVOURITE]
    main_run = run(favourites)
    printed = run(favourites[favourites["entry_volume"] > 0])
    frictionless = run(favourites, ZERO)
    longshots = run(events[events["price"] <= LONGSHOT])
    yes = events[events["side_name"] == "YES"]
    return {
        "market": "prediction_market", "engines": [main_run.engine], "fidelity": main_run.fidelity, "products": PRODUCTS, "window": WINDOW,
        "rule": f"buy the side priced >= {FAVOURITE} seven days before settlement; flat {STAKE:.0%} of bankroll",
        "n_trades": main_run.n_trades, "metrics": main_run.metrics, "costs": main_run.costs,
        "cost_model": costs.describe(),
        "data": {"settled_contract_sides": int(len(events)), "settled_contracts": int(events["contract"].nunique()),
                 "sides_that_traded_on_the_entry_day": int((events["entry_volume"] > 0).sum()),
                 "first_settlement": str(events["settle_ts"].min()), "last_settlement": str(events["settle_ts"].max()),
                 "yes_resolution_rate": float(yes["payoff"].mean()), "mean_yes_price_7d_before": float(yes["price"].mean()),
                 "yes_plus_no_price": sorted(set((events["price"] + events["price_other_side"]).round(2)))},
        "comparison": {
            "favourites_net": {k: main_run.metrics[k] for k in KEYS},
            "favourites_frictionless": {k: frictionless.metrics[k] for k in KEYS},
            "favourites_only_prices_that_printed_that_day": {k: printed.metrics[k] for k in KEYS},
            "longshots_net": {k: longshots.metrics[k] for k in KEYS},
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
