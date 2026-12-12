"""Reproducible example — the favourite-longshot bias at Betfair's starting price (BSP).

Every Australian and New Zealand thoroughbred WIN market that jumped in November 2024 (about 1,700 races and
17,000 runners, from the official Betfair hub file). Four fixed tests, all filled at BSP with real results:

  * back every runner whose price was under 3.0, from 3.0 to 10.0, and over 10.0;
  * lay the favourite of every race.

Runners are sorted into bands by the best back price on the exchange at the SCHEDULED off, which is known before
the race jumps and BSP is struck — banding on the BSP itself would use a number nobody has when the bet is placed.
(The same split by BSP is reported as plain level-stake arithmetic, for comparison with the literature.)

Stakes: 0.01 % of a 100,000 bankroll per bet (about AUD 10 risked: the stake for a back, the liability for a lay),
capped at 5 % of the volume really matched at BSP on that runner; runners where that cap is under the AUD 1 minimum
are skipped. ROI is profit divided by the amount risked, shown three ways: before commission, after commission as
the event engine charges it (bet by bet), and after commission netted per market, which is how Betfair charges it.
Nothing here is tuned; a losing result is the result.

    python examples/betfair_bsp.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.engines.event import run_bets

SYMBOL = "ANZ_Thoroughbreds.WIN"
WINDOW = dict(start="2024-11-01", end="2024-12-01")
BANDS = (("under_3", 1.0, 3.0), ("3_to_10", 3.0, 10.0), ("over_10", 10.0, np.inf))
CAPITAL, STAKE_FRAC = 100_000.0, 0.0001
MIN_STAKE = 1.0


def _report(bets: pd.DataFrame, models: dict) -> tuple[dict, object]:
    """Run one set of bets and report ROI on the amount risked before and after commission."""
    result = run_bets(bets, models, capital=CAPITAL, sizing="flat", stake_frac=STAKE_FRAC)
    trades = result.trades
    gross = trades["pnl"] + trades["commission"]                      # entry fees are zero on Betfair
    risked = float(trades["risk"].sum())
    rate = bets.drop_duplicates("event_id").set_index("event_id")["mbr"]
    per_market = gross.groupby(trades["event_id"]).sum()
    netted = float((per_market.clip(lower=0.0) * rate.reindex(per_market.index)).sum())    # Betfair's rule: once per market, on the net
    return {
        "n_bets": int(len(trades)), "n_markets": int(trades["event_id"].nunique()), "risked": round(risked, 2),
        "avg_bsp": round(float((1.0 / trades["price"]).mean()), 2), "win_rate": round(float((trades["pnl"] > 0).mean()), 4),
        "roi_before_commission": round(float(gross.sum()) / risked, 5),
        "roi_after_commission_engine": round(float(trades["pnl"].sum()) / risked, 5),
        "roi_after_commission_netted_per_market": round((float(gross.sum()) - netted) / risked, 5),
        "commission_engine": round(float(trades["commission"].sum()), 2), "commission_netted_per_market": round(netted, 2),
        "bets_with_cap_below_starting_stake": int((bets["max_stake"] < STAKE_FRAC * CAPITAL).sum()),
        "skipped_no_cash": int(result.metrics["skipped_no_cash"]),
    }, result


def main() -> dict:
    adapter = adapters.get("betfair_bsp")
    events = adapter.history(SYMBOL, "events", WINDOW["start"], WINDOW["end"], "native")
    models = adapter.cost_models(adapter.instrument(SYMBOL))
    book = events.groupby("event_id")["book_sum"].first()

    # Only what was known before the off decides a bet: the back price quoted at the scheduled off, in markets that had not yet jumped.
    known = events[events["quote_before_off"] & events["best_back_at_off"].notna() & ~events["void"] & (events["max_stake"] >= MIN_STAKE)]
    backs = known.assign(side=1)
    favourite = known.sort_values(["best_back_at_off", "tab_number"], kind="stable").groupby("event_id", sort=False).head(1)
    lays = favourite.assign(side=-1, max_stake=favourite["max_lay_liability"])

    everything, run_all = _report(backs, models)
    bands = {name: _report(backs[(backs["best_back_at_off"] >= lo) & (backs["best_back_at_off"] < hi)], models)[0] for name, lo, hi in BANDS}
    lay_favourite = _report(lays, models)[0]

    level = events[~events["void"]].assign(profit=lambda d: d["payoff"] * d["bsp"] - 1.0)       # 1 unit on every runner, no cap, no commission
    by_bsp = {name: {"n": int(len(g)), "roi_before_commission": round(float(g["profit"].mean()), 5)}
              for name, lo, hi in BANDS for g in [level[(level["bsp"] >= lo) & (level["bsp"] < hi)]]}

    manifest = events.attrs["manifest"]
    return {
        "market": "betting_exchange", "engines": [run_all.engine], "fidelity": run_all.fidelity, "instruments": [f"betfair_bsp:{SYMBOL}"],
        "window": WINDOW, "rows": int(len(events)), "n_markets": int(events["event_id"].nunique()),
        "n_trades": run_all.n_trades, "metrics": run_all.metrics, "costs": run_all.costs,
        "back_every_runner": everything,
        "back_by_band_of_price_at_scheduled_off": bands,
        "lay_the_favourite": {**lay_favourite, "note": "risked = liability; ROI is profit / liability"},
        "level_stakes_by_bsp_band_not_executable": by_bsp,
        "exchange_structure": {
            "book_sum_median": round(float(book.median()), 4), "book_sum_p05": round(float(book.quantile(0.05)), 4),
            "book_sum_p95": round(float(book.quantile(0.95)), 4), "share_of_books_within_10pct_of_1": round(float(((book > 0.9) & (book < 1.1)).mean()), 4),
            "dead_heat_markets": int(events.groupby("event_id")["dead_heat"].any().sum()),
            "back_all_in_proportion_roi_before_commission": round(float(events["payoff"].sum() / events["price"].sum() - 1.0), 5)},
        "commission_rates_used": {k: int(v) for k, v in events["mbr"].value_counts().sort_index().items()},
        "note": "Betfair nets commission per market; the events carry market_id so the engine does the same (the third ROI column recomputes it independently). Banding uses the pre-off quote, fills are at BSP.",
        "data": [{k: manifest.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")}],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
