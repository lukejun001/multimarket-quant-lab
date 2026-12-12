"""Reproducible example — football match odds from football-data.co.uk (bookmakers and Betfair Exchange).

Five full seasons (2019/20-2023/24) of the Premier League, La Liga and the Bundesliga, 1X2 market, flat stakes
through the event engine (`run_bets`: stakes locked from kick-off to full time, GBP 500 stake cap assumed):

  (a) naive   back every home team at the closing odds of each source (market maximum, market average, Pinnacle,
              Bet365). Expected: lose roughly that source's margin - which for the market MAXIMUM is about zero or
              slightly negative, because the best price of many bookmakers sums to a book at or below 100 %.
  (b) value   back a selection when the market-maximum closing odds exceed the fair odds implied by Pinnacle's
              closing line (margin removed by proportional normalisation) by more than 2 %.
  (c) exchange  2024/25 only (the first season with Betfair Exchange odds): back every home team at the exchange
              closing odds, with and without the 5 % commission on net winnings.

WHAT IS KNOWABLE WHEN. Closing odds are only known at kick-off. Every rule here reads closing columns, so every bet
is a bet placed AT THE CLOSE. Rule (b) compares two closing snapshots and so assumes the best bookmaker's price and
Pinnacle's price were on offer at the same instant, and that the best price could be taken - neither is checkable
from one snapshot per book, the best price sits at a different bookmaker each time, and soft bookmakers limit
accounts that bet this way. Read (b) as an upper bound on paper, not as an achievable return.

Nothing is tuned: leagues, seasons, the 2 % threshold and the stake were fixed before the first run.

    python examples/football_data.py
"""
import json

import pandas as pd

from mqlab import adapters
from mqlab.adapters.football_data import VENUE_EXCHANGE, overround, remove_margin, selection_table, to_bets
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets

LEAGUES = ("E0", "SP1", "D1")
SEASONS = ("1920", "2021", "2122", "2223", "2324")
EXCHANGE_SEASON = "2425"
THRESHOLD = 0.02                      # (b): best closing odds must beat Pinnacle's margin-free odds by more than this
SUSPECT_MAX_BOOK = -0.05              # a market-maximum book more than 5 % under 100 % is treated as a stale or mis-recorded quote
CAPITAL, STAKE_FRAC = 100_000.0, 0.001
CLOSING = ("pinnacle_close", "bet365_close", "avg_close", "max_close")


def load(adapter, seasons) -> tuple[pd.DataFrame, list[dict]]:
    frames = [adapter.history(f"{league}/{season}", "events", None, None, "native") for season in seasons for league in LEAGUES]
    manifests = [{k: f.attrs["manifest"].get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for f in frames]
    return pd.concat(frames, ignore_index=True), manifests


def simulate(bets: pd.DataFrame, costs) -> dict:
    result = run_bets(bets, costs, capital=CAPITAL, stake_frac=STAKE_FRAC)
    unit = bets["payoff"] / bets["price"] - 1.0                       # one unit on every bet, no bankroll: the textbook yield
    level, error = float(unit.mean()), float(unit.std(ddof=1) / len(unit) ** 0.5)
    return {"result": result, "summary": {
        "n_bets": result.metrics["n_bets"], "roi_on_stakes": round(result.metrics["roi_on_stakes"], 5), "roi_level_stakes_direct": round(level, 5),
        "roi_std_error": round(error, 5),                             # sampling noise of the level-stakes yield: read every ROI against it
        "win_rate": round(result.metrics["bet_win_rate"], 4), "avg_odds": round(float(bets["odds"].mean()), 3),
        "total_staked": round(result.metrics["total_staked"], 2), "final_bankroll": round(result.metrics["final_bankroll"], 2),
        "profit_commission": round(result.costs["profit_commission"], 2), "skipped_no_cash": result.metrics["skipped_no_cash"]}}


def margins(events: pd.DataFrame) -> dict:
    out = {}
    for source in [c[5:] for c in events.columns if c.startswith("odds_")]:
        table = selection_table(events, source)
        if len(table):
            out[source] = {"matches": int(len(table)), "avg_overround": round(float(overround(table).mean()), 5)}
    return out


def value_bets(events: pd.DataFrame, source: str, drop_suspect: bool) -> pd.DataFrame:
    fair = remove_margin(selection_table(events, "pinnacle_close"), "proportional").stack().rename("p_model").reset_index()
    bets = to_bets(events, source).merge(fair, on=["event_id", "selection"], how="inner")
    if drop_suspect:
        book = overround(selection_table(events, source))
        bets = bets[~bets["event_id"].isin(book.index[book < SUSPECT_MAX_BOOK])]
    return bets[bets["odds"] > (1.0 + THRESHOLD) / bets["p_model"]].reset_index(drop=True)


def main() -> dict:
    adapter = adapters.get("football_data")
    costs = adapter.cost_models()
    events, manifests = load(adapter, SEASONS)
    matches = int(events["event_id"].nunique())
    book = margins(events)

    naive = {}
    for source in CLOSING[::-1]:
        bets = to_bets(events, source)
        margin = book[source]["avg_overround"]                       # a bettor with no skill expects 1 / (1 + margin) - 1 per unit staked
        naive[source] = {**simulate(bets[bets["selection"] == "home"], costs)["summary"], "avg_overround_of_source": margin,
                         "roi_expected_from_margin": round(1.0 / (1.0 + margin) - 1.0, 5)}

    suspect = overround(selection_table(events, "max_close"))
    suspect = suspect[suspect < SUSPECT_MAX_BOOK]
    headline = simulate(value_bets(events, "max_close", drop_suspect=True), costs)
    as_recorded = simulate(value_bets(events, "max_close", drop_suspect=False), costs)
    one_book = simulate(value_bets(events, "bet365_close", drop_suspect=False), costs)
    trades = headline["result"].trades
    by_season = trades.assign(season=trades["event_id"].str.extract(r"/(\d{4}):")[0]).groupby("season")
    quotes = events.loc[events["market"] == "1x2", ["event_id", "selection", "odds_max_pre"]]
    picked = value_bets(events, "max_close", drop_suspect=True).merge(quotes, on=["event_id", "selection"])
    value = {"threshold": THRESHOLD, "fair_odds": "Pinnacle closing 1X2, margin removed by proportional normalisation",
             "at_market_max_close": headline["summary"],
             "share_of_those_bets_where_max_close_equals_max_pre": round(float((picked["odds"] == picked["odds_max_pre"]).mean()), 4),
             "at_market_max_close_by_season": {s: {"n_bets": int(len(g)), "roi_on_stakes": round(float(g["pnl"].sum() / g["risk"].sum()), 5)} for s, g in by_season},
             "at_market_max_close_including_suspect_rows": as_recorded["summary"],
             "suspect_rows": {"rule": f"market-maximum closing book below {1 + SUSPECT_MAX_BOOK:.2f} (an arbitrage of more than 5 % across bookmakers at the "
                                      "close is taken to be a stale or mis-recorded quote, not a takeable price); excluded from the headline, included in the line above",
                              "matches": int(len(suspect)), "event_ids": list(suspect.index[:20])},
             "at_bet365_close_only": one_book["summary"]}

    exchange_events, exchange_manifests = load(adapter, (EXCHANGE_SEASON,))
    home = to_bets(exchange_events, "betfair_ex_close")
    home = home[home["selection"] == "home"]
    pinnacle_home = to_bets(exchange_events, "pinnacle_close")
    pinnacle_home = pinnacle_home[(pinnacle_home["selection"] == "home") & pinnacle_home["event_id"].isin(home["event_id"])]
    exchange = {"season": EXCHANGE_SEASON, "commission_on_net_winnings": costs[VENUE_EXCHANGE].profit_fee_frac,
                "avg_overround": {k: v for k, v in margins(exchange_events).items() if k in ("betfair_ex_close", "pinnacle_close", "max_close")},
                "home_at_betfair_exchange_close_net": simulate(home, costs)["summary"],
                "home_at_betfair_exchange_close_no_commission": simulate(home, ZERO)["summary"],
                "home_at_pinnacle_close_same_matches": simulate(pinnacle_home, costs)["summary"]}

    result = headline["result"]
    return {
        "market": "sportsbook_odds", "markets": ["sportsbook_odds", "betting_exchange"], "engines": [result.engine], "fidelity": result.fidelity,
        "instruments": [m["symbol"] for m in manifests + exchange_manifests], "leagues": list(LEAGUES), "seasons": list(SEASONS), "matches": matches,
        "n_trades": result.n_trades, "metrics": result.metrics, "costs": result.costs,
        "knowable_when": "Closing odds are only known at kick-off, so every bet here is placed AT THE CLOSE (entry_ts = kick-off). The value rule "
                         "compares two closing snapshots: it assumes the best bookmaker's price and Pinnacle's were available simultaneously "
                         "and that the best price could be taken, which the data cannot confirm.",
        "avg_overround_by_source": book,
        "naive_back_every_home_team": naive,
        "value_rule": value,
        "betfair_exchange": exchange,
        "cost_models": {venue: model.describe() for venue, model in costs.items()},
        "caveats": ["Bookmaker commission is zero because the margin is in the odds; the loss in (a) is that margin.",
                    "The market maximum is the best of many bookmakers at one snapshot: taking it every time needs funded, unrestricted accounts "
                    "everywhere, and bookmakers limit accounts that win - the engine cannot model that.",
                    "GBP 500 stake cap per bet is an assumption; no limits, liquidity or matched volume are in the data.",
                    "Fixed leagues, seasons, threshold and stake; nothing was tuned."],
        "data": manifests + exchange_manifests,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
