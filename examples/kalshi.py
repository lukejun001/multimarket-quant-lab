"""Reproducible example — Kalshi daily New York high-temperature contracts, entered at the REAL ask with the REAL fee.

Every settled market of series KXHIGHNY that closed in March-April 2026 (six strike buckets a day). Twelve hours
before each market closed (about midday in New York on the day being measured) the adapter reads the top of book
that was actually resting then. Three fixed rules are compared, each a flat 1 % of bankroll per bet, held to settlement:

  favourites   buy YES where the ask implies 85-97 %
  longshots    buy YES where the ask implies 3-15 %
  fade         sell those same longshots at their real bid (= buy NO at 1 - bid)

Fills are at the quoted ask / bid (no mid, no extra half-spread), fees are Kalshi's formula
ceil-to-cent(0.07 x contracts x P x (1 - P)), and a stake may not exceed 5 % of the contracts traded in the 24 hours
before entry. The bands, horizon and window were fixed in advance and not tuned; two months of one series is a
small sample, so read the numbers as an illustration of the mechanics, not as evidence of an edge.

    python examples/kalshi.py
"""
import json

import pandas as pd

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets

SERIES = "KXHIGHNY"
WINDOW = dict(start="2026-03-01", end="2026-05-01")
HORIZON = "12h"                       # the quote is taken this long before the market closed (floored to the hour)
FAVOURITE, LONGSHOT = (0.85, 0.97), (0.03, 0.15)
CAPITAL, STAKE_FRAC = 10_000.0, 0.01


def make_bets(events: pd.DataFrame, band: tuple[float, float], side: int, max_participation: float) -> pd.DataFrame:
    """Bets on the markets whose YES ask is inside `band`: side +1 buys YES at the ask, side -1 sells YES at the bid."""
    ask = events["yes_ask"].round(4)
    picked = events[(ask >= band[0]) & (ask <= band[1])].copy()
    picked["price"] = picked["yes_ask"] if side > 0 else picked["yes_bid"]
    picked = picked[picked["price"].notna()]
    picked["side"] = side
    risk_per_unit = picked["price"] if side > 0 else 1.0 - picked["price"]
    picked["max_stake"] = max_participation * picked["volume_24h"] * risk_per_unit      # liquidity cap from volume seen BEFORE entry
    return picked[["event_id", "entry_ts", "settle_ts", "price", "side", "payoff", "max_stake"]]


def summarize_leg(result, bets: pd.DataFrame) -> dict:
    trades = result.trades
    if trades.empty:
        return {"n_bets": 0}
    cost_per_unit = trades["risk"] / trades["units"]            # what one unit paying $1 cost on the side taken
    won = (trades["payoff"] == 1.0) if trades["side"].iloc[0] > 0 else (trades["payoff"] == 0.0)
    staked = float(trades["risk"].sum())
    return {"n_bets": int(len(trades)), "roi_on_stakes": result.metrics["roi_on_stakes"], "win_rate": float(won.mean()),
            "avg_price_paid": float(cost_per_unit.mean()), "win_rate_minus_price": float(won.mean() - cost_per_unit.mean()),
            "total_staked": staked, "fees": result.costs["fees"], "fees_frac_of_stakes": result.costs["fees"] / staked if staked else 0.0,
            "pnl": float(trades["pnl"].sum()), "final_bankroll": result.metrics["final_bankroll"],
            "bets_capped_by_liquidity": int((trades["risk"] >= trades["event_id"].map(bets.set_index("event_id")["max_stake"]) - 1e-9).sum()),
            "skipped_no_cash": result.metrics["skipped_no_cash"], "avg_stake": staked / len(trades)}


def main() -> dict:
    kalshi = adapters.get("kalshi")
    events = kalshi.history(SERIES, "events", WINDOW["start"], WINDOW["end"], HORIZON)
    cost = kalshi.series_cost_model(SERIES)
    in_longshot_band = (events["yes_ask"].round(4) >= LONGSHOT[0]) & (events["yes_ask"].round(4) <= LONGSHOT[1])
    legs = {"favourites_buy_yes_at_ask": make_bets(events, FAVOURITE, +1, cost.max_participation),
            "longshots_buy_yes_at_ask": make_bets(events, LONGSHOT, +1, cost.max_participation),
            "fade_longshots_sell_yes_at_bid": make_bets(events, LONGSHOT, -1, cost.max_participation)}
    run = lambda bets, model: run_bets(bets, model, capital=CAPITAL, sizing="flat", stake_frac=STAKE_FRAC)   # noqa: E731
    results = {name: run(bets, cost) for name, bets in legs.items()}
    free = run(legs["favourites_buy_yes_at_ask"], ZERO)
    main_leg = results["favourites_buy_yes_at_ask"]
    spread = (events["yes_ask"] - events["yes_bid"]).dropna()
    manifest = events.attrs.get("manifest", {})
    return {
        "market": "prediction_market", "engines": [main_leg.engine], "fidelity": kalshi.fidelity, "series": SERIES, "window": WINDOW,
        "horizon_before_close": HORIZON, "bands": {"favourite": FAVOURITE, "longshot": LONGSHOT},
        "n_trades": main_leg.n_trades, "metrics": main_leg.metrics, "costs": main_leg.costs,
        "universe": {
            "settled_markets": int(len(events)), "events_days": int(events["event_ticker"].nunique()),
            "first_close": str(events["close_ts"].min()), "last_close": str(events["close_ts"].max()),
            "skipped_no_ask_at_entry": int(events["yes_ask"].isna().sum()),            # nothing on offer: could not be bought, so not a candidate
            "no_bid_at_entry": int(events["yes_bid"].isna().sum()),
            "longshots_skipped_no_bid_for_the_fade": int((in_longshot_band & events["yes_bid"].isna()).sum()),
            "median_quoted_spread": float(spread.median()), "base_rate_yes": float(events["payoff"].mean()),
            "max_quote_age_hours": float(((events["entry_ts"] - events["quote_ts"]).dt.total_seconds() / 3600.0).max()),
        },
        "comparison": {name: summarize_leg(res, legs[name]) for name, res in results.items()},
        "favourites_frictionless": {"roi_on_stakes": free.metrics["roi_on_stakes"], "final_bankroll": free.metrics["final_bankroll"]},
        "fee_model": {"formula": "ceil_to_cent(0.07 * contracts * P * (1 - P)) per order, taker", "half_spread_added": 0.0,
                      "max_participation_of_24h_volume": cost.max_participation, "sources": list(cost.sources)},
        "data": {k: manifest.get(k) for k in ("symbol", "rows", "sha256", "fetched_at", "source")},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
