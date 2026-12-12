"""Your own trading idea, judged by the lab exactly like every other idea. Copy this file, edit it, then run

    python -m mqlab submit my_first_idea.py

What happens: the lab reads IDEA below as plain text (nothing in this file runs on your machine outside the sandbox),
checks that the universe is open and that the idea is new, then runs `signal` inside a no-network Docker container
(Docker must be running: `python -m mqlab doctor` checks it), re-runs it on shortened histories to catch look-ahead,
measures how often it trades and what that costs, and judges the result: walk-forward out of sample, after costs,
adjusted for luck. The verdict is recorded in your ledger (data/experiments.sqlite); `python -m mqlab app` shows it.
No model is needed. If one is configured (MQLAB_LLM), it is asked whether the idea repeats an earlier one; `--no-llm`
skips that.

THE CONTRACT
  IDEA        a plain dict literal (no computed values):
                title        unique in your ledger (a title can be used once: change it for every new idea)
                reason       the mechanism, why it should persist, and what would show it is wrong
                universe     a key from `python -m mqlab universes` ("open_for_research")
                instruments  "all", or a list of instrument ids from that universe
  PARAM_GRID  parameter name -> list of values; at most 8 combinations in total. Each combination is a trial, and
              trials raise the bar the idea must clear: keep it small. {} runs the signal once with params = {}.
  signal(prices, volumes, funding, params, features) -> DataFrame
              prices    completed-bar closes, one column per instrument, indexed by UTC bar time; NaN where there is
                        no price (not yet listed, delisted)
              volumes   units traded per bar, same shape, or None
              funding   perpetual funding per bar, or None (None for ETFs)
              params    one combination from PARAM_GRID
              features  dict or None: "open", "high", "low" like prices; "context" (market-wide daily series such as
                        vix, us10y_yield, already lagged to when they were published); "calendar" (trading_day_of_month,
                        trading_days_to_month_end, fomc_day, ...). Check a column exists before using it.
              Return target weights as fractions of equity with exactly prices.index and prices.columns: 0.25 =
              a quarter of the account long, negative = short, 0 = flat, NaN = keep whatever is held. The row's
              absolute weights are capped at 1.0 in total (no leverage).

HOW TIMING (LAG) WORKS
  A weight set on bar t may use data up to and including bar t. It is traded at the close of bar t+1 and earns from
  there on. On daily bars: decide with Monday's close, buy at Tuesday's close, earn from Wednesday. The lab enforces
  this: it re-runs the signal on histories cut at several points, and if any earlier weight changes when later data
  is removed, the idea is rejected for look-ahead. So never use future rows: no shift(-1), no centered windows, no
  statistics over the whole sample.

COSTS AND TRADES
  Every change of weight pays the venue's fee, spread and slippage. Return NaN on bars where nothing should change
  (here: every day except the first trading day of a month). Code that trades fewer than 10 times, or would spend more
  than about a quarter of the account a year on costs, is sent back before any backtest.

This example: once a month, hold the three US sector ETFs with the best trailing return, a third of the account
each. It is a well-known, heavily researched rule, here to show the shape, not as an edge.
"""
import numpy as np
import pandas as pd

IDEA = {
    "title": "My first idea: monthly rotation into the three strongest US sectors",
    "reason": "Sector momentum: industries that did best over the past months tend to keep outperforming for a while, because "
              "news about an industry is absorbed slowly. Once a month hold the three sector ETFs with the best trailing return. "
              "It would be falsified by no excess return over holding all nine sectors equally after costs.",
    "universe": "yahoo/us_sector_etfs",
    "instruments": "all",
}

PARAM_GRID = {"lookback": [126, 252]}       # about six and twelve months of daily bars: two trials


def signal(prices, volumes, funding, params, features):
    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)   # NaN everywhere = hold
    past = prices / prices.shift(params["lookback"]) - 1.0                        # uses bars up to t only
    months = prices.index.month.to_numpy()
    first_of_month = np.r_[False, months[1:] != months[:-1]]                      # known on the bar itself
    for t in np.flatnonzero(first_of_month):
        row = past.iloc[t]
        ranked = row.dropna().sort_values(ascending=False)
        if len(ranked) < 3:
            continue                                                              # not enough history yet: keep holding
        weights.iloc[t] = 0.0                                                     # a new target on this bar only
        weights.loc[weights.index[t], ranked.index[:3]] = 1.0 / 3.0
    return weights
