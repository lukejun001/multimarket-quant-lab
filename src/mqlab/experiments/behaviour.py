"""What a signal actually does, measured from its weights alone and before any backtest: how often it trades, how long
it holds, what that trading costs a year at the venue's fees and spreads, and (on session markets) at what time of day
its trades are executed and whether it carries positions overnight.

Why this exists. Of the first 19 ideas whose code was written by a model, 6 never traded and 6 turned their book over
so often that costs alone lost everything, so 12 of 19 said nothing about the idea they were meant to test. Neither
failure needs a backtest to see. Both are caught here and sent back to the author, and the author is then shown the
description and asked whether it is what the hypothesis says (`proposers.review_prompt`), which is how a rule that
trades at the wrong time of day gets noticed.

Nothing in the description is a result: no return, no Sharpe, no win rate. Costs are arithmetic on turnover and the
venue's published fees, known before a single trade. So a revision made after reading it cannot be steered by
performance. An attempt stopped here is never backtested; like any rejected attempt it still counts as one trial in the
luck adjustment (one, where backtesting it would have added one per parameter set).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mqlab import settings

NEW_YORK = "America/New_York"
#: A change of target smaller than this is not a trade: the backtester's own tolerance for rebalancing.
MIN_CHANGE = 1e-4


def _dated_half_spreads(data, target: pd.DataFrame) -> pd.DataFrame | None:
    """The half-spread (bps) the engine would charge for a change of target set on each bar, or None when the data
    carries no dated spreads (`BacktestInputs.spreads`). A target set on bar t is traded at the close of bar t+1, so the
    figure is that of bar t+1, matched on the exact bar as the engine matches it; NaN (the cost model's static figure
    applies) where there is none, and for a target set on the last bar."""
    spreads = getattr(data, "spreads", None)
    if spreads is None:
        return None
    frame = spreads.reindex(index=target.index, columns=target.columns).astype(float).shift(-1)
    return frame if np.isfinite(frame.to_numpy()).any() else None


def describe(weights: pd.DataFrame, data, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The behaviour of one parameter set. `weights` are target fractions of equity per bar (NaN = hold), already capped;
    `data` is the BacktestInputs they were computed on. Where `data.spreads` gives a bar's own half-spread (CRSP, whose
    spreads in the 1990s were many times today's), the yearly cost charges it for a trade on that bar, as the engine
    does, instead of the cost model's static, recent figure."""
    target = weights.ffill().fillna(0.0)                           # NaN holds the last explicit target; before the first, cash
    change = target.diff()
    change.iloc[0] = target.iloc[0]
    moved = change.abs().where(change.abs() > MIN_CHANGE, 0.0)
    bars, years = len(target), max(len(target) / float(data.periods_per_year), 1e-9)
    gross = target.abs().sum(axis=1)
    held_bars = gross > 1e-9
    turnover = float(moved.sum().sum())
    account = float(settings.get("costs", "account_size"))
    dated = _dated_half_spreads(data, target)
    cost = 0.0
    for column in target.columns:                                   # fees, spread and slippage on this instrument's own turnover
        traded = moved[column][moved[column] > 1e-9]
        if traded.empty:
            continue
        model = data.models.get(column)
        prices = data.prices[column].dropna()
        if model is not None and len(prices):                       # a column with no price at all is never traded by the engine
            price = float(prices.iloc[-1])
            cost += float(traded.sum()) * model.trade_cost_frac(price, account * float(traded.mean()))
            if dated is not None and column in dated:
                # Where the data carries that bar's own half-spread, the engine charges it in place of the model's static one.
                own = dated[column].reindex(traded.index).to_numpy(dtype=float)
                finite = np.isfinite(own)
                if finite.any():
                    cost += float((traded.to_numpy(dtype=float)[finite] * (own[finite] - model.half_spread_bps)).sum()) / 1e4
    names = (target.abs() > 1e-9).sum(axis=1)
    out: dict[str, Any] = {
        "params": params or {}, "bars": bars, "years": round(years, 2),
        "trades": int((moved > 1e-9).sum().sum()),
        "bars_with_a_trade_per_year": round(float((moved.sum(axis=1) > 1e-9).sum()) / years, 1),
        "share_of_bars_in_a_position": round(float(held_bars.mean()), 4),
        "average_holding_bars": round(float(gross.sum()) / (turnover / 2.0), 2) if turnover > 1e-9 else None,
        "turnover_per_year": round(turnover / years, 2),            # in units of equity: buying and later selling a full book is 2
        "cost_per_year": round(cost / years, 5),                    # share of equity; market impact and borrowing come on top
        "average_gross_when_invested": round(float(gross[held_bars].mean()), 3) if held_bars.any() else 0.0,
        "average_net_when_invested": round(float(target.sum(axis=1)[held_bars].mean()), 3) if held_bars.any() else 0.0,
        "instruments_held_at_once": int(names[held_bars].median()) if held_bars.any() else 0,
        "instruments_ever_held": int((target.abs() > 1e-9).any().sum()),
        "share_of_bars_with_a_short": round(float((target < -1e-9).any(axis=1).mean()), 4),
        "bars_per_day": float(data.bars_per_day),
    }
    # The latest trades, spelled out: when the target was set and when that trade is executed (one bar later).
    stamp = (lambda ts: ts.tz_convert(NEW_YORK).strftime("%a %Y-%m-%d %H:%M New York")) if data.bars_per_day > 1 else (lambda ts: ts.strftime("%a %Y-%m-%d"))
    recent = []
    for t in np.flatnonzero((moved.sum(axis=1) > 1e-9).to_numpy())[-3:]:
        row = change.iloc[t]
        biggest = row.abs().sort_values(ascending=False).index[:3]
        recent.append({"target_set_on_bar": stamp(target.index[t]),
                       "traded_at_the_close_of_bar": stamp(target.index[t + 1]) if t + 1 < bars else "the bar after the data ends",
                       "targets": {str(c): [round(float(target[c].iloc[t] - row[c]), 3), round(float(target[c].iloc[t]), 3)] for c in biggest if abs(row[c]) > 1e-9}})
    out["latest_trades"] = recent
    calendar = (data.features or {}).get("calendar")
    if data.bars_per_day > 1 and calendar is not None and "session_last_bar" in calendar and float(calendar["us_session"].mean()) > 0.99:
        # A target set on bar t is traded at the close of bar t+1, so the position carried out of a bar is the target one bar back.
        carried = target.shift(1).fillna(0.0).abs().sum(axis=1)
        last = calendar["session_last_bar"].reindex(target.index).fillna(0.0) > 0
        out["share_of_nights_holding_a_position"] = round(float((carried[last] > 1e-9).mean()), 4) if last.any() else 0.0
        seconds = settings.BAR_SECONDS.get(data.interval, 0)
        acted = np.flatnonzero((moved.sum(axis=1) > 1e-9).to_numpy())
        acted = acted[acted + 1 < bars]
        if seconds and len(acted):
            closes = (target.index[acted + 1] + pd.Timedelta(seconds=seconds)).tz_convert(NEW_YORK).strftime("%H:%M")
            counts = pd.Series(closes).value_counts(normalize=True).head(4)
            out["trades_executed_at_new_york_time"] = {k: round(float(v), 3) for k, v in counts.items()}
    return out


def problem(reports: list[dict[str, Any]], min_trades: int, max_cost_per_year: float) -> str:
    """"" when the code can be judged as it is; otherwise what to tell its author. Two things are checked, neither a
    result: that the busiest parameter set trades enough to be judged, and that even the calmest one does not spend more
    on trading than `max_cost_per_year` of equity (0 switches that check off)."""
    if not reports:
        return ""
    busiest = max(reports, key=lambda r: r["trades"])
    if busiest["trades"] < min_trades:
        return (f"the signal ran, but its busiest parameter set changes position only {busiest['trades']} times in {busiest['bars']} bars and the lab "
                f"cannot judge fewer than {min_trades} trades. It is in a position on {busiest['share_of_bars_in_a_position']:.1%} of bars. The entry "
                "condition is almost never true on this data. Check the logic and the units (returns are fractions, not percent or basis points; "
                "context values are levels), and do not look for gaps between sessions in the calendar's us_session column: a US stock or ETF panel "
                "has rows only inside the session, so use session_first_bar and session_last_bar. Make the rule act as often as the hypothesis "
                "intends, without changing the idea.")
    calmest = min(reports, key=lambda r: r["cost_per_year"])
    if max_cost_per_year > 0 and calmest["cost_per_year"] > max_cost_per_year:
        holding = calmest["average_holding_bars"]
        return (f"the signal ran, but it trades far too much to survive costs. Even its calmest parameter set turns over {calmest['turnover_per_year']:.0f} "
                f"times its equity a year (holding a position for about {holding:.1f} bars), which at this venue's fees and spreads costs "
                f"{calmest['cost_per_year']:.0%} of equity a year before it earns anything; the lab does not judge rules that spend more than "
                f"{max_cost_per_year:.0%} a year on trading. This is arithmetic on your turnover, not a result. Keep the idea and trade it less: "
                "act only when the signal is strong (a threshold), rebalance on a schedule (once a day, week or month) instead of every bar, output NaN "
                "to hold a position instead of re-targeting it, and do not flip between long and short on small changes.")
    return ""


def text(reports: list[dict[str, Any]], instruments: int, interval: str) -> str:
    """The description shown to the author: one block per parameter set (at most four: the calmest, the busiest and two
    between), in plain words."""
    if not reports:
        return ""
    ordered = sorted(reports, key=lambda r: r["turnover_per_year"])
    shown = ordered if len(ordered) <= 4 else [ordered[0], ordered[len(ordered) // 3], ordered[2 * len(ordered) // 3], ordered[-1]]
    first = reports[0]
    lines = [f"WHAT THE CODE DOES on {first['bars']} {interval} bars ({first['years']} years) of {instruments} instrument(s). Measured from its weights only: "
             "nothing here is a profit, a loss or any other result."]
    for r in shown:
        days = None if r["average_holding_bars"] is None else r["average_holding_bars"] / max(r["bars_per_day"], 1.0)
        held = "never holds a position" if r["average_holding_bars"] is None else (
            f"in a position on {r['share_of_bars_in_a_position']:.0%} of bars, each held about {r['average_holding_bars']:.1f} bars ({days:.1f} trading days)")
        lines.append(f"- params {r['params']}: {held}; {r['trades']} trades in all, on {r['bars_with_a_trade_per_year']:.0f} bars a year; turnover "
                     f"{r['turnover_per_year']:.1f}x equity a year, which costs {r['cost_per_year']:.1%} of equity a year in fees and spreads; "
                     f"holds {r['instruments_held_at_once']} instrument(s) at once ({r['instruments_ever_held']} ever), gross {r['average_gross_when_invested']:.2f} "
                     f"and net {r['average_net_when_invested']:+.2f} of equity when invested; short on {r['share_of_bars_with_a_short']:.0%} of bars."
                     + (f" A target set on one bar is traded at the close of the NEXT bar, so its trades are executed at these New York times: "
                        f"{', '.join(f'{k} ({v:.0%})' for k, v in r['trades_executed_at_new_york_time'].items())}; it carries a position overnight on "
                        f"{r['share_of_nights_holding_a_position']:.0%} of nights." if "trades_executed_at_new_york_time" in r else ""))
    if first.get("latest_trades"):
        lines.append(f"Its latest trades with params {first['params']} (bars are stamped at their start; a target is traded at the close of the bar AFTER "
                     "the one it was set on, and earns from then):")
        for trade in first["latest_trades"]:
            moves = "; ".join(f"{name} from {a:+.2f} to {b:+.2f}" for name, (a, b) in trade["targets"].items())
            lines.append(f"- target set on the bar of {trade['target_set_on_bar']}, traded at the close of the bar of {trade['traded_at_the_close_of_bar']}: {moves}")
    return "\n".join(lines)
