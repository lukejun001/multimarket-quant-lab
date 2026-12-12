"""The LLM-backed idea sources, and the words they are given. Model-agnostic: everything goes through `mqlab.llm`.

  * `propose_spec` — the model picks a vetted strategy, instruments and a small parameter grid (JSON only; it can
    never inject code). Cheap, safe, and limited to what the strategy registry can express.
  * `propose_code` — the model states a hypothesis and writes new signal code for it; the lab runs that code in the
    sandbox, judges it, hands errors back for up to two revisions, and gives the verdict to the next proposal.

RD-Agent (`integrations/rdagent`) is a third driver for the second kind: it builds its prompts and validates its
proposals with the functions in this module, so every code-writing source is told the same thing and held to the
same contract.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from mqlab import llm, settings, strategies
from mqlab.experiments import literature, novelty, workflow
from mqlab.metrics import to_py

#: A complete, correct file in the shape the contract asks for. It is shown to every code-writing model and is itself
#: run by the tests, so what the models are shown is known to work.
EXAMPLE_SIGNAL = '''    import numpy as np
    import pandas as pd

    PARAM_GRID = {"lookback": [60, 120]}

    def signal(prices, volumes, funding, params, features):
        out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)   # NaN everywhere = hold
        past = prices.pct_change(params["lookback"])                              # uses bars up to t only
        months = prices.index.month.to_numpy()
        new_month = np.r_[False, months[1:] != months[:-1]]                       # known on the bar itself
        for t in np.flatnonzero(new_month):                                       # twelve decisions a year
            row = past.iloc[t].to_numpy(dtype=float)
            if np.isfinite(row).all():
                out.iloc[t] = 0.0                                                 # an explicit target on this bar only
                out.iloc[t, int(row.argmax())] = 1.0
        return out
'''

CONTRACT = """SIGNAL CONTRACT. One Python file that defines:
  PARAM_GRID: a dict of parameter names to nonempty lists of JSON-compatible values, at most 8 combinations in total
              ({} runs once). Keep it small: every combination is a trial that raises the bar the idea must clear.
  signal(prices, volumes, funding, params, features): returns a real numeric pandas DataFrame with exactly
              prices.index and prices.columns, in the same order.
The returned values are target fractions of equity: negative for shorts, zero for cash, NaN to hold the current
position. Explicit targets are capped at 1x gross per row.
Inputs (all indexed by UTC bar time; missing values stay NaN; use only data observed by the current bar):
  prices    completed-bar closes, one column per instrument. A column can stop part-way through the history (the
            company was bought or delisted): it is NaN from then on, and a position still held is paid out in cash
            at its last price. Rank, count and size only among instruments that have a price on the current bar.
  volumes   units traded per bar, same columns, or None.
  funding   realized perpetual funding rate over the bar just closed (positive = longs pay), same columns, or None.
  params    one combination from PARAM_GRID.
  features  a dict, or None: "open", "high", "low" (same columns as prices), "context" and "calendar", and in some
            universes the per-instrument inputs below.
            "context" is a DataFrame of market-wide daily series, already lagged to when each was published. Columns
            that may be present: vix, vix3m (their ratio is the equity volatility term structure), vix9d (9-day VIX),
            vvix (volatility of VIX), skew (Cboe SKEW, the price of tail protection), us10y_yield,
            us2y_yield, yield_curve_10y_2y, real_yield_10y, breakeven_inflation_10y, fed_funds_rate,
            high_yield_spread, credit_hyg, bond_vol_move, dollar_index, btc_implied_vol, eth_implied_vol,
            bid_to_cover_10y and bid_to_cover_30y (demand at the latest 10- and 30-year Treasury auction, carried 45
            days). Each value dated day D is usable from 00:00 UTC of D+1.
            "calendar" is a DataFrame of schedules known in advance, one row per bar: us_session (1 inside the
            regular US stock session), minutes_since_open and minutes_to_close (measured at the bar's close; 0 to
            close = the session's last bar; NaN outside the session), session_first_bar and session_last_bar (1 on
            the bar holding the open and on the bar holding the close: use these to find where a day starts and
            ends, because US stock and ETF panels contain ONLY regular-session bars, so us_session is 1 on every row
            there and never switches off between days), day_of_week (0 = Monday),
            trading_day_of_month, trading_days_to_month_end (0 = last trading day), quarter_end, opex_day (monthly
            option expiry), opex_week, triple_witching, half_day (13:00 close), fomc_day (a scheduled Federal Reserve
            decision day; NaN before 2016), fomc_statement_out (1 once the 14:00 New York statement is out),
            trading_days_to_fomc,
            jobs_report_day, cpi_day, pce_day, retail_sales_day, gdp_advance_day (1 on the New York date of that
            report, released 08:30 New York, before the open), trading_days_to_jobs_report, trading_days_to_cpi
            (0 on the release session; NaN before 2002 and after the published list ends), auction_2y_day,
            auction_3y_day, auction_5y_day, auction_7y_day, auction_10y_day, auction_20y_day, auction_30y_day
            (Treasury note and bond auction days). Use it instead of working the session out from timestamps.
            Check that a column exists before using it.
  PER-INSTRUMENT INPUTS, only in a universe whose "inputs" names the group. Each is a DataFrame like prices (same
  index and columns, NaN for an instrument the source does not cover). Write each key out in full in the code: only
  the inputs whose key appears in the file are sent to it.
    group earnings_day (daily bars of the 2015 S&P 500 stocks):
      "earnings_day"  1 on the first bar whose close can react to an earnings release (8-K item 2.02 accepted
                      before 09:30 New York: that day; later: the next trading day), else 0. It is known on that bar
                      and not before: to act ahead of a release, predict it from earlier ones (about every 63
                      trading days).
    group sec_fundamentals (the same stocks), from SEC filings as first reported, never a later restatement:
      "sec_revenue", "sec_net_income", "sec_gross_profit", "sec_operating_cash_flow" (flows, in dollars),
      "sec_total_assets", "sec_total_liabilities", "sec_equity" (dollars), "sec_shares_outstanding" (as filed, NOT
                      adjusted for splits). Each value is usable from the trading day after its filing date and kept
                      until a newer period is filed; NaN before the first filing or where a company never reports the
                      item (sec_gross_profit is missing for over half the companies, banks among them).
      "sec_revenue_period_days", "sec_net_income_period_days", "sec_gross_profit_period_days",
      "sec_operating_cash_flow_period_days"  days covered by the flow value: about 90 a quarter, 180 or 270 year to
                      date (a 10-Q cash flow is year to date), 365 a fiscal year. Compare like with like.
      "sec_days_since_filing"  calendar days since the newest filing behind these values.
    group cot_positioning (the futures and currency pairs with a CFTC contract), Commitments of Traders, weekly as
      of Tuesday, usable from the Monday after the Friday release:
      "cot_open_interest", "cot_noncomm_net_share" and "cot_comm_net_share" (speculators' and hedgers' net long as a
      share of open interest), "cot_noncomm_pct_52w" and "cot_noncomm_pct_156w" (percentile of the speculators'
      share among the last 52 or 156 reports), "cot_lev_money_net_share" and "cot_asset_mgr_net_share" (financial
      futures and currencies), "cot_managed_money_net_share" (commodities). Signs follow the instrument as quoted:
      JPY=X, CAD=X and CHF=X are foreign currency per dollar, so a net long in that currency's future is a
      negative share there.
    group insider_transactions (the same stocks as sec_fundamentals; daily bars), open-market purchases (code P) and
      sales (code S) by officers and directors, SEC Form 4, from the trading day after the filing date (never the
      transaction date). Trailing windows of filings, in calendar days: "insider_buy_value_90d" and
      "insider_sell_value_90d" (dollars), "insider_buyers_90d" and "insider_sellers_90d" (number of distinct
      insiders), "insider_net_buy_ratio_90d" ((buy - sell) / (buy + sell); NaN when both are zero),
      "insider_buy_value_30d", "insider_buyers_30d". A company with no trades has 0 (not NaN) where the data
      exist; NaN before 2016-01 and after the newest published quarter. Awards, option exercises and gifts are
      not counted, and the inputs do not separate routine from opportunistic traders.
    group short_activity (the same stocks with a FINRA ticker history; daily bars), FINRA short-sale data:
      "short_volume_ratio" (short-sale volume / total volume of the day, usable from the next trading day) and
      "short_volume_ratio_20d" (mean of the last 20 daily ratios); "short_interest" (shares short),
      "short_days_to_cover" (FINRA's figure) and "short_interest_change" (shares minus the previous report's),
      twice a month, usable from the trading day after FINRA publishes the report (about 8 trading days after its
      settlement date) and kept 40 days. NaN where absent. THE SHORT-SALE INPUTS START IN AUGUST 2018 (daily
      volume 2018-08, short interest 2017-12): a rule built on them is flat before that, so its measured Sharpe is
      diluted by the flat years. Short-sale volume covers only trades reported to FINRA facilities, not all
      trading, and is not a short position.
The signal must work on short histories and give identical weights when history is cut off at any bar (it is
re-run on prefixes and rejected if an earlier weight changes): no future shifts, backfills, centered windows,
full-sample statistics or fitting on later data. Use pandas and NumPy only. There is no network and no file
access where it runs.
TIMING. A weight returned on bar t is traded at the close of bar t+1 and earns from that close on, so the position
is held during bar t+2. Think one bar ahead. On daily bars a weight set on Monday is bought at Tuesday's close and
first earns Wednesday's move. On session bars, to be flat overnight the weight must already be 0 on the bar BEFORE
the session's last bar (the sale then executes at the session's close); a weight still set on that bar is carried
through the night and sold at the close of the next day's first bar.
TURNOVER. Every change of weight is a trade that pays fees and spread. Return NaN on bars where nothing should
change: NaN holds the position, while re-stating a target every bar also rebalances every bar. Act on a schedule
(once a day, week or month) or when a threshold is crossed, never on every bar by default. Before any backtest the
lab measures what the code does (number of trades, holding period, yearly cost of its turnover, time of day) and
sends back code that trades fewer than 10 times or would spend more than about a quarter of its equity a year on
trading costs.
EXAMPLE of the shape, not an idea to copy (once a month, hold the instrument with the best past return):
""" + EXAMPLE_SIGNAL

JUDGING = """HOW AN IDEA IS JUDGED. Weights from bar t trade at the close of bar t+1 and pay the venue's fees, spread,
slippage and market impact, with a cap on the share of each bar's volume; shorts pay borrow, perpetuals pay funding.
The last 15% of history is locked away. On the rest, parameters are re-chosen walk-forward at four points using
only earlier data, and the verdict is read off the stitched out-of-sample blocks. "promising" needs ALL of:
positive out-of-sample Sharpe after costs; at least 10 trades; a deflated Sharpe ratio of 0.95 or more, counting
every trial ever run on any of the same assets, from any data source; a positive Sharpe after removing exposure to buy-and-hold of
the same instruments; and at least half of the parameter sets profitable out-of-sample."""

RESEARCH_PRIORS = """WHERE TO LOOK. Plain price momentum, moving-average and mean-reversion rules on liquid majors are the
most heavily mined ideas in finance and the ledger shows them failing here; do not propose another variant unless
you name a mechanism that is new. The least explored ground here is information that is not in the prices:
  - company events and accounts on the 2015 S&P 500 (inputs earnings_day and sec_fundamentals): drift after an
    earnings release, the premium before an expected one, accruals, profitability, asset growth, share issuance;
  - who trades and who is short in those stocks (inputs insider_transactions and short_activity): officers' and
    directors' open-market buying, short-sale volume, short interest and days to cover (short data from 2018);
  - who holds futures and currencies (input cot_positioning): hedgers paying speculators to take the other side,
    crowded speculative positions;
  - scheduled releases (employment report, CPI, PCE, retail sales, GDP, FOMC, Treasury auctions) and the option
    gauges vvix, skew and vix9d against vix, used as the condition under which a known premium is earned rather
    than as a forecast of their own;
  - the universes with long histories (decades of daily futures, currencies, sector ETFs, large stocks): the
    longest out-of-sample regions set the lowest bar (each universe's "bar", where shown);
  - relative value between related instruments (pairs, sector versus market), which is market-neutral by
    construction and so survives the exposure check.
Prefer a structural reason for the effect to persist, and name who is on the other side and why they keep paying:
a risk someone is paid to bear, a constraint (hedging, index or reporting calendars, leverage limits), or slow
attention to public information. Carry on funding or basis only where a universe offered has funding history.
Say what would falsify the idea. Favour rules that trade often enough to be judged (many independent bets give
evidence faster than a few long holds) but not so often that costs consume them.
The best shape is ONE selective rule with many independent chances to fire: a condition that is rare and strong for
any single instrument (an extreme move, a stretched spread, a scheduled event) but is checked on every instrument of
a wide universe every day, so the one rule still makes dozens of separate bets a year. That gives evidence that a
rule firing a few times a year on one instrument never can. Many different rules that each fired a handful of times
are the opposite and cannot be told from luck."""


DAY_TRADING = """HORIZON: DAY TRADING. Every universe offered has intraday bars. Hold positions for minutes to hours: an idea
whose positions last longer than one day on average is not accepted, whatever it earns. On US-equity session bars
there is a gap overnight and at weekends: be flat by the last bar of each session unless holding the gap IS the idea.
At this horizon costs decide everything. Each round trip pays spread, slippage and fees of a few basis points, against
bar-to-bar moves of similar size, so a rule that trades every bar loses (the ledger shows hourly momentum, hourly
moving-average crossover and an hourly lead-lag rule all destroyed by costs). Trade only when the expected move is
several times the cost: few, selective entries, with an explicit exit."""


#: A universe with more instruments than this is shown to a model as a count and a few examples, not as a list.
LISTED_IN_FULL = 40


def _licensed(instruments: Any) -> bool:
    return isinstance(instruments, (list, tuple)) and any(workflow.licensed(i) for i in instruments)


def shown_instruments(instruments: list[str]) -> Any:
    """The instrument list as a model should see it: the list itself, or for a large universe its size and a few examples.
    Licensed identifiers (CRSP permnos) are never shown, whatever the size: only their number."""
    if _licensed(instruments):
        return f'{len(instruments)} instruments (their ids are licensed data and are not shown): write "instruments": "all" to use every one'
    if len(instruments) <= LISTED_IN_FULL:
        return instruments
    return f'{len(instruments)} instruments, for example {", ".join(instruments[:6])}: write "instruments": "all" to use every one'


def scrub(text: str) -> str:
    """`text` as it may be sent to a hosted model: any licensed identifier left in it (an earlier verdict's reason, an
    error message, the model's own previous file) becomes "crsp:(licensed)"."""
    from mqlab.experiments.db import redact_licensed
    return redact_licensed(text)


#: A decimal number in an error message: on licensed data it can be a price (a pandas error that prints part of a frame).
_DECIMAL = re.compile(r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?")


def universe_notes(universe: dict[str, Any]) -> str:
    """How a universe's columns and costs behave, in plain words, from its own metadata (`workflow.available_universes`):
    a point-in-time membership, the number of columns alive on a day, the inputs it lacks, costs charged at each day's
    own spread, ids that are not shown. Empty for a universe that carries none of that metadata."""
    n = len(universe.get("instruments") or [])
    notes = []
    if universe.get("membership") == "point_in_time":
        notes.append("Its columns are the members of the index on each date: a column has prices only while that company was a member (NaN before "
                     "it joined and after it left; a company that left and came back is NaN in between). Take every cross-sectional rank, count, "
                     "average and weight over the columns that have a price on the current bar, never over all columns, and treat a column that is "
                     "NaN today as not a member today.")
        alive = universe.get("quotable_members")
        if alive:
            notes.append(f"About {alive} columns have a price on any one day, out of the {n} that were members at some time.")
    if universe.get("membership") or universe.get("dated_spreads") or universe.get("licensed"):
        if not universe.get("inputs"):
            notes.append("It has none of the per-instrument inputs (no earnings days, SEC fundamentals, insider trades or short-sale data): only "
                         "prices, volumes, open, high and low, and the market-wide context and calendar.")
    if universe.get("dated_spreads"):
        early = str(universe.get("start") or "") < "2001-04-09"
        notes.append("Each trade pays that day's own quoted spread, not today's" + (
            ": before US stock prices went from fractions of a dollar to cents (2001) spreads were several times today's, so a rule that "
            "turns its book over often pays heavily in the early years" if early else "")
            + (". cost_to_move is today's figure." if universe.get("cost_to_move") is not None else "."))
    if universe.get("licensed"):
        notes.append('Its instrument ids are licensed data and are not shown: use "instruments": "all".')
    return " ".join(notes)


BAR = """THE BAR. Each universe below shows "bar": the years of out-of-sample history a new idea there is judged on,
the earlier ideas already counted against its assets (ideas from any universe or data source that share an asset),
and the annual out-of-sample Sharpe after costs it needs to pass the luck test. The evidence is the number of
out-of-sample DAYS, not the number of instruments: 500 stocks over eight years are still eight years of one daily
return series, so breadth helps only by making that one series less noisy. A single pre-registered setting
(PARAM_GRID = {}) chooses nothing on the data, so its out-of-sample region starts after a one-year warm-up: it is
longer, and the Sharpe needed lower, than for a grid, which spends up to three years choosing ("..._with_grid")."""


def universe_bar(db, universe: dict[str, Any]) -> dict[str, Any] | None:
    """What `workflow.needed_sharpe` says a new idea on `universe` must show, for a single setting and for a grid;
    None when it cannot be worked out (no start date, an adapter that is not installed)."""
    try:
        one, grid = workflow.needed_sharpe(db, universe), workflow.needed_sharpe(db, universe, single_setting=False)
    except Exception:
        return None
    r = lambda v: None if v is None else round(float(v), 2)  # noqa: E731
    return {"out_of_sample_years": one["out_of_sample_years"], "out_of_sample_years_with_grid": grid["out_of_sample_years"],
            "ideas_counted": one["ideas_counted"], "sharpe_needed": r(one["sharpe_needed"]), "sharpe_needed_with_grid": r(grid["sharpe_needed"])}


def lab_brief(universes: dict[str, dict[str, Any]], db=None) -> str:
    """What every code-writing model is told about the lab before it proposes or codes anything. With `db` (the
    ledger), each universe also shows the bar a new idea there must clear (`universe_bar`)."""
    horizon = (DAY_TRADING + "\n\n") if settings.get("research", "horizon") == "intraday" else ""
    shown = {}
    for k, u in universes.items():
        shown[k] = {f: (shown_instruments(u[f]) if f == "instruments" else u[f])
                    for f in ("instruments", "interval", "start", "end", "market_type", "has_funding", "inputs", "cost_to_move", "note", "description")
                    if u.get(f) not in (None, "", []) and not (f == "description" and u.get(f) == u.get("note"))}
        about = universe_notes(u)
        if about:
            shown[k]["about"] = about
        bar = universe_bar(db, u) if db is not None else None
        if bar:
            shown[k]["bar"] = bar
    return scrub("You are a quantitative researcher in an automated lab that tests trading ideas on real market history. "
                 "Research, backtest and paper trading only.\n\n" + JUDGING + "\n\n" + horizon + RESEARCH_PRIORS + "\n\n" + CONTRACT
                 + "\n\n" + (BAR + "\n\n" if db is not None else "")
                 + "UNIVERSES (key -> instruments, bar interval, dates, whether funding history exists; inputs, where given, names the "
                   "per-instrument input groups of the contract that its instruments have; cost_to_move, where given, is "
                   "the measured cost of one round trip as a share of the typical move of ONE bar there, so a rule that turns its whole "
                   "book over every bar gives up that share of a typical move each time"
                 + ("; about, where given, says how that universe's columns and costs behave: read it before writing a rule for it"
                    if any("about" in s for s in shown.values()) else "") + "):\n"
                 + json.dumps(shown, separators=(",", ":")))


def used_titles(db) -> set[str]:
    """Every title already in the ledger, case-folded: a proposal may not reuse one."""
    return {str(h["title"]).strip().casefold() for h in db.hypotheses()}


def research_memory(db, recent: int = 12, closest: int = 6) -> dict[str, Any]:
    """What the lab has learned so far, in a form that stays small as the ledger grows: totals, verdicts by universe,
    every surviving idea with its forward test, the `closest` inconclusive ideas (positive out-of-sample, held back by
    the luck test or the exposure check) with their numbers, and the latest verdicts. Earlier titles are not listed:
    the novelty check compares every proposal with every earlier idea and rejects a repeat (`check_novelty`)."""
    results = db.prior_results(limit=None)
    try:                                         # older ideas carry only their instruments: name the universe that holds exactly those
        by_set = {frozenset(u["instruments"]): key for key, u in workflow.available_universes().items()}
    except Exception:
        by_set = {}

    def universe_of(spec: dict[str, Any], market_type: str) -> str:
        held = spec.get("instruments") if isinstance(spec.get("instruments"), list) else []
        return spec.get("universe") or by_set.get(frozenset(held)) or f"other {market_type}"
    totals: dict[str, int] = {}
    by_universe: dict[str, dict[str, int]] = {}
    for r in results:
        totals[r["verdict"]] = totals.get(r["verdict"], 0) + 1
        cell = by_universe.setdefault(universe_of(r["spec"] or {}, r["market_type"]), {})
        cell[r["verdict"]] = cell.get(r["verdict"], 0) + 1

    def short(r: dict[str, Any]) -> dict[str, Any]:
        instruments = r["spec"].get("instruments", [])
        return {"title": r["title"], "verdict": r["verdict"], "reason": scrub(r["reason"][:220]),
                "instruments": f"{len(instruments)} instruments" if len(instruments) > LISTED_IN_FULL or _licensed(instruments) else instruments[:6],
                **({"forward_test": r["forward_test"]} if "forward_test" in r else {})}
    r2 = lambda v: None if v is None else round(float(v), 2)  # noqa: E731
    near = []
    for v in db.verdicts("inconclusive"):
        d = v.get("details") or {}
        if (d.get("best_test_sharpe") or 0.0) > 0:
            item = {"title": v["title"], "universe": universe_of(v.get("spec") or {}, v["market_type"]), "out_of_sample_sharpe": r2(d.get("best_test_sharpe")),
                    "deflated_sharpe": r2(v.get("deflated_sharpe")), "luck_bar_sharpe": r2(d.get("luck_bar_sharpe")),
                    "sharpe_after_removing_market_exposure": r2(d.get("sharpe_after_removing_market_exposure")), "reason": scrub(v["reason"][:200])}
            near.append({k: x for k, x in item.items() if x is not None})
    near.sort(key=lambda x: -x.get("deflated_sharpe", -1.0))
    return {"verdict_totals": totals,
            "verdicts_by_universe": [{"universe": k, **cell} for k, cell in sorted(by_universe.items())],
            "promising_or_forward_tested": [short(r) for r in results if r["verdict"] == "promising" or "forward_test" in r],
            "closest_inconclusive": near[:closest],
            "latest_verdicts": [short(r) for r in results[-recent:]],
            "earlier_ideas": f"{len(db.hypotheses())} ideas are in the ledger. Their titles are not listed: every proposal is compared with all "
                             "of them, by wording and by mechanism, and a repeat is rejected with the idea it repeats."}


def proposal_prompt(memory: dict[str, Any], session: list[dict[str, Any]], effects: list[dict[str, Any]] | None = None) -> str:
    """`effects` are published effects no idea has covered yet (`literature.untested`): when there are any, the model is
    asked to test one of them before inventing something of its own."""
    seed = ""
    if effects:
        seed = ("PUBLISHED EFFECTS NOT YET TESTED HERE. Each was reported in the paper cited and can be built from the inputs you have. "
                "Choose ONE of them, implement what the paper describes (adapted to one of the universes listed for it, with an explicit exit "
                'and an eye on costs), and put its key in "published_effect". Only if none of them can be done properly on the offered '
                'universes, propose an idea of your own and set "published_effect" to null.\n'
                + json.dumps(effects, separators=(",", ":")) + "\n\n")
    return scrub("Propose ONE trading signal that the lab has NOT tried before. Use the lab's memory and this session's feedback below. "
                 "The proposal is checked against every earlier idea and rejected if it is the same mechanism on the same market, "
                 "however it is worded or parameterised; a failed idea with a tweak is still the same idea. "
                 'Reply with ONLY a JSON object: {"title": string, "reason": string (the mechanism, why it should persist, what '
                 'would falsify it, and enough detail to implement the signal), "universe": an exact universe key, '
                 '"instruments": a non-empty list of exact instrument ids from that universe, or the string "all" for every instrument in it, '
                 '"published_effect": a key from the list of '
                 'published effects below, or null}.\n\n' + seed
                 + json.dumps(to_py({"this_session": session, "lab_memory": memory}), separators=(",", ":")))


def check_proposal(candidate: Any, universes: dict[str, dict[str, Any]], used_titles: set[str],
                   effects: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A proposal that can be run, or ValueError saying exactly what is wrong with it (the text goes back to the model).
    With `effects` (the published effects still untested), a `published_effect` key must be one of those and the
    universe one that fits it."""
    if not isinstance(candidate, dict):
        raise ValueError("the reply must be one JSON object")
    title, reason, key, instruments = (candidate.get(k) for k in ("title", "reason", "universe", "instruments"))
    if not isinstance(title, str) or not title.strip() or not isinstance(reason, str) or not reason.strip():
        raise ValueError("title and reason must be non-empty strings")
    if title.strip().casefold() in used_titles:
        raise ValueError(f"the title {title.strip()!r} has already been used: propose a different idea")
    if not isinstance(key, str) or key not in universes:
        raise ValueError(f"universe must be one of {sorted(universes)}")
    members = universes[key]["instruments"]
    if isinstance(instruments, str) and instruments.strip().casefold() == "all":
        instruments = list(members)
    if not isinstance(instruments, list) or not instruments or len(set(map(str, instruments))) != len(instruments) or any(i not in members for i in instruments):
        raise ValueError(f'instruments must be "all" or a non-empty list of distinct ids from universe {key}: {shown_instruments(members)}')
    out = {"title": title.strip()[:200], "reason": reason.strip()[:3000], "universe": key, "instruments": list(instruments)}
    effect = candidate.get("published_effect")
    if effect not in (None, "", "null"):
        if effect not in literature.KEYS:
            raise ValueError(f"published_effect must be null or one of {sorted(literature.KEYS)}")
        if effects is not None:
            offered = {e["key"]: e for e in effects}
            if effect not in offered:
                raise ValueError(f"published_effect {effect!r} has already been tested here or fits no open universe; still untested: {sorted(offered)}")
            if key not in offered[effect]["universes"]:
                raise ValueError(f"published_effect {effect!r} needs one of these universes: {offered[effect]['universes']}")
        out["published_effect"] = effect
    return out


def check_novelty(db, proposal: dict[str, Any], universes: dict[str, dict[str, Any]], ask_json) -> dict[str, Any]:
    """The proposal with what it was compared against attached, or ValueError naming the earlier idea it repeats."""
    report = novelty.check(db, proposal["title"], proposal["reason"], proposal["instruments"], universes[proposal["universe"]]["interval"], ask_json)
    return {**proposal, "novelty": report}


def to_hypothesis(proposal: dict[str, Any], universes: dict[str, dict[str, Any]], source: str) -> dict[str, Any]:
    """The lab's hypothesis record for a code-writing proposal."""
    universe = universes[proposal["universe"]]
    return {"title": proposal["title"], "rationale": proposal["reason"], "source": source, "family": "generated", "market_type": universe["market_type"],
            "spec": {**{k: universe[k] for k in ("interval", "start", "end", "has_funding")}, "strategy": "generated",
                     "universe": proposal["universe"], "instruments": proposal["instruments"], "proposal": proposal["title"], "rationale": proposal["reason"],
                     **({"inputs": list(universe["inputs"])} if universe.get("inputs") else {}),     # so the coder knows which keys exist
                     **({"universe_notes": universe_notes(universe)} if universe_notes(universe) else {}),     # and how its columns behave
                     **({"published_effect": proposal["published_effect"],
                         "published_effect_source": next(e["citation"] + ": " + e["claim"] for e in literature.EFFECTS if e["key"] == proposal["published_effect"])}
                        if proposal.get("published_effect") else {}),
                     **({"closest_earlier_ideas": proposal["novelty"].get("closest", [])[:3]} if "novelty" in proposal else {})}}


#: Code is written at a low temperature: the idea was chosen in the proposal, and the file only has to be right.
CODE_TEMPERATURE = 0.2
_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def coding_prompt(hypothesis: dict[str, Any], error: str = "", previous: str = "", reply: str = "json") -> str:
    """`reply="block"` asks for the file in one fenced code block, which models get right far more often than Python
    escaped inside a JSON string (two of the first twelve model-written ideas lost attempts to broken JSON)."""
    how = ('Reply with ONLY a JSON object: {"code": "<the complete file as a string>"}.' if reply == "json" else
           "Reply with the complete file in ONE ```python code block and nothing else.")
    spec = hypothesis.get("spec") or {}
    private = _licensed(spec.get("instruments"))
    if private:                                                       # licensed ids are never sent; the code addresses columns generically
        hypothesis = {**hypothesis, "spec": {**spec, "instruments": f'{len(spec["instruments"])} instruments (the columns of prices; their ids are '
                                                                    'licensed data and are not shown)'}}
    elif len(spec.get("instruments") or []) > LISTED_IN_FULL:        # the columns arrive in `prices`; hundreds of ids in the prompt help nobody
        hypothesis = {**hypothesis, "spec": {**spec, "instruments": f'{len(spec["instruments"])} instruments (the columns of prices), for example '
                                                                    + ", ".join(spec["instruments"][:6])}}
    prompt = ("Implement this research hypothesis as one Python file that obeys the signal contract. " + how + "\n"
              + json.dumps(to_py(hypothesis), separators=(",", ":")))
    if error:
        if private:                                                   # a pandas error can print part of a frame: no licensed prices either
            error = _DECIMAL.sub("<number>", error)
        prompt += ("\nYour previous attempt was rejected by the evaluator. Fix exactly this and return the whole corrected file.\n"
                   + json.dumps({"evaluator_error": error, "previous_code": previous}))
    return scrub(prompt)


def review_prompt(hypothesis: dict[str, Any], code: str, description: str) -> str:
    """Shown to the author once its code runs: what the code does, with no results, to compare with the hypothesis."""
    return scrub("You wrote the signal below for this hypothesis. The lab ran it and measured what it actually does; that description follows the code. "
                 "Compare it with what the hypothesis says should happen: how often it should trade, how long it should hold, at what time of day, "
                 "long or short or both, how many instruments at once, flat overnight or not. Remember the one-bar delay between a weight and its trade.\n"
                 "If the code does what the hypothesis says, reply with the single word MATCHES.\n"
                 "If it does not, reply with one line starting DIFFERS: that names the mismatch, then the complete corrected file in ONE ```python code block. "
                 "Correct the implementation only. Do not change the idea, and do not change anything to improve results: you have been shown none.\n\n"
                 "HYPOTHESIS: " + json.dumps({"title": hypothesis.get("title"), "reason": hypothesis.get("rationale")}, separators=(",", ":"))
                 + "\n\nCODE:\n```python\n" + code.strip() + "\n```\n\n" + description)


def extract_code(result: Any) -> str:
    """The signal file from a model's answer: a {"code": ...} object, or text holding the file in a fenced code block."""
    code = None
    if isinstance(result, dict):
        code = result.get("code")
    elif isinstance(result, str):
        blocks = [b for b in _FENCE.findall(result) if "def signal" in b]
        if blocks:
            code = max(blocks, key=len)
        else:
            try:
                parsed = llm.extract_json(result)
                code = parsed.get("code") if isinstance(parsed, dict) else None
            except llm.LLMError:
                code = None
            if code is None and "def signal" in result and "```" not in result:
                code = result                                  # the bare file, with no fence at all
    if not isinstance(code, str) or not code.strip() or len(code) > 64_000:
        raise ValueError("the reply must hold the complete signal file (at most 64,000 characters) in one ```python code block that is closed with ```")
    return code


def feedback_line(result: dict[str, Any]) -> dict[str, Any]:
    """What a finished idea tells the next proposal: the verdict and why, never the locked holdout."""
    m = result.get("metrics", {})
    return {"title": result["title"], "verdict": result["verdict"], "reason": result["reason"],
            **{k: m.get(k) for k in ("best_test_sharpe", "sharpe_after_removing_market_exposure", "share_of_parameter_sets_profitable_oos",
                                     "benchmark_test_sharpe", "walk_forward_positive_blocks") if k in m}}


# ---- the two native proposers ---------------------------------------------------------------------------------------
_SPEC_SYSTEM = ("You are a quantitative researcher proposing testable trading hypotheses for an automated backtesting lab. "
                "Output ONLY a JSON array. No prose, no markdown, no code fences.")


def propose_spec(lab, universes: dict[str, dict[str, Any]], n: int = 8, llm_spec: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Ask the model for `n` hypotheses built from the vetted strategy registry. Returns (valid hypotheses, notes)."""
    catalog = {name: {"description": s.description, "family": s.family, "params": {k: list(v) for k, v in s.params.items()},
                      "instruments": f"{s.min_instruments}..{s.max_instruments or 'any'}", "needs": list(s.needs)}
               for name, s in strategies.STRATEGIES.items() if s.family != "benchmark"}
    listed = {k: ({**u, "instruments": shown_instruments(u["instruments"])} if _licensed(u.get("instruments")) else u) for k, u in universes.items()}
    prompt = scrub(
        f"Propose {n} NEW hypotheses to test. Each must be an object with keys: title (string), rationale (2-3 sentences: the economic or "
        "structural reason the edge might exist, and what would falsify it), market_type (string), instruments (array of instrument ids "
        "taken ONLY from the universes below; you may combine ids across universes that share the same interval), strategy (one of the "
        "strategies below), grid (object mapping parameter name to an array of values, each value taken from that parameter's allowed "
        "list; keep the grid small: fewer trials means less overfitting).\n\n" + JUDGING + "\n\n" + RESEARCH_PRIORS + "\n\n"
        f"UNIVERSES:\n{json.dumps(listed, indent=1)}\n\nSTRATEGIES:\n{json.dumps(catalog, indent=1)}\n\n"
        f"LAB MEMORY (verdicts include negative results):\n{json.dumps(to_py(research_memory(lab.db)), separators=(',', ':'))}\n")
    try:
        proposals = llm.complete_json(prompt, _SPEC_SYSTEM, llm_spec)
    except llm.LLMError as exc:
        return [], [f"LLM call failed: {exc}"[:400]]
    good, notes = [], []
    for item in proposals if isinstance(proposals, list) else []:
        try:
            spec = workflow.validate_spec(item, universes)
            repeat = novelty.same_strategy_tried(lab.db, spec["strategy"], spec["instruments"], spec["interval"])
            if repeat is not None:
                raise ValueError(f"not new: {spec['strategy']} has already been run on exactly these instruments (idea {repeat})")
        except Exception as exc:
            notes.append(f"rejected '{str(item.get('title'))[:60]}': {exc}" if isinstance(item, dict) else f"rejected non-object proposal: {exc}")
            continue
        good.append({"source": "llm", "family": strategies.STRATEGIES[spec["strategy"]].family, "market_type": str(item.get("market_type") or "mixed")[:40],
                     "title": str(item.get("title") or spec["strategy"])[:200], "rationale": str(item.get("rationale") or "")[:1500], "spec": spec})
    return good, notes


def make_coder(hypothesis: dict[str, Any], llm_spec: str | None) -> tuple[Callable[..., str], Callable[[str, str], str | None], dict[str, Any]]:
    """(write, review, state) for one hypothesis: `write(error="")` asks the model for the signal file (a revision when
    given the evaluator's error), `review(code, description)` shows it what its code does and returns a corrected file
    or None when it says the code matches. `state` holds the latest file and the number of model calls."""
    state: dict[str, Any] = {"code": "", "calls": 0}

    def write(err: str = "") -> str:
        state["calls"] += 1
        state["code"] = extract_code(llm.complete(coding_prompt(hypothesis, err, state["code"], reply="block"), CONTRACT, llm_spec,
                                                  temperature=CODE_TEMPERATURE))
        return state["code"]

    def review(code: str, description: str) -> str | None:
        state["calls"] += 1
        answer = llm.complete(review_prompt(hypothesis, code, description), CONTRACT, llm_spec, temperature=CODE_TEMPERATURE)
        if "```" not in answer:                            # MATCHES
            return None
        state["code"] = extract_code(answer)
        return state["code"]

    return write, review, state


def ideas_touching(db, universes: dict[str, dict[str, Any]]) -> dict[str, int]:
    """For each universe, the earlier ideas that named it or traded one of its assets (`workflow.asset_key`), whatever
    universe or data source they used: universes that share assets (SPY from Yahoo, Alpaca or Tiingo; the 2015 S&P 500
    and the large stocks) share their history."""
    mine = {key: {workflow.asset_key(i) for i in u.get("instruments", [])} for key, u in universes.items()}
    counts = dict.fromkeys(universes, 0)
    for h in db.hypotheses():
        spec = h.get("spec") or {}
        held = spec.get("instruments") if isinstance(spec.get("instruments"), list) else []
        assets = {workflow.asset_key(i) for i in held}
        for key in universes:
            if spec.get("universe") == key or assets & mine[key]:
                counts[key] += 1
    return counts


#: The Sharpe needed below which a universe gets no further lean (a very long history should not crowd out the rest).
LEAN_FLOOR = 0.5


def offered_universes(db, universes: dict[str, dict[str, Any]], k: int) -> dict[str, dict[str, Any]]:
    """At most `k` of the open universes for one proposal, drawn without replacement with weight
    1 / ((1 + ideas already touching its assets) x Sharpe needed squared): little-researched markets and those whose
    bar is low come up most (the evidence an edge of a given size needs grows with the square of the Sharpe asked for),
    and none is shut out. A universe whose bar cannot be worked out counts as needing a Sharpe of 1. `k` of 0, or at
    least as many as there are, offers them all. The draw is seeded by the size of the ledger: the same ledger gives
    the same offer."""
    if k <= 0 or k >= len(universes):
        return universes
    import random
    tried = ideas_touching(db, universes)
    weight = {}
    for key, u in universes.items():
        bar = universe_bar(db, u)
        needed = bar["sharpe_needed"] if bar and bar["sharpe_needed"] is not None else 1.0
        weight[key] = 1.0 / ((1.0 + tried[key]) * max(needed, LEAN_FLOOR) ** 2)
    rng, left, chosen = random.Random(len(db.hypotheses())), sorted(universes), []
    while left and len(chosen) < k:
        pick = rng.choices(left, weights=[weight[u] for u in left])[0]
        chosen.append(pick)
        left.remove(pick)
    return {key: universes[key] for key in sorted(chosen)}


def propose_code(lab, universes: dict[str, dict[str, Any]], n: int = 1, llm_spec: str | None = None,
                 on_result: Callable[[dict[str, Any]], None] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """`n` rounds of: propose a hypothesis, write its signal, let the lab check what the code does and judge it (errors
    and mismatches go back to the model for up to two revisions), and feed the verdict to the next round. Returns
    (judged results, notes)."""
    from mqlab.experiments.generated import run_generated
    every, results, notes, session = universes, [], [], []
    for round_no in range(1, n + 1):
        universes = offered_universes(lab.db, every, int(settings.get("research", "universes_per_round")))
        brief = lab_brief(universes, lab.db)
        memory = research_memory(lab.db)
        used = used_titles(lab.db)
        effects = literature.untested(lab.db, universes)          # shrinks as the rounds cover them
        proposal, error = None, ""
        ask_json = lambda system, prompt: llm.complete_json(prompt, system, llm_spec)  # noqa: E731
        for _ in range(4):
            try:
                proposal = check_novelty(lab.db, check_proposal(llm.complete_json(scrub(proposal_prompt(memory, session, effects) + error), brief, llm_spec),
                                                                universes, used, effects), universes, ask_json)
                break
            except (ValueError, llm.LLMError) as exc:
                error = f"\nYour last reply was not usable: {exc}"
                notes.append(f"round {round_no}: rejected a proposal: {exc}"[:400])
        if proposal is None:
            notes.append(f"round {round_no}: no usable proposal after four tries")
            if "LLM" in error or "answer" in error:      # the source itself is failing: stop rather than burn the remaining rounds
                break
            continue
        hypothesis = to_hypothesis(proposal, universes, "llm-code")
        hypothesis["spec"]["proposed_by"] = llm_spec or llm.default_spec()
        write, review, _ = make_coder(hypothesis, llm_spec)
        try:
            code, coding_error = write(), ""
        except ValueError as exc:
            code, coding_error = None, f"{type(exc).__name__}: {exc}"
        except llm.LLMError as exc:                   # the source went away between the proposal and the code: nothing was tested,
            notes.append(f"round {round_no}: the model stopped answering before it wrote any code, so '{proposal['title'][:80]}' was not recorded "
                         f"and the session ended: {exc}"[:500])   # so nothing is recorded and no further rounds are spent on a dead source
            break
        result = run_generated(lab, hypothesis, code, write, coding_error=coding_error, review=review)
        results.append(result)
        session.append(feedback_line(result))
        if on_result:
            on_result(result)
    return results, notes
