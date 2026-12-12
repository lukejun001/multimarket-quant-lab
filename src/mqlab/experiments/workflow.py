"""Proposers and the judge behind the pipeline (`mqlab.pipeline`): propose hypotheses -> real data -> experiments -> verdict -> record.

This module holds what every idea source shares: the research universes, the deterministic `template` proposer
(every compatible universe-strategy pair with the strategy's full grid), the validation that keeps a proposed spec
inside the registries, and the judge. The LLM-backed proposers are in `proposers.py`.

Judging is built to resist data-mining (`judge_trials`, the one judge for built-in strategies and generated code):
  * locked holdout: the last 15 % of every sample is never used to choose parameters or to reach a verdict, and is
    never shown to a proposer. It is read once, when an idea is about to be promoted to a forward test;
  * walk-forward: on the other 85 %, parameters are re-chosen at four successive points using only the data before
    each point and applied to the block that follows; the verdict is read off those stitched out-of-sample blocks.
    The first point is at 40 % of the development sample or three years, whichever comes first; an idea with a single
    parameter set chooses nothing on data, so it needs only a year of warm-up before its out-of-sample region starts;
  * exposure: the out-of-sample return is regressed on buy-and-hold of the same instruments, and what is left after
    removing that exposure has to be positive: riding the market is not a finding. A book of up to ten instruments is
    regressed on each instrument's own return, so a fixed tilt inside a pair (long IWM against SPY) is exposure too;
    a wider book on its equal-weight basket (buy-and-hold, which in a universe whose members come and go re-spreads its
    money on each arrival over what still trades; a buy-and-hold book that is still materially in cash on such a bar is
    replaced by the equal-weight basket of what could be traded on each bar: `basket_diluted`);
  * stability: at least half of the parameter sets tried must make money out-of-sample, so that one lucky setting
    surrounded by losers is not called an edge;
  * horizon: while `lab.toml` says "intraday", an idea on intraday bars must hold its positions for less than a day
    on average (gross exposure over turnover), or it is not the day-trading idea it was asked to be;
  * the Deflated Sharpe Ratio discounts for every IDEA ever backtested that shares an asset with the hypothesis — not
    just the identical instrument set, and not just the same data source (`asset_key`: SPY is SPY whether Yahoo,
    Alpaca or Tiingo served it), so a proposer cannot dodge the penalty by varying the subset or the source. The unit
    is the idea, not the experiment row: the walk-forward already pays for choosing inside a grid, and an attempt
    rejected before any backtest showed nobody a result (`_prior_trials`). The bar is the best Sharpe that many rules
    with no skill would be expected to show over a sample as long as this idea's out-of-sample one (`luck_bar`): it
    depends on the number of ideas and the number of periods, nothing else;
  * every trial, failed runs included, and every verdict — negative ones too — is stored in the database.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from mqlab import adapters, settings, strategies
from mqlab.engines import BacktestResult
import pandas as pd

from mqlab.metrics import deflated_sharpe, expected_max_sharpe, sharpe, summarize, to_py

DEFAULT_THRESHOLDS = {"holdout": 0.15, "first_train": 0.4, "max_first_train_years": 3.0, "single_setting_warmup_years": 1.0,
                      "folds": 4, "min_trades": 10, "min_test_periods": 60, "promising_dsr": 0.95, "min_stability": 0.5, "max_grid": 64,
                      "max_instruments_for_per_leg_exposure": 10}


# ---- proposing ----------------------------------------------------------------------------------------------------
def licensed(instrument_id: str) -> bool:
    """An identifier of licensed data (a CRSP permno, `crsp:90101`): kept in the local database, never shown to a hosted
    model or published (the published ledger's rule, `db.redact_licensed`)."""
    from mqlab.experiments.db import redact_licensed
    return redact_licensed(str(instrument_id)) != str(instrument_id)


def available_universes(adapter_ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """{"<adapter>/<universe>": {instruments: [ids], interval, start, end, market_types, has_funding, inputs}} for adapters
    that can run here. `inputs` names the per-instrument input groups its instruments have (mqlab/instrument_inputs.py).

    An adapter that serves history only (`backtest_only = True`) is left out whole. Otherwise whether an idea can be
    forward-tested is decided per instrument (`pipeline.probe_universe`, and at promotion: at least one instrument must
    have a live quote), so a universe that keeps companies with no live quote any more (an index's past members) is
    listed like any other. A universe may list `symbols` or full `instruments`, and may carry a `description` and
    `membership: "point_in_time"` (its columns are the index's members on each date, NaN outside each one's window).
    Only when they apply are these added: `description`, `membership`, `quotable_members` (how many instruments can
    still be quoted, for a point-in-time universe), `licensed` (its ids are licensed data: never shown to a model) and
    `dated_spreads` (the adapter charges each bar's own half-spread)."""
    from mqlab.instrument_inputs import groups
    out = {}
    for adapter_id in adapter_ids or adapters.adapter_ids():
        a = adapters.get(adapter_id)
        if not a.available()[0] or not any(k.value == "bars" for k in a.kinds):
            continue                      # the generic loop runs bar strategies; event and curve markets have their own engines and examples
        if getattr(a, "backtest_only", False) is True:
            continue                      # history only, no live quotes at all: nothing found there could be forward-tested
        for name, u in a.research_universes.items():
            if u.get("interval", "1d") not in a.intervals:
                continue
            members = list(u["instruments"]) if u.get("instruments") else [f"{adapter_id}:{s}" for s in u["symbols"]]
            out[f"{adapter_id}/{name}"] = {
                "instruments": members, "interval": u.get("interval", "1d"), "start": u.get("start"),
                "end": u.get("end"), "market_types": [m.value for m in a.market_types], "market_type": u.get("market_type", a.market_types[0].value),
                "has_funding": u.get("has_funding", any(k.value == "funding" for k in a.kinds)), "note": u.get("note", "")}       # a venue with perpetuals can list a spot-only universe
            out[f"{adapter_id}/{name}"]["inputs"] = groups(out[f"{adapter_id}/{name}"]["instruments"], out[f"{adapter_id}/{name}"]["interval"])
            extra: dict[str, Any] = {"description": u.get("description"), "membership": u.get("membership")}
            if u.get("membership"):
                quotable = getattr(a, "quotable", lambda _symbol: True)
                extra["quotable_members"] = sum(1 for i in members if quotable(adapters.split_id(i)[1]))
            extra["licensed"] = bool(members) and licensed(members[0])
            extra["dated_spreads"] = callable(getattr(a, "half_spreads", None))
            out[f"{adapter_id}/{name}"].update({k: v for k, v in extra.items() if v})
    for name, u in CROSS_UNIVERSES.items():
        members = [adapters.split_id(i)[0] for i in u["instruments"]]
        if adapter_ids is not None and not set(members) <= set(adapter_ids):
            continue
        try:
            usable = all(adapters.get(m).available()[0] for m in members)
        except KeyError:
            usable = False
        if usable:
            out[f"cross/{name}"] = {**u, "market_types": [u["market_type"]], "has_funding": any(
                any(k.value == "funding" for k in adapters.get(m).kinds) for m in members), "inputs": groups(u["instruments"], u["interval"])}
    return out


#: Universes that span adapters (same bar interval). Each is used only if every instrument's adapter can run here.
CROSS_UNIVERSES: dict[str, dict[str, Any]] = {
    "cash_and_carry_btc": {"instruments": ["binance_spot:BTCUSDT", "hyperliquid:BTC"], "interval": "1d", "start": "2023-07-01", "end": "2026-11-01",
                           "market_type": "crypto_spot+crypto_perp", "pair": "spot_perp", "note": "spot on one venue hedged with a perpetual on another"},
    "cash_and_carry_eth": {"instruments": ["binance_spot:ETHUSDT", "hyperliquid:ETH"], "interval": "1d", "start": "2023-07-01", "end": "2026-11-01",
                           "market_type": "crypto_spot+crypto_perp", "pair": "spot_perp", "note": "spot on one venue hedged with a perpetual on another"},
    # The same trade on venues a US resident can use: spot on Binance.US prices and costs, hedged with Coinbase's regulated
    # perpetual. Coinbase publishes no funding history, so these open only once this lab has recorded enough of it.
    "us_cash_and_carry_btc": {"instruments": ["binance_spot:BTCUSDT", "coinbase_perp:BIP"], "interval": "1d", "start": "2026-12-04", "end": None,
                              "market_type": "crypto_spot+crypto_perp", "pair": "spot_perp", "min_recorded_days": 120,
                              "note": "spot hedged with the US-regulated perpetual; funding recorded by this lab from 2026-12-04"},
    "us_cash_and_carry_eth": {"instruments": ["binance_spot:ETHUSDT", "coinbase_perp:ETP"], "interval": "1d", "start": "2026-12-04", "end": None,
                              "market_type": "crypto_spot+crypto_perp", "pair": "spot_perp", "min_recorded_days": 120,
                              "note": "spot hedged with the US-regulated perpetual; funding recorded by this lab from 2026-12-04"},
    "cross_asset": {"instruments": ["yahoo:SPY", "yahoo:TLT", "yahoo:GLD", "binance_spot:BTCUSDT"], "interval": "1d", "start": "2018-01-01",
                    "end": "2026-11-01", "market_type": "multi_asset", "note": "stocks, bonds, gold and bitcoin on a joined calendar (crypto trades at weekends)"},
}


def _compatible(spec: strategies.StrategySpec, universe: dict[str, Any]) -> bool:
    n = len(universe["instruments"])
    if spec.family == "arbitrage":
        return universe.get("pair") == "spot_perp"          # an arbitrage pair is [spot, perpetual] by construction, never an arbitrary two
    return (n >= spec.min_instruments and (spec.max_instruments is None or n <= spec.max_instruments)
            and ("funding" not in spec.needs or (universe["has_funding"] and universe.get("pair") != "spot_perp")) and spec.family != "benchmark")


def template_hypotheses(adapter_ids: list[str] | None = None) -> list[dict[str, Any]]:
    out = []
    for key, universe in available_universes(adapter_ids).items():
        for spec in strategies.STRATEGIES.values():
            if not _compatible(spec, universe):
                continue
            out.append({
                "source": "template", "family": spec.family, "market_type": universe["market_type"],
                "title": f"{spec.name} on {key}",
                "rationale": f"Baseline sweep: does '{spec.description}' survive real costs on {key}?",
                "spec": {"instruments": universe["instruments"], "strategy": spec.name, "grid": {k: list(v) for k, v in spec.params.items()},
                         "interval": universe["interval"], "start": universe["start"], "end": universe["end"]}})
    return out


def validate_spec(spec: dict[str, Any], universes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Normalise and bound-check a proposed spec. Raises ValueError with the exact reason it is not runnable."""
    allowed: dict[str, dict[str, Any]] = {}
    for u in universes.values():
        for i in u["instruments"]:               # per instrument: does ITS adapter serve funding (cross universes mix both kinds)
            allowed.setdefault(i, {**u, "has_funding": any(k.value == "funding" for k in adapters.get(adapters.split_id(i)[0]).kinds)})
    instruments = list(spec.get("instruments") or [])
    if not instruments or any(i not in allowed for i in instruments):
        raise ValueError(f"instruments must come from the listed universes; rejected: {[i for i in instruments if i not in allowed][:5]}")
    if len(set(instruments)) != len(instruments):
        raise ValueError("duplicate instruments")
    name = spec.get("strategy")
    if name not in strategies.STRATEGIES or strategies.STRATEGIES[name].family == "benchmark":
        raise ValueError(f"unknown or non-testable strategy {name!r}")
    s = strategies.STRATEGIES[name]
    if len(instruments) < s.min_instruments or (s.max_instruments and len(instruments) > s.max_instruments):
        raise ValueError(f"{name} needs {s.min_instruments}..{s.max_instruments or 'any'} instruments, got {len(instruments)}")
    funded = [bool(allowed[i]["has_funding"]) for i in instruments]
    if "funding" in s.needs and not (funded[-1] if s.family == "arbitrage" else all(funded)):   # a carry leg needs funding; a spot hedge does not
        raise ValueError(f"{name} needs funding history, which the instruments lack (for arbitrage pairs the LAST instrument must be the perpetual)")
    grid = {}
    for key, values in (spec.get("grid") or {}).items():
        values = values if isinstance(values, list) else [values]
        for value in values:
            strategies.validate_params(name, {key: value})
        grid[key] = values
    for key, values in s.params.items():
        grid.setdefault(key, [values[0]])
    intervals = {allowed[i]["interval"] for i in instruments}
    interval = spec.get("interval") or sorted(intervals)[0]
    if interval not in intervals or len(intervals) != 1:
        raise ValueError(f"interval {interval!r} must match the universes' interval {sorted(intervals)}")
    starts = [allowed[i]["start"] for i in instruments if allowed[i]["start"]]
    return {"instruments": instruments, "strategy": name, "grid": {k: grid[k] for k in sorted(grid)}, "interval": interval,
            "start": spec.get("start") or (max(starts) if starts else None), "end": spec.get("end")}


# ---- running and judging ------------------------------------------------------------------------------------------
def _grid(grid: dict[str, list[Any]], limit: int) -> list[dict[str, Any]]:
    keys = sorted(grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    return combos[:limit]


#: Sources that serve the same listed security under the same ticker.
_SAME_TICKER = {"alpaca", "yahoo", "tiingo", "massive"}
_CRYPTO_VENUES = {"binance_spot", "binance_futures", "hyperliquid", "okx", "deribit", "coinbase_perp"}
_COINBASE_PERPS = {"BIP": "BTC", "ETP": "ETH"}
#: A coin's spot pair or perpetual on any venue: BTC, BTCUSDT, BTC-USDT, BTC-USDT-SWAP, BTC-PERPETUAL. Dated futures and options do not match.
_COIN = re.compile(r"^([A-Z0-9]+?)(?:[-_/]?(?:USDT|USDC|USD))?(?:-(?:SWAP|PERPETUAL|PERP))?$")
_YAHOO_FX = re.compile(r"^([A-Z]{3})([A-Z]{3})?=X$")
#: A front futures contract and the fund that holds the same thing: one return series under two tickers.
_SAME_UNDERLYING = {"ES=F": "SPY", "NQ=F": "QQQ", "GC=F": "GLD"}
#: CRSP permnos that are the same company as a ticker of the lab's 2015 stock universe, {"<permno>": "<TICKER>"}, from
#: data/crsp/aliases.json (written with the CRSP cache). Read when first needed, again when the file changes (its
#: modification time or size), looked at no more often than every _CRSP_RECHECK_S seconds; a missing or unreadable
#: file means no aliases.
_CRSP_ALIASES: dict[str, Any] = {"key": None, "aliases": {}, "path": None, "checked": 0.0}
_CRSP_RECHECK_S = 2.0


def _crsp_aliases() -> dict[str, str]:
    from mqlab.paths import REPO_ROOT
    path = os.path.join(os.environ.get("MQLAB_DATA_DIR") or str(REPO_ROOT / "data"), "crsp", "aliases.json")   # data_dir(), without creating it
    now = time.monotonic()
    if _CRSP_ALIASES["key"] is not None and _CRSP_ALIASES["path"] == path and now - _CRSP_ALIASES["checked"] < _CRSP_RECHECK_S:
        return _CRSP_ALIASES["aliases"]
    try:
        st = os.stat(path)
        key: tuple = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        key = (path, None)
    if key != _CRSP_ALIASES["key"]:
        aliases: dict[str, str] = {}
        if key[1] is not None:
            try:
                with open(path, encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, dict):
                    aliases = {str(k).strip(): v.strip().upper() for k, v in raw.items() if isinstance(v, str) and v.strip()}
            except Exception:
                aliases = {}
        _CRSP_ALIASES.update(key=key, aliases=aliases)
    _CRSP_ALIASES.update(path=path, checked=now)
    return _CRSP_ALIASES["aliases"]


def asset_key(instrument_id: str) -> str:
    """What is being traded, whichever source served its prices: `yahoo:SPY`, `alpaca:SPY` and `tiingo:SPY` are one
    asset, so are a coin's spot pair and its perpetual on any venue, and so are S&P 500 futures and SPY. The luck adjustment counts trials by this key.
    Counting by instrument id let a rule on `tiingo:SPY` be judged as the first ever tried on SPY (idea 152) when 167
    had been tried on it through two other sources. An id this function does not recognise is its own asset.
    A CRSP permno (`crsp:90101`) is the ticker its alias file names for it (data/crsp/aliases.json), else itself."""
    adapter, _, symbol = str(instrument_id).partition(":")
    if adapter == "crsp":
        ticker = _crsp_aliases().get(symbol.strip(), "").partition("@")[0]
        return "ticker:" + _SAME_UNDERLYING.get(ticker, ticker) if ticker else str(instrument_id)
    s = symbol.upper()
    if adapter in _SAME_TICKER:
        s = s.partition("@")[0]                          # "FB@2018": the ticker as of a date is still that ticker
        fx = _YAHOO_FX.match(s)
        if fx:                                           # Yahoo writes dollar pairs as "JPY=X"
            return "fx:" + (fx.group(1) + fx.group(2) if fx.group(2) else "USD" + fx.group(1))
        if adapter == "yahoo" and s.endswith("-USD"):
            return "crypto:" + s[:-4]
        return "ticker:" + _SAME_UNDERLYING.get(s, s)
    if adapter == "dukascopy":
        return "fx:" + s
    if adapter in _CRYPTO_VENUES:
        coin = _COIN.match(_COINBASE_PERPS.get(s, s) if adapter == "coinbase_perp" else s)
        if coin:
            return "crypto:" + coin.group(1)
    return str(instrument_id)


def _prior_trials(db, instruments: list[str], exclude_hypothesis: int | None = None) -> int:
    """The number of OTHER ideas (hypotheses) that were backtested on an asset this one shares: at least one
    experiment with status 'ok' that is not the buy-and-hold benchmark. The idea being judged adds one more.

    The unit is the idea, not the experiment row. The walk-forward already pays for choosing inside a parameter grid,
    and an attempt rejected (or failed) before any backtest showed nobody a result, so neither is a further draw.
    Until 2026-12-09 every row counted, grid members and rejected attempts included.
    Counting only ideas on the identical instrument set would let a proposer escape the multiple-testing penalty by
    picking a slightly different subset each time (an LLM does exactly that), so any overlap counts; and the overlap
    is in assets (`asset_key`), not instrument ids, so the same asset from another data source is not a fresh start.
    `exclude_hypothesis` is the idea being judged: a re-test of it does not count itself.
    Ideas loaded from the published ledger count like any other. One whose instruments were all licensed names a label
    there ("crsp:(1251 instruments, licensed)", `db.instrument_list`), which is its own asset: it counts against ideas
    on the same label, and on no ticker."""
    from mqlab.experiments.db import instrument_list
    mine = {asset_key(i) for i in instrument_list(instruments)}
    rows = db.rows("SELECT DISTINCT hypothesis_id, instruments FROM experiments WHERE status = 'ok' AND strategy != 'buy_and_hold'"
                   " AND hypothesis_id != ?", (-1 if exclude_hypothesis is None else int(exclude_hypothesis),))
    return len({e["hypothesis_id"] for e in rows if mine & {asset_key(i) for i in instrument_list(e["instruments"])}})


def luck_bar_variance(periods: int) -> float:
    """Variance of the measured per-period Sharpe of a rule with NO skill over `periods` periods: 1 / periods, the
    sampling variance of a Sharpe ratio whose true value is zero. Multiplied up for the number of trials
    (`metrics.expected_max_sharpe`) it gives the bar an idea must clear.

    Until 2026-12-04 the variance was taken from the Sharpes of the earlier trials themselves. That is the textbook
    form, and it assumes those trials are alike. Here they are not: a Sharpe per 15-minute bar and a Sharpe per day
    are on different scales, and most intraday trials sit far below zero because costs ate them, which is spread
    but not luck. Pooled, they set the bar for a daily rule on large US stocks at an annual Sharpe near 3. The
    sampling variance has neither problem: it has no units to mix, and a rule that costs destroyed adds to the count
    of trials and nothing else. Replayed on every idea judged before the change, no verdict's luck test flips."""
    return 1.0 / max(int(periods) - 1, 1)


@dataclass
class Trial:
    strategy: str
    params: dict[str, Any]
    result: BacktestResult | None = None
    error: str = ""
    status: str = "ok"
    meta: dict[str, Any] = field(default_factory=dict)


def backtest_trial(name: str, params: dict, run: Callable[[], BacktestResult], meta: dict | None = None) -> Trial:
    try:
        return Trial(name, params, result=run(), meta=meta or {})
    except Exception as exc:
        return Trial(name, params, error=f"{type(exc).__name__}: {exc}", status="error", meta=meta or {})


def run_hypothesis(lab, hypothesis: dict[str, Any], thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run every trial of one hypothesis, judge it, and write hypothesis + experiments + verdict to the database."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    spec = hypothesis["spec"]
    runs = [("buy_and_hold", {})] + [(spec["strategy"], p) for p in _grid(spec["grid"], th["max_grid"])]
    trials = (backtest_trial(name, params, lambda: lab.backtest(
        name, spec["instruments"], spec["start"], spec["end"], spec["interval"], params)) for name, params in runs)
    return judge_trials(lab.db, hypothesis, trials, th, instrument_returns(lab, spec))     # positional: callers may wrap the judge


def instrument_returns(lab, spec: dict[str, Any]) -> Callable[[], pd.DataFrame | None]:
    """Close-to-close returns of each instrument on the price panel the backtest used, loaded only when the judge
    asks for them (the exposure check of a small book). The panel comes from the same cache as the backtest."""
    def load() -> pd.DataFrame | None:
        data = lab.backtest_inputs(spec["instruments"], spec["start"], spec["end"], spec["interval"], liquidity=False)
        return data.prices.pct_change(fill_method=None)
    return load


def sample_plan(n: int, th: dict[str, Any], periods_per_year: float | None = None,
                single_setting: bool = False) -> tuple[list[int], int]:
    """Where a sample of `n` periods is cut: ([walk-forward block edges], start of the locked holdout).
    The first edge is the end of the initial training window; each later edge ends one out-of-sample block.

    The initial training window is 40 % of the development sample, but never more than `max_first_train_years` of
    periods: on a long sample 40 % is far more than any choice needs, and every period spent training is one the
    verdict cannot use. An idea with a single parameter set chooses nothing on data, so it gets only a warm-up of
    `single_setting_warmup_years` (for its indicators' look-back). Without `periods_per_year` the year caps are not
    applied (the holdout boundary, the second value, never depends on them)."""
    dev_end = n - int(round(n * th["holdout"]))
    first = int(dev_end * th["first_train"])
    if periods_per_year:
        first = min(first, int(th.get("max_first_train_years", DEFAULT_THRESHOLDS["max_first_train_years"]) * periods_per_year))
        if single_setting:
            first = min(first, int(th.get("single_setting_warmup_years", DEFAULT_THRESHOLDS["single_setting_warmup_years"]) * periods_per_year))
    folds = max(int(th["folds"]), 1)
    return [first + (dev_end - first) * k // folds for k in range(folds + 1)], dev_end


def walk_forward(candidates: list[dict[str, Any]], edges: list[int]) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Re-choose the parameter set at every edge on the data before it; return the stitched out-of-sample returns."""
    pieces, picks = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        best = max(candidates, key=lambda t: sharpe(t["returns"].iloc[:a], t["ppy"]))
        pieces.append(best["returns"].iloc[a:b])
        picks.append(best["params"])
    return pd.concat(pieces), picks


#: On a bar where buy-and-hold re-spreads its money because a member arrived after others had left, a book holding less
#: than this share of its equity is materially in cash: it is no longer a basket of the market (`basket_diluted`).
INVESTED_AT_ARRIVAL = 0.9


def basket_diluted(weights: pd.DataFrame | None) -> bool:
    """Whether a buy-and-hold book (`weights`: the positions held per bar) stopped being a basket of what can be traded.
    The test is made where it can fail: on the bars where the book re-spread its money because an instrument was first
    bought after another had already stopped trading (a universe whose members come and go). There buy-and-hold should be
    fully invested again; if it holds less than INVESTED_AT_ARRIVAL of its equity, the shares meant for names that are
    gone were parked in cash and the book is part market, part cash, by an amount that varies over the sample.

    `strategies.buy_and_hold` spreads its money only over instruments whose series has not ended (since 2026-12-10), so
    the lab's own benchmark passes; this is the safety net for any book that does not (until then, on an index's members
    since 1996, buy-and-hold was half cash by the end). A fixed list whose members only leave (the 2015 S&P 500) has no
    arrival after a departure and is never tested: the cash paid out for a company bought out is part of buy-and-hold."""
    if weights is None or weights.shape[1] < 2 or len(weights) < 2:
        return False
    values = np.abs(np.nan_to_num(weights.to_numpy(dtype=float)))
    held = values > 0
    ever = held.any(axis=0)
    if ever.sum() < 2:
        return False
    n = len(held)
    first = held.argmax(axis=0)[ever]
    last = (n - 1 - held[::-1].argmax(axis=0))[ever]
    left = last[last < n - 1]
    if not len(left):
        return False
    respread = np.unique(first[first > left.min()])           # the bars on which a late arrival was first held
    return bool(len(respread)) and bool((values[respread].sum(axis=1) < INVESTED_AT_ARRIVAL).any())


def tradable_basket(asset_returns: pd.DataFrame) -> pd.Series:
    """The equal-weight basket of what can be traded on each bar: the average return of the instruments that have a
    return on that bar (a column that is NaN, before an instrument joined or after it left, takes no part, and is never
    counted as a zero). NaN on a bar where none has a return."""
    return asset_returns.astype(float).mean(axis=1, skipna=True)


def _exposure(oos: pd.Series, ppy: float, benchmark: dict[str, Any] | None, legs: pd.DataFrame | None,
              max_legs: int, basket: pd.Series | None = None) -> tuple[float | None, float | None, dict[str, float] | None, str | None]:
    """(Sharpe of what is left after removing buy-and-hold exposure, beta to the equal-weight basket, beta to each
    instrument, method). With up to `max_legs` instruments and their returns supplied, the out-of-sample return is
    regressed on every instrument's own return (least squares with an intercept) and the Sharpe is that of intercept
    plus residual: a fixed tilt inside a pair has no beta to the basket of the pair but a beta to each leg. Otherwise
    the regression is on the basket (the benchmark's returns), as it was before 2026-12-09. `basket`, when given,
    replaces the benchmark's returns there (`tradable_basket`, for a buy-and-hold book that `basket_diluted`)."""
    alpha_sr = beta = None
    method = None
    if benchmark is not None or basket is not None:
        b = (basket if basket is not None else benchmark["returns"]).reindex(oos.index).fillna(0.0)
        if float(b.var()) > 0:
            beta = float(oos.cov(b) / b.var())
            alpha_sr, method = sharpe(oos - beta * b, ppy), ("tradable_basket" if basket is not None else "basket")
    if legs is None or legs.shape[1] > max_legs:
        return alpha_sr, beta, None, method
    x = legs.reindex(oos.index).astype(float).fillna(0.0)
    x = x.loc[:, x.std(ddof=1) > 0]                                           # an instrument that never moved here explains nothing
    if x.shape[1] == 0 or len(oos) <= x.shape[1] + 2:
        return alpha_sr, beta, None, method
    y = oos.to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    left = pd.Series(coef[0] + resid, index=oos.index)
    sd_y = float(np.std(y, ddof=1))
    # A perfect fit leaves only rounding error, whose "Sharpe" is arbitrary: nothing is left.
    alpha_sr = 0.0 if float(np.std(resid, ddof=1)) <= 1e-9 * max(sd_y, 1e-300) else sharpe(left, ppy)
    return alpha_sr, beta, {str(c): float(v) for c, v in zip(x.columns, coef[1:])}, "per_instrument"


def _restate_test_metrics(db, experiment_id: int, metrics_test: dict[str, Any]) -> None:
    """Rewrite a stored trial's out-of-sample metrics once the judge knows the final sample plan (the plan depends on
    how many parameter sets were backtested, which is known only after every attempt has been recorded)."""
    db.conn.execute("UPDATE experiments SET metrics_test = ? WHERE id = ?",
                    (json.dumps(to_py(metrics_test), sort_keys=True, default=str), int(experiment_id)))
    db.conn.commit()


def judge_trials(db, hypothesis: dict[str, Any], runs: Iterable[Trial], thresholds: dict[str, Any] | None = None,
                 asset_returns: pd.DataFrame | Callable[[], pd.DataFrame | None] | None = None) -> dict[str, Any]:
    """Record and judge all attempted trials. See the module docstring for the rules.

    `asset_returns`: close-to-close returns of each instrument (one column each), or a function that loads them; used
    by the exposure check when the idea has `max_instruments_for_per_leg_exposure` instruments or fewer. Without it
    the check regresses on the equal-weight buy-and-hold basket."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    spec = hypothesis["spec"]
    hid, _ = db.add_hypothesis(source=hypothesis["source"], family=hypothesis["family"], market_type=hypothesis["market_type"],
                               title=hypothesis["title"], rationale=hypothesis["rationale"], spec=spec)
    earlier_count = _prior_trials(db, spec["instruments"], exclude_hypothesis=hid)
    trials, common = [], dict(instruments=spec["instruments"], interval=spec["interval"], start=spec["start"], end=spec["end"])
    failed_count, last_error = 0, ""
    for trial in runs:
        name, params, res = trial.strategy, trial.params, trial.result
        if res is None:
            db.add_experiment(hid, engine="vector", fidelity="bars", strategy=name, params=params,
                              status=trial.status, error=trial.error, meta=trial.meta, **common)
            if name != "buy_and_hold":
                failed_count += 1
                last_error = trial.error
            continue
        ppy, r = res.meta["periods_per_year"], res.returns.iloc[1:]
        # Provisional plan (a grid): whether this idea turns out to have a single parameter set is known only once every
        # attempt is in, and every attempt is recorded as it arrives. Restated below if the final plan differs.
        edges, dev_end = sample_plan(len(r), th, ppy)
        # train = the whole development sample; test = its walk-forward region with THIS parameter set held fixed;
        # the holdout is stored but takes no part in any choice or verdict.
        m_train, m_test = summarize(r.iloc[:dev_end], ppy), summarize(r.iloc[edges[0]:dev_end], ppy)
        meta = {k: res.meta[k] for k in ("capital", "lag", "periods_per_year", "liquidity_constrained", "funding_applied")}
        if "trades_at_dated_half_spread" in res.meta:     # how many trades were charged that day's own recorded spread
            meta["trades_at_dated_half_spread"] = res.meta["trades_at_dated_half_spread"]
        meta["holdout"] = summarize(r.iloc[dev_end:], ppy)
        eid = db.add_experiment(hid, engine=res.engine, fidelity=res.fidelity, strategy=name, params=params, status="ok", metrics_full=res.metrics,
                                metrics_train=m_train, metrics_test=m_test, costs=res.costs, n_trades=res.n_trades,
                                data_manifests=res.meta.get("data_manifests"), meta={**meta, **trial.meta}, **common)
        trials.append({"id": eid, "strategy": name, "params": params, "returns": r, "ppy": ppy, "full": res.metrics,
                       "train": m_train, "test": m_test, "n_trades": res.n_trades, "edges": edges,
                       **({"diluted": basket_diluted(res.weights)} if name == "buy_and_hold" else {})})

    benchmark = next((t for t in trials if t["strategy"] == "buy_and_hold"), None)
    candidates = [t for t in trials if t["strategy"] != "buy_and_hold"]
    # One backtested parameter set: nothing was chosen on data, so the out-of-sample region starts after a warm-up.
    single_setting = len(candidates) == 1
    for t in trials:
        edges, dev_end = sample_plan(len(t["returns"]), th, t["ppy"], single_setting)
        if edges != t["edges"]:
            t["edges"], t["test"] = edges, summarize(t["returns"].iloc[edges[0]:dev_end], t["ppy"])
            _restate_test_metrics(db, t["id"], t["test"])
    n_trials = earlier_count + 1                     # ideas: the other ideas backtested on these assets, and this one
    details: dict[str, Any] = {"thresholds": th, "trials_this_hypothesis": len(candidates) + failed_count,
                               "earlier_trials_sharing_an_instrument": earlier_count, "trial_unit": "ideas",
                               "single_setting": single_setting,
                               "first_train_periods": trials[0]["edges"][0] if trials else None,
                               "benchmark_test_sharpe": benchmark and benchmark["test"].get("sharpe"), "benchmark_full_sharpe": benchmark and benchmark["full"].get("sharpe")}
    summary = {"hypothesis_id": hid, "title": hypothesis["title"], "source": hypothesis["source"], "n_trials": n_trials}
    if not candidates:
        reason = "every run failed: " + (last_error[:300] if last_error else "no runs")
        db.add_verdict(hid, "error", reason, n_trials=n_trials, details=details)
        return {**summary, "verdict": "error", "reason": reason, "metrics": details}
    active = [t for t in candidates if t["n_trades"] >= th["min_trades"]]
    if not active:
        reason = f"no parameter set traded at least {th['min_trades']} times; nothing to judge"
        db.add_verdict(hid, "inconclusive", reason, n_trials=n_trials, details=details)
        return {**summary, "verdict": "inconclusive", "reason": reason, "metrics": details}

    oos, picks = walk_forward(active, active[0]["edges"])
    final = max(active, key=lambda t: t["train"].get("sharpe") or -1e9)       # the rule to deploy: chosen on the development sample only
    ppy = final["ppy"]
    oos_m = summarize(oos, ppy)
    dev_sr, oos_sr = final["train"].get("sharpe") or 0.0, oos_m.get("sharpe") or 0.0
    sr_var = luck_bar_variance(len(oos))
    dsr = deflated_sharpe(oos, max(n_trials, 1), sr_var)
    max_legs = int(th["max_instruments_for_per_leg_exposure"])
    legs = basket = None
    if asset_returns is not None and len(spec["instruments"]) <= max_legs:
        try:
            legs = asset_returns() if callable(asset_returns) else asset_returns
        except Exception:
            legs = None                                       # no panel: the basket regression below still runs
    diluted = bool(benchmark and benchmark.get("diluted"))
    if diluted and asset_returns is not None and len(spec["instruments"]) > max_legs:
        # Members come and go and the buy-and-hold book was left materially in cash (`basket_diluted`): the market exposure
        # is measured against the equal-weight basket of what could be traded on each bar instead.
        try:
            panel = asset_returns() if callable(asset_returns) else asset_returns
            basket = tradable_basket(panel) if panel is not None and panel.shape[1] else None
        except Exception:
            basket = None                                     # no panel: the buy-and-hold regression still runs, and says so
    alpha_sr, beta, leg_betas, exposure_method = _exposure(oos, ppy, benchmark, legs, max_legs, basket)
    if diluted:
        details["buy_and_hold_diluted"] = ("buy-and-hold was materially in cash on a bar where it re-spread its money after members had left; "
                                           + ("exposure measured against the equal-weight basket of what could be traded on each bar"
                                              if basket is not None else "the instruments' returns could not be loaded: exposure measured against it anyway"))
    stability = float(np.mean([(t["test"].get("sharpe") or 0.0) > 0 for t in active]))
    # How long a position lasts on average: gross exposure divided by the one-way turnover per bar.
    per_bar = float(final["full"].get("annual_turnover") or 0.0) / ppy
    holding_bars = 2.0 * float(final["full"].get("avg_gross_exposure") or 0.0) / per_bar if per_bar > 0 else float("inf")
    holding_limit = th["max_holding_bars"] if "max_holding_bars" in th else settings.max_holding_bars(spec["interval"])
    block_edges = np.cumsum([0] + [b - a for a, b in zip(active[0]["edges"][:-1], active[0]["edges"][1:])])
    positive_blocks = int(sum(float((1.0 + oos.iloc[a:b]).prod()) > 1.0 for a, b in zip(block_edges[:-1], block_edges[1:])))
    bench_oos_sr = benchmark and sharpe(benchmark["returns"].reindex(oos.index).fillna(0.0), ppy)
    details.update(best_params=final["params"], best_train_sharpe=dev_sr, best_test_sharpe=oos_sr, best_full_sharpe=final["full"].get("sharpe"),
                   best_test_return=oos_m.get("total_return"), best_test_max_drawdown=oos_m.get("max_drawdown"),
                   walk_forward_picks=picks, walk_forward_positive_blocks=positive_blocks, walk_forward_blocks=len(picks),
                   oos_periods=oos_m.get("n_periods"), oos_mean_per_period=float(oos.mean()), oos_std_per_period=float(oos.std(ddof=1)) if len(oos) > 1 else 0.0,
                   periods_per_year=ppy, beta_to_buy_and_hold=beta, sharpe_after_removing_market_exposure=alpha_sr,
                   exposure_regressed_on=exposure_method, beta_to_each_instrument=leg_betas,
                   share_of_parameter_sets_profitable_oos=stability, parameter_sets_judged=len(active),
                   average_holding_bars=None if holding_bars == float("inf") else holding_bars, holding_limit_bars=holding_limit,
                   sharpe_variance_of_a_skill_less_rule=sr_var, luck_bar_sharpe=expected_max_sharpe(max(n_trials, 1), sr_var) * float(np.sqrt(ppy)),
                   benchmark_test_sharpe=bench_oos_sr,
                   beats_benchmark_out_of_sample=bool(benchmark and oos_sr > (bench_oos_sr or 0.0)),
                   holdout="locked: the last {:.0%} of the sample took no part in this verdict and is read only at promotion".format(th["holdout"]))
    dsr_ok = dsr is not None and dsr == dsr and dsr >= th["promising_dsr"]
    if (oos_m.get("n_periods") or 0) < th["min_test_periods"]:
        verdict, reason = "inconclusive", f"only {oos_m.get('n_periods')} out-of-sample periods (need {th['min_test_periods']})"
    elif oos_sr <= 0:                    # the verdict is read off the walk-forward only; the development-sample Sharpe is context
        verdict, reason = "negative", f"lost money walk-forward after costs (out-of-sample Sharpe {oos_sr:.2f}; in-sample {dev_sr:.2f})"
    else:
        failed = []
        if not dsr_ok:
            failed.append(f"deflated Sharpe {dsr if dsr == dsr else float('nan'):.2f} is below {th['promising_dsr']} after {n_trials} ideas "
                          "on the same assets (not distinguishable from luck)")
        if alpha_sr is not None and alpha_sr <= 0:
            exposure = ("betas to each instrument " + ", ".join(f"{k} {v:.2f}" for k, v in leg_betas.items())) if leg_betas else f"beta {beta:.2f}"
            failed.append(f"nothing is left after removing market exposure ({exposure}, residual Sharpe {alpha_sr:.2f})")
        if holding_limit and holding_bars > holding_limit:
            failed.append(f"it holds a position for about {holding_bars:.0f} bars on average, longer than a day ({holding_limit:.0f} bars): not a day-trading rule")
        if len(active) >= 3 and stability < th["min_stability"]:
            failed.append(f"only {stability:.0%} of the {len(active)} parameter sets made money out-of-sample (fragile to the setting)")
        if failed:
            verdict, reason = "inconclusive", f"positive walk-forward (Sharpe {oos_sr:.2f}) but " + "; ".join(failed)
        else:
            verdict, reason = "promising", (f"walk-forward Sharpe {oos_sr:.2f} in {positive_blocks}/{len(picks)} profitable blocks; deflated Sharpe {dsr:.2f} "
                                            f"after {n_trials} ideas on the same assets" + ("" if alpha_sr is None else f"; Sharpe {alpha_sr:.2f} after removing market exposure")
                                            + ("" if details["beats_benchmark_out_of_sample"] else "; note: did NOT beat buy-and-hold out-of-sample"))
    db.add_verdict(hid, verdict, reason, best_experiment_id=final["id"], n_trials=n_trials, deflated_sharpe=dsr if dsr == dsr else None, details=details)
    return {**summary, "verdict": verdict, "reason": reason, "best_params": final["params"], "test_sharpe": oos_sr,
            "deflated_sharpe": dsr if dsr == dsr else None, "metrics": details}


def _naive_utc(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def needed_sharpe(db, universe: dict[str, Any], single_setting: bool = True,
                  thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Roughly the annual out-of-sample Sharpe a new idea on `universe` ({instruments, interval, start, end}) must show
    for the judge's luck test to pass, for a proposer's prompt. No network: the number of periods is estimated as the
    years between start and end (end None: today) times the adapters' bars per year, then cut by the holdout and
    `sample_plan` as the judge would. Ideas are counted as the judge counts them, plus one for the new idea.

    sharpe_needed = luck bar + z / sqrt(out-of-sample years), z = 1.645 for the 0.95 deflated-Sharpe threshold: the
    Deflated Sharpe Ratio of normally distributed returns passes when the measured Sharpe exceeds the luck bar by z
    standard errors, and the standard error of an annual Sharpe is about 1 / sqrt(years). Skew and fat tails raise it."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    instruments = list(universe["instruments"])
    interval = universe.get("interval") or "1d"
    # a joined calendar (stocks with crypto) has the rows of the busiest market
    ppy = max(float(adapters.get(adapters.split_id(i)[0]).annualization(interval)) for i in instruments)
    if not universe.get("start"):
        raise ValueError("the universe needs a start date to estimate its sample")
    start, end = _naive_utc(universe["start"]), _naive_utc(universe.get("end") or pd.Timestamp.now(tz="UTC"))
    years = max((end - start).total_seconds() / (365.25 * 86400), 0.0)
    edges, dev_end = sample_plan(int(years * ppy), th, ppy, single_setting)
    oos_periods = max(dev_end - edges[0], 0)
    oos_years = oos_periods / ppy
    ideas = _prior_trials(db, instruments) + 1
    luck = expected_max_sharpe(ideas, luck_bar_variance(oos_periods)) * float(np.sqrt(ppy)) if oos_periods > 1 else None
    z = NormalDist().inv_cdf(float(th["promising_dsr"]))
    return {"out_of_sample_years": round(oos_years, 2), "ideas_counted": ideas, "luck_bar_sharpe": luck,
            "sharpe_needed": None if luck is None or oos_years <= 0 else luck + z / float(np.sqrt(oos_years))}
