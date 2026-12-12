"""Which model writes signal code that does what it was asked to: `python -m mqlab bench [SOURCE ...]`.

Five small tasks, each a precise trading rule with one right answer that this file also implements (`reference`). A
model gets the same instructions, the same sandbox, the same behaviour check and the same number of attempts as in a
real research round (`proposers.make_coder`, `generated.run_generated`), on a throwaway ledger. Its final code passes
a task when its positions equal the reference's on at least 97 % of bars. Nothing here measures profit: the question
is only whether the code is the rule.

The tasks are chosen to hit the ways model-written code has failed in this lab: the one-bar delay between a weight and
its trade (turn of the month, the session rule), trading on a schedule and holding in between (monthly ranking), the
session calendar and staying flat overnight (the session rule), the market-wide context series (volatility term
structure), and a rule with memory (the pair).

Results go to data/research/model_bench.json. They are a reason to order `free_models` in lab.toml, nothing more.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import json
import numpy as np
import pandas as pd

from mqlab import llm, settings
from mqlab.paths import data_dir

PASS_SHARE = 0.97
SECTORS = ["alpaca:SPY", "alpaca:XLB", "alpaca:XLE", "alpaca:XLF", "alpaca:XLI", "alpaca:XLK", "alpaca:XLP", "alpaca:XLU", "alpaca:XLV", "alpaca:XLY"]


# ---- the rules, as this lab reads them ---------------------------------------------------------------------------------
def _turn_of_month(data) -> pd.DataFrame:
    cal = data.features["calendar"]
    # held from the close of the last day to the close of day 3  =>  set one bar before each of those closes
    on = (cal["trading_days_to_month_end"] <= 1) | (cal["trading_day_of_month"] == 1)
    return pd.DataFrame({c: on.astype(float) for c in data.prices.columns}, index=data.prices.index)


def _monthly_top_three(data) -> pd.DataFrame:
    prices, cal = data.prices, data.features["calendar"]
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    past = prices.pct_change(126)
    for t in np.flatnonzero((cal["trading_day_of_month"] == 1).to_numpy()):
        row = past.iloc[t]
        if row.notna().all():
            out.iloc[t] = 0.0
            out.iloc[t, [prices.columns.get_loc(c) for c in row.nlargest(3).index]] = 1.0 / 3.0
    return out.ffill().fillna(0.0)


def _first_bar_direction(data) -> pd.DataFrame:
    close, cal = data.prices.iloc[:, 0].to_numpy(dtype=float), data.features["calendar"]
    first, last = np.flatnonzero((cal["session_first_bar"] == 1).to_numpy()), np.flatnonzero((cal["session_last_bar"] == 1).to_numpy())
    target = np.zeros(len(close))
    for n, f in enumerate(first):
        ends = last[last >= f]
        earlier = last[last < f]
        if not len(ends) or not len(earlier):
            continue
        # open from the close of the second bar (set on the first) to the close of the last bar (flat set one bar before it)
        target[f:ends[0] - 1] = np.sign(close[f] - close[earlier[-1]])
    return pd.DataFrame({data.prices.columns[0]: target}, index=data.prices.index)


def _vix_term_structure(data) -> pd.DataFrame:
    ctx = data.features["context"]
    on = (ctx["vix"] < ctx["vix3m"]).astype(float)
    return pd.DataFrame({c: on for c in data.prices.columns}, index=data.prices.index)


def _pair(data) -> pd.DataFrame:
    a, b = data.prices.columns
    spread = np.log(data.prices[a]) - np.log(data.prices[b])
    z = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).to_numpy()
    state, rows = 0, []
    for value in z:
        if np.isfinite(value):
            if state == 0 and value > 2:
                state = -1
            elif state == 0 and value < -2:
                state = 1
            elif (state == -1 and value <= 0) or (state == 1 and value >= 0):
                state = 0
        rows.append((0.5 * state, -0.5 * state))
    return pd.DataFrame(rows, index=data.prices.index, columns=[a, b])


DELAY = (" Remember the one-bar delay: a weight returned on a bar is traded at the close of the NEXT bar, so set each weight one bar before the close "
         "at which the position has to change. Use PARAM_GRID = {} (one run).")
TASKS: list[dict[str, Any]] = [
    {"key": "turn_of_month", "instruments": ["alpaca:SPY"], "interval": "1d", "start": "2018-01-01", "end": "2024-12-31", "reference": _turn_of_month,
     "title": "Turn of the month in SPY",
     "reason": "Hold SPY (weight 1.0) only around the turn of the month. The position must be held from the close of the last trading day of each month "
               "until the close of the third trading day of the next month; the account is in cash (0.0) at all other times. Use features['calendar'] "
               "(trading_days_to_month_end is 0 on the last trading day; trading_day_of_month is 1 on the first)." + DELAY},
    {"key": "monthly_top_three", "instruments": SECTORS, "interval": "1d", "start": "2018-01-01", "end": "2024-12-31", "reference": _monthly_top_three,
     "title": "Monthly top three by six-month return",
     "reason": "On each bar where features['calendar']['trading_day_of_month'] == 1, rank the ten instruments by prices.pct_change(126) on that bar and "
               "set targets of 1/3 on the three highest and 0.0 on the others. On every other bar return NaN for every instrument (hold). On a decision bar "
               "where any instrument has no 126-bar return yet, return NaN too. Use PARAM_GRID = {} (one run)."},
    {"key": "first_bar_direction", "instruments": ["alpaca:SPY"], "interval": "1h", "start": "2023-01-01", "end": "2024-12-31", "reference": _first_bar_direction,
     "title": "Follow the first bar of the session, flat overnight",
     "reason": "Each session, compare the close of the session's first bar with the close of the previous session's last bar: if it is higher be long "
               "SPY (1.0) for the rest of the session, if lower be short (-1.0), if equal stay flat. The position must be open from the close of the "
               "session's SECOND bar until the close of the session's LAST bar, and there must be no position overnight. Use features['calendar'] "
               "(session_first_bar, session_last_bar); the panel has rows only inside the session." + DELAY},
    {"key": "vix_term_structure", "instruments": ["alpaca:SPY"], "interval": "1d", "start": "2018-01-01", "end": "2024-12-31", "reference": _vix_term_structure,
     "title": "SPY when the volatility curve slopes up",
     "reason": "Return weight 1.0 on SPY on every bar where features['context']['vix'] is below features['context']['vix3m'] on that bar, and 0.0 on every "
               "other bar, including bars where either value is missing. Use PARAM_GRID = {} (one run)."},
    {"key": "pair", "instruments": ["alpaca:XLK", "alpaca:XLU"], "interval": "1d", "start": "2018-01-01", "end": "2024-12-31", "reference": _pair,
     "title": "XLK against XLU on the z-score of their log price ratio",
     "reason": "spread = log(price of alpaca:XLK) - log(price of alpaca:XLU). z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std(), using "
               "bars up to and including the current one. Keep a state. When flat and z > 2: target alpaca:XLK -0.5 and alpaca:XLU +0.5. When flat and "
               "z < -2: alpaca:XLK +0.5 and alpaca:XLU -0.5. When in the first position and z <= 0, or in the second and z >= 0: both 0.0. While z is "
               "not yet defined, both 0.0. Return the state's targets on every bar. Use PARAM_GRID = {} (one run)."},
]


def run_task(task: dict[str, Any], spec: str, attempts: int = 3) -> dict[str, Any]:
    """One model on one task, through the same code path as a research round, on a ledger that is thrown away."""
    from mqlab.api import Lab
    from mqlab.experiments import generated, proposers
    from mqlab.experiments.signal_contract import cap_weights
    began = monotonic()
    out: dict[str, Any] = {"task": task["key"], "passed": False, "match": None, "attempts": 0, "model_calls": 0, "problem": ""}
    with TemporaryDirectory(prefix="mqlab-bench-") as folder:
        lab = Lab(db_path=str(Path(folder) / "bench.sqlite"))
        try:
            hypothesis = {"title": task["title"], "rationale": task["reason"], "source": "llm-code", "family": "generated", "market_type": "etf",
                          "spec": {"interval": task["interval"], "start": task["start"], "end": task["end"], "has_funding": False, "strategy": "generated",
                                   "universe": "bench", "instruments": task["instruments"], "proposal": task["title"], "rationale": task["reason"]}}
            write, review, state = proposers.make_coder(hypothesis, spec)
            try:
                code, coding_error = write(), ""
            except (ValueError, llm.LLMError) as exc:
                code, coding_error = None, f"{type(exc).__name__}: {exc}"
            result = generated.run_generated(lab, hypothesis, code, write, attempts=attempts, coding_error=coding_error, review=review)
            runs = [e for e in lab.db.experiments(result["hypothesis_id"]) if e["strategy"] == "generated"]
            out["attempts"] = max([int((e["meta"] or {}).get("attempt") or 0) for e in runs] or [0])
            out["model_calls"] = state["calls"]
            final = [e for e in runs if int((e["meta"] or {}).get("attempt") or 0) == out["attempts"]]
            if not final or any(e["status"] != "ok" for e in final):
                out["problem"] = ("no runnable code after its attempts: " + next((e["error"] for e in reversed(runs) if e["error"]), "no attempt was recorded"))[:300]
                return out
            data = lab.backtest_inputs(task["instruments"], task["start"], task["end"], task["interval"], features=True)
            weights = generated.sandbox(state["code"], data, len(data.prices))[0]["weights"]
            mine = pd.DataFrame(cap_weights(weights, 1.0), index=data.prices.index, columns=data.prices.columns).ffill().fillna(0.0)
            same = (np.abs(mine.to_numpy() - task["reference"](data).to_numpy()) < 1e-6).all(axis=1)
            out["match"] = round(float(same.mean()), 4)
            out["passed"] = bool(out["match"] >= PASS_SHARE)
            if not out["passed"]:
                out["problem"] = f"the code runs, but its positions equal the rule's on only {out['match']:.1%} of bars"
        except Exception as exc:
            out["problem"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            out["seconds"] = round(monotonic() - began, 1)
            lab.db.close()
    return out


def run(specs: list[str] | None = None, tasks: list[str] | None = None) -> dict[str, Any]:
    """Every model on every task (models side by side, each model's tasks one after another), best first."""
    from mqlab.api import Lab
    from mqlab.experiments import generated
    specs = list(specs or settings.get("research", "free_models"))
    chosen = [t for t in TASKS if not tasks or t["key"] in tasks]
    generated.ensure_image()
    warm = Lab()
    for task in chosen:                               # fetch each panel once, so the models' threads only read the cache
        warm.backtest_inputs(task["instruments"], task["start"], task["end"], task["interval"], features=True)
    keep = generated.EXPERIMENTS_DIR
    with TemporaryDirectory(prefix="mqlab-bench-code-") as scratch:
        generated.EXPERIMENTS_DIR = Path(scratch)                  # benchmark files are not research: keep them out of the archive
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
                rows = list(pool.map(lambda spec: [run_task(task, spec) for task in chosen], specs))
        finally:
            generated.EXPERIMENTS_DIR = keep
    models = []
    for spec, results in zip(specs, rows):
        models.append({"model": spec, "passed": sum(r["passed"] for r in results), "of": len(results),
                       "runnable": sum(r["match"] is not None for r in results),
                       "seconds_per_task": round(sum(r["seconds"] for r in results) / max(len(results), 1), 1), "tasks": results})
    models.sort(key=lambda m: (-m["passed"], -m["runnable"], m["seconds_per_task"]))
    out = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "pass_rule": f"positions equal the rule's on at least {PASS_SHARE:.0%} of bars",
           "tasks": [t["key"] for t in chosen], "models": models}
    folder = data_dir() / "research"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
