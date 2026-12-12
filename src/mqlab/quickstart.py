"""`python -m mqlab quickstart`: from a fresh clone to a judged idea in under a minute, with no key, model or Docker.

On an empty ledger it first loads the published one (experiments/ledger.jsonl: every idea the lab has judged, with
its verdict), so the luck test counts what was already tried. Then it reproduces one published result: the built-in
idea "ts_momentum on yahoo/us_sector_etfs" (found by its spec), with public daily prices for nine US sector ETFs
downloaded from Yahoo (about 7 MB), its walk-forward backtest after costs and the judge run again under today's rules.
It prints the published verdict next to the one computed here.

The reproduction records nothing. Re-judging an idea that is already in the ledger adds no idea, so it would not raise
the luck bar of later ideas on those ETFs (the judge counts ideas, `workflow._prior_trials`), but it would add its
runs and a new verdict that replaces the published one as the idea's latest (what `status`, `app`, the export and the
proposers see), and every run would add more. So it runs on a throwaway copy of the ledger, which is deleted
afterwards: the ledger is the same before and after, and quickstart can be repeated.

`quickstart --empty` starts from nothing instead: one brand-new idea judged in an empty ledger and recorded there,
with a warning that the luck bar is as low as it gets. On a ledger that already holds ideas of its own (not loaded
from the published one) nothing is loaded either; the idea is judged there once and shown again on later runs.
Nothing is written to the ledger if the prices cannot be downloaded.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

UNIVERSE = "yahoo/us_sector_etfs"
STRATEGY = "ts_momentum"
PROBE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/XLK?range=5d&interval=1d"

MEANING = {
    "promising": "it passed every check, the luck adjustment included. The next stage would be a forward test on live quotes (promote).",
    "inconclusive": "it made money out of sample after costs, but not by enough to rule out luck, or it only rode the market. Most ideas end here.",
    "negative": "it lost money out of sample after costs. A negative result is kept: it is shown to every later proposer.",
    "error": "it could not be run; the reason says why.",
}


class QuickstartError(RuntimeError):
    """One line: what went wrong and what to do."""


def _say(text: str) -> None:
    print(text, flush=True)


def _network_or_fail() -> None:
    if os.environ.get("MQLAB_OFFLINE") == "1":
        raise QuickstartError("MQLAB_OFFLINE=1 is set, and quickstart needs to download public prices. Unset it and run again.")
    import requests
    try:
        requests.get(PROBE_URL, timeout=10, headers={"User-Agent": "Mozilla/5.0 (compatible; mqlab-research/0.1)"})
    except requests.RequestException as exc:
        raise QuickstartError(f"no network: could not reach query1.finance.yahoo.com ({type(exc).__name__}). quickstart downloads about "
                              "7 MB of public prices; connect to the internet (or check HTTPS_PROXY / a firewall) and run it again.") from None


def the_idea() -> dict[str, Any]:
    """The template proposer's hypothesis for STRATEGY on UNIVERSE (same spec, so the ledger never holds it twice)."""
    from mqlab.experiments import workflow
    for h in workflow.template_hypotheses(["yahoo"]):
        if h["title"] == f"{STRATEGY} on {UNIVERSE}":
            return h
    raise QuickstartError(f"the built-in idea {STRATEGY} on {UNIVERSE} is not defined in this version of the lab")


def _recorded(lab, spec: dict[str, Any]) -> dict[str, Any] | None:
    for h in lab.db.hypotheses():
        if h["spec"] == spec:
            v = lab.db.latest_verdict(h["id"])
            if v:
                details = v.get("details") or {}
                return {"hypothesis_id": h["id"], "title": h["title"], "verdict": v["verdict"], "reason": v["reason"], "n_trials": v["n_trials"],
                        "deflated_sharpe": v["deflated_sharpe"], "test_sharpe": details.get("best_test_sharpe"), "metrics": details,
                        "judged_at": v["created_at"]}
    return None


def _cost_line(lab, data) -> str:
    from mqlab import settings
    size = float(settings.get("costs", "account_size"))
    parts = []
    for instrument_id in list(data.prices.columns)[:1]:
        model = data.models[instrument_id]
        price = float(data.prices[instrument_id].dropna().iloc[-1])
        fee_bps = model.fee(price, size / price) / size * 1e4
        per_side = fee_bps + model.half_spread_bps + model.slippage_bps
        parts.append(f"about {per_side:.1f} basis points a trade ({fee_bps:.2f} fee + {model.half_spread_bps:.1f} half-spread + "
                     f"{model.slippage_bps:.1f} slippage) at a {size:,.0f}-dollar account (costs.account_size in lab.toml)")
    return "; ".join(parts)


def _num(value: Any, fmt: str = ".2f") -> str:
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return "n/a"


def _published_path(published: str | os.PathLike | None) -> Path:
    from mqlab.paths import EXPERIMENTS_DIR
    return Path(published) if published else EXPERIMENTS_DIR / "ledger.jsonl"


def run(lab=None, empty: bool = False, published: str | os.PathLike | None = None) -> dict[str, Any]:
    """Run quickstart. Raises QuickstartError with a one-line cause and remedy.

    An empty ledger is first loaded from `published` (default experiments/ledger.jsonl) when that file holds ideas,
    and a published result is reproduced without recording anything (`_reproduce`); so is one on a ledger loaded that
    way. With `empty`, on a ledger with ideas of its own, or with no published ledger to load: today's single idea,
    judged once and recorded (`_judge_once`)."""
    from mqlab import Lab
    from mqlab.experiments.db import published_ideas
    lab = lab or Lab()
    state = lab.db.ledger_state()
    path = _published_path(published)
    if not empty and (state["state"] == "seeded" or (state["state"] == "empty" and published_ideas(path))):
        return _reproduce(lab, path, state)
    return _judge_once(lab)


def _judge_once(lab) -> dict[str, Any]:
    """The idea judged in this ledger (recorded), or shown again when it already has a verdict here."""
    from mqlab.experiments import workflow
    from mqlab.paths import data_dir
    started = time.monotonic()
    _say("1/4  Environment: Python and packages are fine; the ledger is " + _short(data_dir() / "experiments.sqlite"))
    _network_or_fail()
    idea = the_idea()
    spec = idea["spec"]
    _say(f"2/4  Idea: {idea['title']}")
    _say(f"     Built-in rule: long each sector ETF whose trailing return is positive (8 parameter sets), on {len(spec['instruments'])} ETFs, "
         f"daily bars {spec['start']} to {spec['end']}.")
    earlier = _recorded(lab, spec)
    if earlier:
        _say(f"3/4  Already judged in this ledger on {earlier['judged_at']}: shown again, not re-run (a re-run would count as another trial).")
        result, fresh = earlier, False
    else:
        _say("3/4  Downloading daily prices from Yahoo (public, no key) ...")
        data = _download(lab, spec)
        _say(f"     {len(data.prices)} daily bars x {data.prices.shape[1]} ETFs. Costs charged: {_cost_line(lab, data)}.")
        _say("     Backtesting walk-forward and judging (last 15 % of history locked away) ...")
        result, fresh = workflow.run_hypothesis(lab, idea), True
    seconds = time.monotonic() - started
    _summary(result, fresh, seconds)
    return {"ok": True, "fresh": fresh, "reproduced": False, "seconds": round(seconds, 1),
            **{k: result.get(k) for k in ("hypothesis_id", "title", "verdict", "reason")}}


def _download(lab, spec: dict[str, Any]):
    try:
        return lab.backtest_inputs(spec["instruments"], spec["start"], spec["end"], spec["interval"])
    except Exception as exc:
        raise QuickstartError(f"could not download the prices ({type(exc).__name__}: {str(exc)[:160]}). Nothing was recorded; "
                              "check the connection and run quickstart again.") from None


def _short(path: Any) -> str:
    from mqlab.doctor import _home
    return _home(path)


def _summary(r: dict[str, Any], fresh: bool, seconds: float) -> None:
    m = r.get("metrics") or {}
    years = (m.get("oos_periods") or 0) / float(m.get("periods_per_year") or 252.0)
    lines = ["", f"4/4  Verdict: {r['verdict'].upper()}  (idea {r['hypothesis_id']}, {seconds:.0f} s)",
             f"     Why: {r['reason']}",
             f"     In plain words: {MEANING.get(r['verdict'], '')}"]
    if m.get("best_test_sharpe") is not None:
        lines += [f"     Out of sample ({years:.1f} years the rule never chose its parameters on): Sharpe {_num(m.get('best_test_sharpe'))} after costs, "
                  f"against {_num(m.get('benchmark_test_sharpe'))} for simply holding the same ETFs.",
                  f"     Luck test: deflated Sharpe {_num(r.get('deflated_sharpe'))} (0.95 needed) after {r.get('n_trials')} idea(s) on these assets; "
                  f"Sharpe left after removing market exposure: {_num(m.get('sharpe_after_removing_market_exposure'))}.",
                  f"     Parameter sets that made money out of sample: {_num(100 * (m.get('share_of_parameter_sets_profitable_oos') or 0), '.0f')} %."]
    if r["verdict"] == "promising" and int(r.get("n_trials") or 0) <= 3:
        lines.append(f"     Caution: only {r.get('n_trials')} idea(s) on these ETFs are counted in this ledger, so the luck bar is as low as it gets. "
                     "A lab that has tried many ideas on the same assets asks much more of each one.")
    lines += ["     Recorded in this checkout's ledger. Every idea judged on these ETFs raises the bar for the next one on them.",
              "", "Next steps:",
              "  1. Browse the idea, its trials and costs:     python -m mqlab app",
              "  2. Test your own rule (needs Docker running): copy examples/my_first_idea.py, edit it, then",
              "                                                python -m mqlab submit my_first_idea.py",
              "  3. See what else is unlocked (a free Alpaca key adds US stocks and ETFs; a model can propose ideas):",
              "                                                python -m mqlab doctor"]
    _say("\n".join(lines))


# ---- reproducing a published result -----------------------------------------------------------------------------------
def _published_record(path: Path, spec: dict[str, Any]) -> dict[str, Any] | None:
    """{hypothesis_id, verdict, reason, judged_at, n_trials} of the idea with this spec in a published ledger file."""
    import json
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["hypothesis"].get("spec") == spec and record.get("verdict"):
                v = record["verdict"]
                return {"hypothesis_id": record["hypothesis"]["id"], "verdict": v["verdict"], "reason": v["reason"],
                        "judged_at": v["created_at"], "n_trials": v["n_trials"], "trial_unit": (v.get("details") or {}).get("trial_unit")}
    return None


def _loaded_record(lab, spec: dict[str, Any]) -> dict[str, Any] | None:
    """The same, from a ledger loaded from the published one: the verdict it was loaded with, even if the idea has
    been judged again here since."""
    seed = lab.db.seed_info() or {}
    for h in lab.db.hypotheses():
        if h["spec"] == spec and lab.db.imported(h["id"]):
            rows = lab.db.rows("SELECT * FROM verdicts WHERE hypothesis_id = ? AND id <= ? ORDER BY id DESC LIMIT 1",
                               (h["id"], seed.get("max_verdict_id", 0)))
            if rows:
                v = rows[0]
                return {"hypothesis_id": h["id"], "verdict": v["verdict"], "reason": v["reason"], "judged_at": v["created_at"], "n_trials": v["n_trials"],
                        "trial_unit": (v.get("details") or {}).get("trial_unit")}
    return None


def _counts(db) -> dict[str, tuple[int, int]]:
    """{table: (rows, highest id)} of the tables a judgement writes."""
    return {t: tuple(db.conn.execute(f"SELECT COUNT(*), COALESCE(MAX(id), 0) FROM {t}").fetchone()) for t in ("hypotheses", "experiments", "verdicts")}


def on_a_throwaway_copy(lab, work):
    """`work()` with `lab.db` replaced by a copy of the ledger in a temporary folder, deleted afterwards whatever
    happens: whatever `work` records is discarded, and the ledger itself is not written."""
    from mqlab.experiments.db import ExperimentDB
    real = lab.db
    folder = tempfile.mkdtemp(prefix="mqlab-reproduce-")
    try:
        target = sqlite3.connect(Path(folder) / "ledger-copy.sqlite")
        try:
            real.conn.backup(target)
        finally:
            target.close()
        copy = ExperimentDB(Path(folder) / "ledger-copy.sqlite")
        lab._db = copy
        try:
            return work()
        finally:
            lab._db = real
            copy.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _why_they_differ(spec: dict[str, Any], published: dict[str, Any], n_trials: Any) -> str:
    dates = ("on more recent data (its sample runs to the day it is run)" if not spec.get("end") else
             f"on the same dates ({spec['start']} to {spec['end']}) with prices downloaded again today, which the source may have revised")
    if published.get("trial_unit") != "ideas":            # judged before 2026-12-09, when the luck test counted backtest runs
        rules = (f"the judging rules were tightened after it was first judged (for one, the luck test now counts ideas tried on the same "
                 f"assets, {n_trials} here, where it counted backtest runs, {published['n_trials']} then)")
    else:
        rules = f"the luck test counts every idea tried on these assets since it was judged ({n_trials} here, {published['n_trials']} then)"
    return f"Why they can differ: {rules}, and it was run {dates}."


def _reproduce(lab, path: Path, state: dict[str, Any]) -> dict[str, Any]:
    from mqlab.experiments import workflow
    from mqlab.paths import data_dir
    started = time.monotonic()
    _say("1/4  Environment: Python and packages are fine; the ledger is " + _short(data_dir() / "experiments.sqlite"))
    _network_or_fail()
    idea = the_idea()
    spec = idea["spec"]
    try:
        published = _loaded_record(lab, spec) if state["state"] == "seeded" else _published_record(path, spec)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise QuickstartError(f"{path.name} is not a ledger export ({type(exc).__name__}). Nothing was loaded; "
                              "`quickstart --empty` starts from nothing instead.") from None
    if published:
        _say(f"2/4  Reproducing published idea {published['hypothesis_id']}: {idea['title']} (published verdict "
             f"{published['verdict'].upper()}, judged {published['judged_at'][:10]}).")
    else:
        _say(f"2/4  Idea: {idea['title']} (not in the published ledger: judged here for the first time, on a throwaway copy).")
    _say(f"     Built-in rule: long each sector ETF whose trailing return is positive (8 parameter sets), on {len(spec['instruments'])} ETFs, "
         f"daily bars {spec['start']} to {spec['end']}.")
    _say("3/4  Downloading daily prices from Yahoo (public, no key) ...")
    data = _download(lab, spec)
    _say(f"     {len(data.prices)} daily bars x {data.prices.shape[1]} ETFs. Costs charged: {_cost_line(lab, data)}.")
    seeded = None
    if state["state"] == "empty":
        try:
            seeded = lab.db.import_jsonl(path)                   # one transaction: all of it or nothing
        except ValueError as exc:
            raise QuickstartError(f"could not load the published ledger ({exc}). `quickstart --empty` starts from nothing instead.") from None
        _say(f"     Loaded the published ledger: {seeded['ideas']} ideas already judged, so the luck test counts what was already tried. "
             "`quickstart --empty` starts from nothing instead.")
    _say("     Re-running its walk-forward backtest and the judge with today's rules, on a throwaway copy of the ledger ...")
    before = _counts(lab.db)
    result = on_a_throwaway_copy(lab, lambda: workflow.run_hypothesis(lab, idea))
    unchanged = _counts(lab.db) == before
    seconds = time.monotonic() - started
    m = result.get("metrics") or {}
    ideas = lab.db.ledger_state()
    lines = [""]
    if published:
        lines.append(f"4/4  Published: {published['verdict'].upper()} (judged {published['judged_at'][:10]}): {published['reason']}")
    lines += [f"     Here today: {result['verdict'].upper()} ({seconds:.0f} s): {result['reason']}"]
    if published:
        lines.append("     " + _why_they_differ(spec, published, result.get("n_trials")))
    if m.get("best_test_sharpe") is not None:
        lines.append(f"     Luck test: deflated Sharpe {_num(result.get('deflated_sharpe'))} (0.95 needed) after {result.get('n_trials')} ideas tried "
                     f"on these ETFs; out of sample it earned Sharpe {_num(m.get('best_test_sharpe'))} after costs, against "
                     f"{_num(m.get('benchmark_test_sharpe'))} for holding the same ETFs.")
    lines.append("     Nothing was added to the ledger: the reproduction ran on a throwaway copy, so it can be repeated and raises no bar."
                 if unchanged else "     Warning: the ledger changed while the reproduction ran (another process wrote to it).")
    lines += ["", "Next steps:",
              f"  1. Browse the {ideas['ideas']} ideas and why each was judged as it was:  python -m mqlab app",
              "  2. Try any built-in rule on any instruments (records nothing):",
              "       python -m mqlab backtest ma_cross yahoo:SPY yahoo:TLT --start 2010-01-01",
              "  3. Test your own rule (needs Docker running): copy examples/my_first_idea.py, edit it, then",
              "       python -m mqlab submit my_first_idea.py"]
    _say("\n".join(lines))
    return {"ok": True, "fresh": False, "reproduced": True, "seconds": round(seconds, 1), "ledger_unchanged": unchanged,
            "seeded": seeded["ideas"] if seeded else None, "published": published,
            **{k: result.get(k) for k in ("hypothesis_id", "title", "verdict", "reason", "n_trials", "deflated_sharpe")}}
