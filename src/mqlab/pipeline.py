"""The lab as one pipeline: an idea is proposed, tested on history, promoted, forward-tested on live quotes, reviewed.

    ideate   propose hypotheses                        template | spec | code | rdagent, with any LLM (`mqlab.llm`)
    test     backtest and judge what is untested       one judge for built-in strategies and generated signal code
    promote  freeze a tested rule for forward testing  automatic for "promising" ideas that also pass the locked holdout
                                                       and an independent engine; any tested idea by hand
    paper    one forward step per completed bar        simulated fills on live public quotes; never a real order;
                                                       sized by the portfolio layer, cut by its risk rules
    status   where every idea stands                   the funnel, each forward test against its backtest, the book

`run` chains all five. Every stage also works alone and picks up whatever the earlier stages left in the one
experiment database (`data/experiments.sqlite`), so a stage can be re-run, scheduled, or skipped independently.

Stage boundaries, stated plainly:
  * The code-writing proposers (`code`, `rdagent`) test as they propose: each verdict steers the next idea. They call
    this module's own judge on the same data, engine and costs, so `test` has nothing left to do for those ideas, but
    can re-test them later (`test ID --retest`) from the archived code.
  * Automatic promotion asks more than the verdict. The idea must make money on the locked holdout (the last 15 % of
    history, which no choice or verdict ever saw), and a built-in strategy must also make money when the same rule is
    replayed through the NautilusTrader event engine. An idea that fails is recorded as rejected and not retried.
  * A forward test is evidence only once it has run for a while. `review` says "too_early" below 20 marks, and after
    that compares the forward mean return with the walk-forward backtest mean (a z-score; below -2 is flagged).
  * Paper accounts for promoted ideas can go short, capped at 1x gross, and are charged borrow and funding. They
    cannot be liquidated or margin-called, and fills assume the quoted size is available.
"""
from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mqlab import adapters, settings, strategies
from mqlab.experiments import workflow
from mqlab.experiments.db import ledger_line as db_ledger_line
from mqlab.paths import data_dir, generated_code_file
from mqlab.settings import BAR_SECONDS

PROPOSERS = ("template", "spec", "code", "rdagent")
MIN_MARKS = 20                 # default; lab.toml [forward] min_marks overrides it


def _as_hypothesis(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("source", "family", "market_type", "title", "rationale", "spec")}


def _date(value: Any) -> Any:
    """The experiments table stores an open-ended sample as the text 'None'."""
    return None if value in (None, "", "None") else value


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    return {k: r.get(k) for k in ("hypothesis_id", "title", "source", "verdict", "reason", "test_sharpe", "deflated_sharpe", "n_trials")}


# ---- what may be researched right now ---------------------------------------------------------------------------------
def probe_universe(lab, universe: dict[str, Any], timeout_s: float = 120.0) -> str:
    """Can an idea on this universe go all the way to a forward test today? "" if yes, otherwise the reason.
    Checks, against the live sources: every instrument can be held, recent bars arrive, and every instrument has a
    live two-sided quote for the paper account to fill on. A source that cannot answer within `timeout_s` is not one
    a forward test stepping every few minutes can rely on, so that counts as a failure too."""
    try:
        return _within(timeout_s, lambda: _probe(lab, universe))
    except TimeoutError:
        return f"the source did not answer the probe within {timeout_s:g} seconds"


def _within(timeout_s: float, work):
    """`work()`, or TimeoutError if it has not finished in `timeout_s` seconds (it is left to finish or die in the
    background). The scheduled research run goes through these checks, so none of them may take unbounded time."""
    import threading
    box: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            box.append((True, work()))
        except Exception as exc:
            box.append((False, exc))
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if not box:
        raise TimeoutError(f"the source did not answer within {timeout_s:g} seconds")
    ok, value = box[0]
    if not ok:
        raise value
    return value


def _still_trading(instruments: Sequence[str]) -> list[str]:
    """The instruments that can still be quoted: all of them, except in a universe fixed in the past, which keeps the
    companies that were later bought or delisted."""
    def quotable(instrument_id: str) -> bool:
        adapter_id, symbol = adapters.split_id(instrument_id)
        return getattr(adapters.get(adapter_id), "quotable", lambda _symbol: True)(symbol)
    return [i for i in instruments if quotable(i)]


def _backtest_only(instruments: Sequence[str]) -> list[str]:
    """The adapters among these instruments' that serve history only (`backtest_only = True`: no live quotes, data
    that ends in the past, such as the licensed CRSP panel). A forward test there would have nothing to fill on."""
    out = []
    for adapter_id in dict.fromkeys(str(i).partition(":")[0] for i in instruments):
        try:
            if getattr(adapters.get(adapter_id), "backtest_only", False) is True:
                out.append(adapter_id)
        except Exception:               # an id no adapter knows is left to the checks that follow
            continue
    return out


def _not_forward_testable(instruments: Sequence[str]) -> str:
    """Why a forward test cannot run on these instruments, or "". Either an adapter serves history only
    (`backtest_only = True`: no live quotes at all), or not one of the instruments can still be quoted (`quotable`; a
    universe of an index's members over the years keeps hundreds of companies that no longer trade, and a forward test
    needs at least one that does). Stops at the first quotable instrument (they are listed first in such a universe)."""
    if not instruments:
        return ""
    shut = _backtest_only(instruments)
    if shut:
        return f"its instruments come from {', '.join(shut)}, which serves history only (no live quotes)"
    for instrument_id in instruments:
        try:
            adapter_id, symbol = adapters.split_id(instrument_id)
            if getattr(adapters.get(adapter_id), "quotable", lambda _symbol: True)(symbol):
                return ""
        except Exception:               # an id no adapter knows is left to the checks that follow
            return ""
    return f"none of its {len(instruments)} instruments can be quoted live any more (no live quotes to fill a paper account on)"


def _quote_sample(instruments: Sequence[str], most: int = 12) -> list[str]:
    """The instruments whose live quote stands for the universe's: all that can still be quoted, or for a universe of
    more than 40 an even sample of `most` of them (hundreds of quote requests every quarter of an hour would spend
    the source's allowance on nothing)."""
    alive = _still_trading(instruments)
    if len(alive) <= 40:
        return alive
    return [alive[k * len(alive) // most] for k in range(most)]


def _probe(lab, universe: dict[str, Any]) -> str:
    now = pd.Timestamp.now(tz="UTC")
    seconds = BAR_SECONDS.get(universe["interval"], 86400)
    try:
        for instrument_id in universe["instruments"]:
            if not lab.instrument(instrument_id).tradable:
                return f"{instrument_id} is a reference series, not something an account can hold"
        # Fresh bars are looked for on the first instrument that can still be quoted (the first one, unless the universe keeps
        # companies that no longer trade ahead of it): one request, whatever the size of the universe.
        first = next(iter(_still_trading(universe["instruments"][:1]) or _still_trading(universe["instruments"])), universe["instruments"][0])
        adapter_id, symbol = adapters.split_id(first)
        bars = adapters.get(adapter_id).fetch(symbol, adapters.base.DataKind.BARS, now - pd.Timedelta(seconds=max(40 * seconds, 6 * 86400)), None, universe["interval"])
        if bars.empty or now - bars.index[-1] > pd.Timedelta(days=5):
            return f"no recent {universe['interval']} bars for {first} (latest: {bars.index[-1] if len(bars) else 'none'})"
        sample = _quote_sample(universe["instruments"])
        if not sample:
            return "no instrument in it can be quoted any more"
        for instrument_id in sample:
            adapter_id, symbol = adapters.split_id(instrument_id)
            quote = adapters.get(adapter_id).live_quote(symbol)
            if not 0 < quote["bid"] < quote["ask"]:
                return f"no live two-sided quote for {instrument_id}"
    except Exception as exc:
        return f"probe failed: {type(exc).__name__}: {exc}"[:240]
    return ""


def cost_to_move(lab, universe: dict[str, Any], sample: int = 5, bars: int = 400) -> float:
    """One round trip's cost as a share of the typical move of one bar: the median, over up to `sample` instruments, of
    (2 x per-side fee, half-spread and slippage for an order of the whole account; instruments sampled evenly across the universe) / (median absolute bar-to-bar move
    over the last `bars` bars). Near or above 1, a rule must predict almost every bar's move just to pay its way."""
    size, now = float(settings.get("costs", "account_size")), pd.Timestamp.now(tz="UTC")
    seconds, ratios = BAR_SECONDS.get(universe["interval"], 86400), []
    members = _still_trading(universe["instruments"])
    for instrument_id in members[::max(1, len(members) // sample)][:sample]:          # spread across the list, not its first few names
        adapter_id, symbol = adapters.split_id(instrument_id)
        a = adapters.get(adapter_id)
        window = pd.Timedelta(seconds=max(bars * seconds * (24.0 / a.session_hours) * 1.6, 5 * 86400))      # sessions, weekends, holidays
        close = a.fetch(symbol, adapters.base.DataKind.BARS, now - window, None, universe["interval"])["close"].tail(bars)
        move = float(close.pct_change().abs().median())
        model, price = a.cost_model(a.instrument(symbol)), float(close.iloc[-1])
        per_side = model.fee(price, size / price) / size + (model.half_spread_bps + model.slippage_bps) / 1e4
        if not move > 0:
            raise ValueError(f"{instrument_id} has no recent price movement to compare costs with")
        ratios.append(2.0 * per_side / move)
    return float(np.median(ratios))


def research_universes(lab, adapter_ids: list[str] | None = None, universe: str | None = None, refresh: bool = False) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    """(universes new ideas may use, universes left out and why), under lab.toml: venues the owner cannot use
    (`[access] closed_venues`), the horizon, with `testable_only` a live probe of each remaining universe, and with
    `max_cost_to_move` a comparison of costs with the size of the moves there. The probe and the cost figure are
    remembered for 12 hours in data/testable_universes.json."""
    cfg = settings.load()["research"]
    limit = float(cfg["max_cost_to_move"])
    path = data_dir() / "testable_universes.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.is_file() and not refresh else {}
    now, kept, left_out = pd.Timestamp.now(tz="UTC"), {}, []
    listed = [(key, u) for key, u in workflow.available_universes(adapter_ids).items() if not universe or key == universe]
    for n, (key, u) in enumerate(listed, 1):
        shut = settings.closed_to_owner(u["instruments"])
        if shut:
            left_out.append({"universe": key, "reason": f"{', '.join(shut)} is not open to the account holder (lab.toml [access] closed_venues)"})
            continue
        if u.get("min_recorded_days"):                 # data the venue does not publish and this lab has to collect as it happens
            have = min((r["days"] * r["coverage"] for r in (adapters.get(adapters.split_id(i)[0]).recorded(adapters.split_id(i)[1])
                                                           for i in u["instruments"] if hasattr(adapters.get(adapters.split_id(i)[0]), "recorded"))), default=0.0)
            if have < u["min_recorded_days"]:
                left_out.append({"universe": key, "reason": f"{have:.1f} of the {u['min_recorded_days']} days of funding history it needs have been recorded "
                                                            "(the venue publishes none; `python -m mqlab record` collects it and the schedule runs that)"})
                continue
        if not settings.horizon_allows(u["interval"], cfg["horizon"]):
            left_out.append({"universe": key, "reason": f"{u['interval']} bars are outside the '{cfg['horizon']}' horizon set in lab.toml"})
            continue
        seen = cache.get(key)
        if not seen or now - pd.Timestamp(seen["checked_at"]) > pd.Timedelta(hours=12):
            seen = {"checked_at": now.isoformat()}
        if ((cfg["testable_only"] and "reason" not in seen)
                or (limit > 0 and "cost_to_move" not in seen and not (cfg["testable_only"] and seen.get("reason")))):
            # A cold probe of every universe takes minutes: one line each on stderr (stdout stays the command's JSON).
            print(f"probing {n}/{len(listed)} {key}", file=sys.stderr, flush=True)
        if cfg["testable_only"]:
            if "reason" not in seen:
                seen["reason"] = probe_universe(lab, u)
                cache[key] = seen
                path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            if seen["reason"]:
                left_out.append({"universe": key, "reason": "not testable end to end today: " + seen["reason"]})
                continue
        if limit > 0:
            if "cost_to_move" not in seen:
                try:
                    seen["cost_to_move"] = _within(300.0, lambda: cost_to_move(lab, u))
                except Exception as exc:
                    seen["cost_to_move"], seen["cost_error"] = None, f"{type(exc).__name__}: {exc}"[:200]
                cache[key] = seen
                path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            ratio = seen["cost_to_move"]
            if ratio is None:
                left_out.append({"universe": key, "reason": "costs could not be compared with the size of its moves: " + seen.get("cost_error", "")})
                continue
            if ratio > limit:
                left_out.append({"universe": key, "cost_to_move": ratio,
                                 "reason": f"a round trip costs {ratio:.0%} of a typical {u['interval']} move there, above the {limit:.0%} set in lab.toml "
                                           "(max_cost_to_move): costs would decide every result"})
                continue
            u = {**u, "cost_to_move": ratio}
        kept[key] = u
    return kept, left_out


# ---- stage 1: ideate -------------------------------------------------------------------------------------------------
def sandbox_or_fail(who: str) -> None:
    """RuntimeError naming the cause and the fix when the Docker sandbox cannot run. Code that is not part of the lab
    (written by a model or by a person) is only ever run in that container, so without it there is nothing to judge."""
    from mqlab.experiments.generated import SandboxError, ensure_image
    try:
        ensure_image()
    except SandboxError as exc:
        cause = exc.__cause__
        raise RuntimeError(f"{who} runs signal code only inside the no-network Docker sandbox, and the sandbox is not available "
                           f"({exc}{': ' + type(cause).__name__ if cause else ''}). Install Docker Desktop (Windows, macOS) or Docker Engine "
                           "(Linux), start it, and run this again (`python -m mqlab doctor` checks it). Nothing was recorded.") from None


def _needs_before_probing(proposer: str, llm: str | None) -> str | None:
    """The model the spec/code proposers will use, after checking that it and (for `code`) the sandbox exist."""
    if proposer not in ("spec", "code"):
        return None
    from mqlab import llm as llm_module
    try:
        chosen = llm or llm_module.default_spec()
    except llm_module.LLMError as exc:
        raise RuntimeError(f"the {proposer} proposer needs a model and none is configured ({exc}). Set MQLAB_LLM in .env or pass --llm "
                           "(see .env.example); without a model use --proposer template, or `submit` an idea of your own.") from None
    if proposer == "code":
        sandbox_or_fail("the code proposer")
    return chosen


def ideate(lab, proposer: str = "template", n: int = 5, universe: str | None = None, adapter_ids: list[str] | None = None,
           llm: str | None = None) -> dict[str, Any]:
    """Propose up to `n` new hypotheses and store them. `llm` names the model for the `spec` and `code` proposers
    (see mqlab/llm.py; default MQLAB_LLM). Returns the ids."""
    if proposer == "claude":                          # the old name for: specs from the Claude CLI
        proposer, llm = "spec", llm or "claude"
    if proposer not in PROPOSERS:
        raise ValueError(f"proposer must be one of {PROPOSERS}")
    if n < 1:
        raise ValueError("n must be positive")
    if universe and universe not in workflow.available_universes(adapter_ids):
        raise ValueError(f"unknown or unavailable research universe: {universe}")
    chosen = _needs_before_probing(proposer, llm)          # a missing model or Docker is said at once, before minutes of probing
    universes, left_out = research_universes(lab, adapter_ids, universe)
    if not universes:
        raise ValueError("no universe is open for research: " + "; ".join(f"{x['universe']}: {x['reason']}" for x in left_out[:6]))
    out: dict[str, Any] = {"proposer": proposer, "proposed": [], "tested_by_proposer": proposer in ("code", "rdagent"), "notes": [],
                           "horizon": settings.get("research", "horizon"), "universes": sorted(universes)}
    if proposer in ("spec", "code"):
        out["llm"] = chosen
    if proposer == "rdagent":
        from mqlab import rdagent
        session = rdagent.research(loops=n, universes=sorted(universes))
        verdicts = [json.loads(line.split(" ", 1)[1]) for line in session.get("output", []) if line.startswith("MQLAB_VERDICT ")]
        out["proposed"], out["results"] = [v["hypothesis_id"] for v in verdicts], [_brief(v) for v in verdicts]
        if not session.get("ok"):
            out["notes"].append(f"RD-Agent session ended with exit code {session.get('exit_code')}: {str(session.get('error', ''))[-400:]}")
        out["session"] = {k: session.get(k) for k in ("log", "trace", "exit_code")}
        return out
    if proposer == "code":
        from mqlab.experiments import proposers
        export = (lambda _result: lab.db.export_jsonl()) if lab._db_path is None else None
        results, notes = proposers.propose_code(lab, universes, n, llm, on_result=export)
        out["proposed"], out["results"] = [r["hypothesis_id"] for r in results], [_brief(r) for r in results]
        out["notes"].extend(notes)
        return out
    if proposer == "template":
        allowed = {tuple(u["instruments"]) for u in universes.values()}
        candidates = [h for h in workflow.template_hypotheses(adapter_ids) if tuple(h["spec"]["instruments"]) in allowed]
    else:
        from mqlab.experiments import proposers
        candidates, notes = proposers.propose_spec(lab, universes, n, llm)
        out["notes"].extend(notes)
    for h in candidates:
        if len(out["proposed"]) >= n:
            break
        if lab.db.tested(h["spec"]):
            continue
        hid, _ = lab.db.add_hypothesis(**_as_hypothesis(h))
        out["proposed"].append(hid)
    if not out["proposed"]:
        out["notes"].append("no new hypotheses: every candidate has already been tested")
    return out


# ---- stage 2: test ---------------------------------------------------------------------------------------------------
def _archived_code(db, hypothesis_id: int) -> tuple[str | None, str]:
    """The generated source the latest verdict was reached with (else the last attempt's)."""
    verdict = db.latest_verdict(hypothesis_id)
    rows = [e for e in db.experiments(hypothesis_id) if e["meta"].get("code_path")]
    best = [e for e in rows if verdict and e["id"] == verdict.get("best_experiment_id")]
    for e in best or rows[::-1]:
        path = generated_code_file(e["meta"]["code_path"])         # ValueError for a path outside experiments/generated/
        if path.is_file():
            return path.read_text(encoding="utf-8"), e["meta"]["code_path"]
    return None, ""


def _no_revision(error: str) -> str:
    raise ValueError(f"re-testing archived code, no coder attached: {error}")


def test(lab, ids: Sequence[int] | None = None, limit: int | None = None, retest: bool = False) -> dict[str, Any]:
    """Backtest and judge hypotheses: the given ids, or everything proposed but not yet judged."""
    if ids:
        rows = [lab.db.hypothesis(int(i)) for i in ids]
    else:              # an idea loaded from the published ledger was proposed elsewhere: it is re-run only when asked for by id
        rows = [r for r in lab.db.untested() if not lab.db.imported(r["id"])][:limit]
    results, skipped = [], []
    for row in rows:
        if lab.db.latest_verdict(row["id"]) and not retest:
            skipped.append({"hypothesis_id": row["id"], "reason": "already judged (use retest to judge it again; the new trials count against it)"})
            continue
        hypothesis = _as_hypothesis(row)
        if row["spec"].get("strategy") == "generated":
            from mqlab.experiments.generated import run_generated
            code, _ = _archived_code(lab.db, row["id"])
            results.append(run_generated(lab, hypothesis, code, _no_revision, attempts=1, coding_error="no archived signal code for this hypothesis"))
        else:
            results.append(workflow.run_hypothesis(lab, hypothesis))
    if results and lab._db_path is None:      # the committed ledger mirrors the lab's own database, never a scratch one
        lab.db.export_jsonl()
    tally: dict[str, int] = {}
    for r in results:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    return {"tested": len(results), "verdicts": tally, "skipped": skipped, "results": [_brief(r) for r in results]}


# ---- stage 3: promote ------------------------------------------------------------------------------------------------
def engine_check(lab, config: dict[str, Any], end: Any) -> dict[str, Any]:
    """Replay a frozen built-in rule through the NautilusTrader event engine: an order-by-order simulation that shares
    no arithmetic with the bar engine. The rule must also make money there. Skipped (and said so) for generated code,
    for funding-dependent rules (the bridge does not apply funding) and where NautilusTrader is not installed."""
    if config["kind"] != "builtin":
        return {"checked": False, "reason": "generated signal: only the bar engine evaluates it"}
    if config["needs_funding"]:
        return {"checked": False, "reason": "funding-dependent rule: the event-engine bridge does not apply funding"}
    try:
        import nautilus_trader  # noqa: F401
    except ImportError:
        return {"checked": False, "reason": "NautilusTrader is not installed"}
    try:
        # A modest account: the event engine caps order quantities, and a large account in a sub-cent coin exceeds the cap.
        res = lab.backtest(config["strategy"], config["instruments"], config["start"], end, config["interval"], config["params"], engine="nautilus",
                           capital=min(100_000.0, float(settings.get("costs", "account_size"))))
    except Exception as exc:
        return {"checked": False, "reason": f"event engine could not run it: {type(exc).__name__}: {exc}"[:240]}
    return {"checked": True, "engine": "nautilus", "sharpe": res.metrics.get("sharpe"), "total_return": res.metrics.get("total_return"),
            "agrees": (res.metrics.get("total_return") or 0.0) > 0}


def promote(lab, ids: Sequence[int] | None = None, capital: float | None = None) -> dict[str, Any]:
    """Freeze tested rules for forward testing. Without ids: every idea whose latest verdict is "promising", that has
    never been considered before, and that passes the locked holdout and the engine cross-check. With ids: those ideas
    whatever their verdict and whatever the gates say (recorded as promoted by hand, with what the gates found).
    Never an idea none of whose instruments has a live quote (`_not_forward_testable`: a source that serves history only,
    or only companies that no longer trade): given by id, that is refused (ValueError); found among the promising ones,
    it is skipped with the reason. An idea on a universe of an index's members over the years, most of which no longer
    trade, is promoted as long as some of its instruments can be quoted; the others get no weight in its forward steps."""
    from mqlab.paper import PaperBroker
    capital = float(settings.get("costs", "account_size")) if capital is None else float(capital)    # a new paper account is the account's size
    db = lab.db
    by_hand = bool(ids)
    if by_hand:
        candidates = [int(i) for i in ids]
        for hid in candidates:
            verdict = db.latest_verdict(hid)
            if verdict and db.imported_experiment(verdict.get("best_experiment_id")):
                continue                                  # refused below, with the reason
            best = db.rows("SELECT instruments FROM experiments WHERE id = ?", (verdict["best_experiment_id"],)) if verdict and verdict.get("best_experiment_id") else []
            why = _not_forward_testable(best[0]["instruments"]) if best else ""
            if why:
                raise ValueError(f"idea {hid} cannot be forward-tested: {why}; replicate it elsewhere instead")
    else:
        considered = {d["hypothesis_id"] for d in db.deployments(status=None) if d["status"] != "superseded"}
        candidates = [v["hypothesis_id"] for v in db.verdicts("promising") if v["hypothesis_id"] not in considered]
        candidates = [h for h in dict.fromkeys(candidates) if (db.latest_verdict(h) or {}).get("verdict") == "promising"]
    promoted, skipped = [], []
    for hid in candidates:
        try:
            row, verdict = db.hypothesis(hid), db.latest_verdict(hid)
            if verdict and db.imported_experiment(verdict.get("best_experiment_id")):
                raise ValueError(f"idea {hid} was loaded from the published ledger, whose export does not carry the record of its locked "
                                 "holdout (nor generated code's file), so the holdout gate cannot be checked here. Judge it on this machine "
                                 f"first (python -m mqlab test {hid} --retest), then promote that verdict")
            shut = settings.closed_to_owner(row["spec"].get("instruments", []))
            if shut and not by_hand:
                raise ValueError(f"{', '.join(shut)} is not open to the account holder (lab.toml [access] closed_venues): promote it by hand to forward-test it anyway")
            if db.deployments(status="active", hypothesis_id=hid):
                raise ValueError("already has an active forward test")
            if not verdict or not verdict.get("best_experiment_id"):
                raise ValueError("no tested parameter set to freeze (run the test stage first; an idea that never traded cannot be deployed)")
            exp = db.rows("SELECT * FROM experiments WHERE id = ?", (verdict["best_experiment_id"],))[0]
            why = _not_forward_testable(exp["instruments"])
            if why:
                raise ValueError(f"cannot be forward-tested: {why}")
            for instrument_id in exp["instruments"]:
                if not lab.instrument(instrument_id).tradable:
                    raise ValueError(f"{instrument_id} is a reference series, not something an account can hold")
            generated = exp["strategy"] == "generated"
            needs_funding = bool(row["spec"].get("has_funding")) if generated else "funding" in strategies.STRATEGIES[exp["strategy"]].needs
            config = {"kind": "generated" if generated else "builtin", "strategy": exp["strategy"], "params": exp["params"],
                      "instruments": exp["instruments"], "interval": exp["interval"], "start": _date(exp["start"]), "end": _date(exp["end"]), "needs_funding": needs_funding,
                      "gross_limit": float(exp["meta"].get("gross_target_limit") or 1.0), "risk_scale": 1.0,
                      **({"code_path": exp["meta"]["code_path"], "code_sha256": exp["meta"]["code_sha256"]} if generated else {})}
            details, test_m = verdict.get("details") or {}, exp["metrics_test"]
            ppy = float(exp["meta"].get("periods_per_year") or 252.0)
            std = float(details.get("oos_std_per_period") or (float(test_m.get("volatility") or 0.0) / math.sqrt(ppy)))
            mean = float(details["oos_mean_per_period"]) if "oos_mean_per_period" in details else float(test_m.get("sharpe_per_period") or 0.0) * std
            holdout = exp["meta"].get("holdout")
            gates = {"holdout": ({"checked": False, "reason": "judged before the locked holdout existed: re-test it (test ID --retest)"} if not holdout else
                                 {"checked": True, "periods": holdout.get("n_periods"), "sharpe": holdout.get("sharpe"), "total_return": holdout.get("total_return"),
                                  "passed": (holdout.get("n_periods") or 0) >= 20 and (holdout.get("total_return") or 0.0) > 0}),
                     "engine": engine_check(lab, config, config["end"])}
            failed = ([] if gates["holdout"].get("passed") else ["the locked holdout (" + (gates["holdout"].get("reason") or
                      f"return {gates['holdout'].get('total_return') or 0.0:+.1%} over {gates['holdout'].get('periods')} periods") + ")"]) \
                + (["the event-engine replay (it lost money there)"] if gates["engine"].get("checked") and not gates["engine"]["agrees"] else [])
            baseline = {"experiment_id": exp["id"], "verdict": verdict["verdict"], "periods_per_year": ppy, "test_periods": details.get("oos_periods") or test_m.get("n_periods"),
                        "test_sharpe": details.get("best_test_sharpe", test_m.get("sharpe")), "mean_per_period": mean, "std_per_period": std,
                        "max_drawdown": details.get("best_test_max_drawdown", test_m.get("max_drawdown")), "gates": gates}
            n_before = len(db.deployments(status=None, hypothesis_id=hid))
            account = f"idea-{hid}-{n_before + 1}"
            if failed and not by_hand:
                note = "not promoted: failed " + " and ".join(failed)
                if gates["holdout"].get("checked"):          # a real failure is final; "never checked" can be fixed by a re-test
                    db.set_deployment_status(db.add_deployment(hid, account=account, capital=0.0, config=config, baseline=baseline, note=note), "rejected")
                raise ValueError(note)
            PaperBroker(account, capital=capital, allow_short=True)       # opens the simulated account; nothing leaves this machine
            note = "; ".join(([] if verdict["verdict"] == "promising" else [f"promoted by hand: latest verdict was '{verdict['verdict']}'"])
                             + ([f"promoted by hand despite failing {' and '.join(failed)}"] if failed else []))
            did = db.add_deployment(hid, account=account, capital=capital, config=config, baseline=baseline, note=note)
            promoted.append({"deployment_id": did, "hypothesis_id": hid, "title": row["title"], "account": account, "note": note,
                             "holdout": gates["holdout"], "engine": gates["engine"]})
        except (KeyError, ValueError) as exc:
            skipped.append({"hypothesis_id": hid, "reason": str(exc)})
    if not candidates:
        skipped.append({"reason": "nothing to promote: no idea has a 'promising' verdict that has not been considered (promote one by hand with its id)"})
    if promoted:
        from mqlab import portfolio
        portfolio.allocate(lab)                     # a new member changes everyone's share of the book
    return {"promoted": promoted, "skipped": skipped, "by_hand": by_hand}


# ---- stage 4: paper --------------------------------------------------------------------------------------------------
def _completed(data, interval: str, now: pd.Timestamp):
    """Drop bars whose interval has not fully elapsed: a forming bar must never drive a trade."""
    seconds = BAR_SECONDS.get(interval)
    if seconds is None:
        return data
    return data.head(int((data.prices.index + pd.Timedelta(seconds=seconds) <= now).sum()))


def _frozen_weights(lab, config: dict[str, Any], data) -> pd.DataFrame:
    """Every row of the frozen rule's target weights on `data` (NaN = hold), before any portfolio scaling."""
    if config["kind"] == "builtin":
        ctx: dict[str, Any] = {"periods_per_year": data.periods_per_year, "interval": data.interval}
        if data.funding is not None:
            ctx["funding"] = data.funding
        return strategies.run(config["strategy"], data.prices, ctx, **config["params"]).reindex(columns=data.prices.columns)
    from mqlab.experiments.generated import sandbox
    from mqlab.experiments.signal_contract import cap_weights
    source = generated_code_file(config["code_path"]).read_text(encoding="utf-8")
    trials = [t for t in sandbox(source, data, len(data.prices)) if t["params"] == config["params"]]
    if not trials:
        raise ValueError("the archived signal no longer offers the frozen parameter set")
    if "error" in trials[0]:
        raise ValueError(f"signal failed on current data: {trials[0]['error']}")
    return pd.DataFrame(cap_weights(trials[0]["weights"], config["gross_limit"]), index=data.prices.index, columns=data.prices.columns)


def target_weights(lab, config: dict[str, Any], data) -> pd.Series:
    """The frozen rule's target on the last completed bar, scaled by its share of the book (`risk_scale`)."""
    return _frozen_weights(lab, config, data).iloc[-1] * float(config.get("risk_scale", 1.0))


def frozen_backtest(lab, config: dict[str, Any]) -> pd.Series:
    """Net returns of a frozen rule over the sample it was judged on, minus the locked holdout (what sizing may use)."""
    generated = config["kind"] == "generated"
    data = lab.backtest_inputs(config["instruments"], config["start"], config.get("end"), config["interval"], needs_funding=config["needs_funding"], features=generated)
    res = data.run(_frozen_weights(lab, config, data), config["strategy"], config["params"], gross_target_limit=config["gross_limit"] if generated else None)
    r = res.returns.iloc[1:]
    return r.iloc[:workflow.sample_plan(len(r), workflow.DEFAULT_THRESHOLDS)[1]]


def _one_stepper():
    """Yields True to the one process allowed to step the paper accounts, False to any other. The scheduled step and a
    research run both step; two at once would each read an account, each trade it, and one would overwrite the other."""
    return _one_at_a_time(Path(os.environ.get("MQLAB_PAPER_DIR") or data_dir() / "paper") / "step.lock")


@contextlib.contextmanager
def _one_at_a_time(path: Path):
    """Yields True to the one process that holds the lock file at `path`, False to any other. The lock is the operating
    system's, so it is released even if the holder is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        yield False
        return
    try:
        yield True
    finally:
        handle.close()


def _waiting_for_market(instruments: Sequence[str]) -> str:
    """Why a forward step must wait, or "". A market that closes has a real price to fill at only while it is open:
    outside the session the adapter can offer nothing but the last bar's close, and filling there repeats the backtest's
    own assumption instead of testing it. So the step waits for a live two-sided quote on every instrument."""
    for instrument_id in _quote_sample(instruments):
        adapter_id, symbol = adapters.split_id(instrument_id)
        a = adapters.get(adapter_id)
        if a.session_hours >= 24:
            continue
        if a.live_quote(symbol).get("source") != "book":
            return f"waiting for the market to open: {instrument_id} has no live two-sided quote, only its last bar's close"
    return ""


def _newest_completed_bar(instruments: Sequence[str], interval: str, now: pd.Timestamp, sample: int = 3) -> pd.Timestamp | None:
    """The newest completed bar among the first `sample` instruments of the quote sample, from one short request each, or
    None when that cannot be told (instruments from more than one source, whose calendars differ; a request failed;
    no bars). After a bar is handled the scheduled step runs every few minutes, and on the day after a weekend or a
    holiday no new daily bar completes for a whole session: without this each of those steps downloaded the full
    history of every instrument (hundreds, for a wide universe) only to find the bar it had already handled. A book of
    ten instruments or fewer costs no more to download whole, so it is not looked up."""
    if len(instruments) <= 10 or len({str(i).partition(":")[0] for i in instruments}) != 1:
        return None
    seconds = BAR_SECONDS.get(interval)
    if not seconds:
        return None
    newest = None
    try:
        for instrument_id in _quote_sample(instruments)[:sample]:
            adapter_id, symbol = adapters.split_id(instrument_id)
            bars = adapters.get(adapter_id).fetch(symbol, adapters.base.DataKind.BARS, now - pd.Timedelta(seconds=max(40 * seconds, 6 * 86400)), None, interval)
            done = bars.index[bars.index + pd.Timedelta(seconds=seconds) <= now]
            if len(done):
                newest = done[-1] if newest is None else max(newest, done[-1])
    except Exception:                   # the full download decides
        return None
    return newest


def paper(lab, ids: Sequence[int] | None = None) -> dict[str, Any]:
    """One forward step for every active deployment (or those of the given hypothesis ids), then the risk rules.
    Safe to call at any time: a deployment acts once per completed bar and does nothing until the next bar is complete;
    a deployment in a market that is closed waits for it to open; and only one process steps at a time."""
    with _one_stepper() as mine:
        if mine:
            return _paper(lab, ids)
    return {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "active_deployments": 0, "acted": 0, "steps": [], "stopped_by_risk_rules": [],
            "skipped": "another forward step is running on this machine; this one did nothing"}


def _paper(lab, ids: Sequence[int] | None = None) -> dict[str, Any]:
    from mqlab import portfolio
    from mqlab.paper import PaperBroker
    now, steps = pd.Timestamp.now(tz="UTC"), []
    wanted = {int(i) for i in ids} if ids else None
    fetched: dict[tuple, Any] = {}                    # forward tests on the same instruments share one download per pass
    for d in lab.db.deployments("active"):
        if wanted is not None and d["hypothesis_id"] not in wanted:
            continue
        cfg, step = d["config"], {"deployment_id": d["id"], "hypothesis_id": d["hypothesis_id"], "title": d["title"], "account": d["account"]}
        try:
            generated = cfg["kind"] == "generated"
            broker = PaperBroker(d["account"], capital=d["capital"], allow_short=True)
            handled, seconds = broker.state["last_bar"].get(f"deployment-{d['id']}"), BAR_SECONDS.get(cfg["interval"])
            # A bar is stamped at its start, so the one after `handled` is complete two intervals after that stamp.
            # Before then there is nothing new to act on, and no reason to download anything.
            if handled and seconds and pd.Timestamp(handled) + pd.Timedelta(seconds=2 * seconds) > now:
                steps.append({**step, "acted": False, "bar": handled, "reason": f"bar {handled} already handled; the next one is not complete yet"})
                continue
            shut = _backtest_only(cfg["instruments"])
            if shut:
                steps.append({**step, "acted": False, "bar": handled, "reason": f"cannot step: {', '.join(shut)} serves history only (no live quotes)"})
                continue
            why = _not_forward_testable(cfg["instruments"])
            if why:
                steps.append({**step, "acted": False, "bar": handled, "reason": f"cannot step: {why}"})
                continue
            waiting = _waiting_for_market(cfg["instruments"])
            if waiting:
                steps.append({**step, "acted": False, "bar": handled, "waiting": True, "reason": waiting})
                continue
            key = (tuple(cfg["instruments"]), cfg["start"], cfg["interval"], cfg["needs_funding"], generated)
            if key not in fetched and handled and seconds:
                newest = _newest_completed_bar(cfg["instruments"], cfg["interval"], now)
                if newest is not None and newest <= pd.Timestamp(handled):
                    # The whole history (hundreds of instruments for a wide universe) would be downloaded only to find the same bar.
                    steps.append({**step, "acted": False, "bar": handled, "reason": f"bar {handled} already handled; no newer completed bar yet "
                                                                                     f"(newest {newest.isoformat()}, looked up on a sample)"})
                    continue
            if key not in fetched:
                fetched[key] = _completed(lab.backtest_inputs(cfg["instruments"], cfg["start"], None, cfg["interval"], needs_funding=cfg["needs_funding"],
                                                              refresh=True, features=generated), cfg["interval"], now)
            data = fetched[key]
            if len(data.prices) < 3:
                raise ValueError("not enough completed bars")
            bar = data.prices.index[-1].isoformat()
            if handled == bar:                                                      # the market was closed: no new bar after all
                steps.append({**step, "acted": False, "bar": bar, "reason": f"bar {bar} already handled"})
                continue
            weights = target_weights(lab, cfg, data)
            weights[data.prices.iloc[-1].isna().reindex(weights.index, fill_value=False)] = 0.0     # no price on the bar (delisted): nothing to hold or trade
            dead = set(weights.index) - set(_still_trading(list(weights.index)))
            if dead:
                weights[weights.index.isin(dead)] = 0.0                            # no live quote any more: nothing to fill on
            # Only what is or was held is sent to the account: a target of zero (or a hold) on an instrument the account does
            # not hold trades nothing, and every instrument sent costs a live quote (a universe of hundreds, every step).
            held = broker.state["positions"]
            sent = {k: float(v) for k, v in weights.items() if k in held or (v == v and float(v) != 0.0)}
            res = broker.step_to(f"deployment-{d['id']}", bar, sent, note=f"idea {d['hypothesis_id']} @ {bar}")
            step.update(acted=res["acted"], bar=bar)
            if res["acted"]:
                st, carry = res["status"], res["carry"]
                notes = list(carry["notes"])
                if res["unreached"]:
                    notes.append("targets not reached (lot size or liquidity at this capital): " + ", ".join(sorted(res["unreached"])))
                lab.db.add_paper_mark(d["id"], bar=bar, equity=st["equity"], cash=st["cash"], positions={k: v["quantity"] for k, v in st["positions"].items()},
                                      n_fills=len(res["fills"]), fees=sum(f["fee"] for f in res["fills"]), carry=carry["borrow"] + carry["funding"],
                                      note="; ".join(notes))
                step.update(equity=st["equity"], target_weights=res["target_weights"], n_fills=len(res["fills"]), risk_scale=cfg.get("risk_scale", 1.0), notes=notes)
            else:
                step["reason"] = res["reason"]
        except Exception as exc:      # one deployment failing must not stop the others; the failure is reported
            step.update(acted=False, error=f"{type(exc).__name__}: {exc}"[:400])
        steps.append(step)
    risk = portfolio.risk_check(lab) if steps else {"stopped": [], "within_limits": []}
    return {"ts": now.isoformat(), "active_deployments": len(steps), "acted": sum(1 for s in steps if s.get("acted")), "steps": steps,
            "stopped_by_risk_rules": risk["stopped"]}


def stop(lab, deployment_id: int, note: str = "stopped by hand", flatten: bool = True) -> dict[str, Any]:
    """End a forward test and close its simulated positions at the live quotes. The account file and its marks are kept."""
    from mqlab.paper import PaperBroker
    rows = [d for d in lab.db.deployments(status=None) if d["id"] == int(deployment_id)]
    if not rows:
        raise KeyError(f"no deployment {deployment_id}")
    d, out = rows[0], {"deployment_id": int(deployment_id), "status": "stopped"}
    if flatten and d["status"] == "active":
        try:
            broker = PaperBroker(d["account"], capital=d["capital"], allow_short=True)
            out["closing_fills"] = len(broker.rebalance({}, note=f"flatten: {note}")) if broker.state["positions"] else 0
            out["final_equity"] = broker.status()["equity"]
        except Exception as exc:
            out["flatten_error"] = f"{type(exc).__name__}: {exc}"[:300]
    lab.db.set_deployment_status(int(deployment_id), "stopped", note)
    return out


# ---- stage 5: review and status --------------------------------------------------------------------------------------
#: A forward test is looked at by every scheduled step, so a fixed threshold read each time would be crossed by luck sooner or
#: later (optional stopping). "working" can be declared only at these pre-set looks, counted in days from the deployment's
#: creation to a mark, and the one-sided 5 % level is split across them (Bonferroni over three looks). Stopping for
#: failure is not limited this way: stopping early on bad news creates no false "working".
FORWARD_CHECKPOINT_DAYS = (182, 365, 730)


def _z_one_sided(level: float) -> float:
    """z such that 1 - Phi(z) = level."""
    from statistics import NormalDist
    return float(NormalDist().inv_cdf(1.0 - level))


FORWARD_NEEDED_T = _z_one_sided(0.05 / len(FORWARD_CHECKPOINT_DAYS))


def _next_checkpoint(deployment: dict[str, Any], after_days: float) -> str:
    start = pd.Timestamp(deployment["created_at"])
    nxt = next((c for c in FORWARD_CHECKPOINT_DAYS if c > after_days), None)
    return "none left (the last checkpoint has been read)" if nxt is None else f"day {nxt}, {(start + pd.Timedelta(days=nxt)).strftime('%Y-%m-%d')}"


def _checkpoint_look(deployment: dict[str, Any], marks: list[dict[str, Any]], returns: np.ndarray) -> dict[str, Any] | None:
    """The most recent checkpoint the forward test has reached, read once: on the marks up to and including the first mark
    at or after that many days from the deployment's creation (later marks are not part of that look, however many arrive).
    None before the first checkpoint. The look's verdict stands until the next checkpoint is reached."""
    start = pd.Timestamp(deployment["created_at"])
    ages = [(pd.Timestamp(m["ts"]) - start).total_seconds() / 86400 for m in marks]
    look = None
    for c in FORWARD_CHECKPOINT_DAYS:
        k = next((i for i, a in enumerate(ages) if a >= c), None)
        if k is None:
            break
        r = returns[:k + 1]
        std = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        t = float(r.mean()) / std * math.sqrt(len(r)) if std > 0 else 0.0
        look = {"days": c, "n": len(r), "t": t, "passed": t >= FORWARD_NEEDED_T}
    return look


def review(lab, deployment: dict[str, Any]) -> dict[str, Any]:
    """Compare a forward test with the out-of-sample backtest it was promoted on."""
    marks, base = lab.db.paper_marks(deployment["id"]), deployment["baseline"]
    equity = np.array([deployment["capital"]] + [m["equity"] for m in marks], dtype=float)
    returns = equity[1:] / equity[:-1] - 1.0
    n = len(returns)
    out: dict[str, Any] = {"deployment_id": deployment["id"], "hypothesis_id": deployment["hypothesis_id"], "title": deployment["title"],
                           "status": deployment["status"], "account": deployment["account"], "marks": n,
                           "first_bar": marks[0]["bar"] if marks else None, "last_bar": marks[-1]["bar"] if marks else None,
                           "equity": float(equity[-1]), "forward_return": float(equity[-1] / equity[0] - 1.0),
                           "fees": float(sum(m["fees"] for m in marks)), "carry": float(sum(m["carry"] for m in marks)),
                           "risk_scale": (deployment.get("config") or {}).get("risk_scale", 1.0),
                           "backtest_test_sharpe": base.get("test_sharpe"), "note": deployment["note"]}
    out["forward_drawdown"] = float((equity / np.maximum.accumulate(equity) - 1.0).min())
    if marks:
        out["days_live"] = round((pd.Timestamp(marks[-1]["ts"]) - pd.Timestamp(marks[0]["ts"])).total_seconds() / 86400, 2)
    min_marks = int(settings.get("forward", "min_marks"))
    if n < min_marks:
        out.update(state="too_early", reason=f"{n} forward marks; a comparison with the backtest needs {min_marks}")
        return out
    mean, std, ppy = float(returns.mean()), float(returns.std(ddof=1)), float(base.get("periods_per_year") or 252.0)
    out["forward_sharpe"] = mean / std * math.sqrt(ppy) if std > 0 else None
    out["forward_t_stat"] = mean / std * math.sqrt(n) if std > 0 else None        # how many standard errors the live mean return is from zero
    scale = float(out["risk_scale"] or 1.0)                    # the backtest was run at full size; the account trades a share of it
    base_std = float(base.get("std_per_period") or 0.0) * scale
    if base_std <= 0:
        out.update(state="tracking", reason="the backtest has no return variance to compare against")
        return out
    z = (mean - float(base.get("mean_per_period") or 0.0) * scale) / (base_std / math.sqrt(n))
    out["z_vs_backtest"] = z
    if z < -2.0:
        out.update(state="underperforming", reason=f"forward mean return is {abs(z):.1f} standard errors below the out-of-sample backtest mean")
    elif (look := _checkpoint_look(deployment, marks, returns)) and look["passed"]:
        out.update(state="working", checkpoint_days=look["days"], checkpoint_t_stat=look["t"], checkpoint_needed_t=FORWARD_NEEDED_T,
                   reason=f"forward returns were positive at {look['t']:.1f} standard errors over {look['n']} marks at the {look['days']}-day checkpoint "
                          f"(needed {FORWARD_NEEDED_T:.2f}), in line with the backtest (z = {z:+.1f}); next look: {_next_checkpoint(deployment, look['days'])}")
    elif (out["forward_t_stat"] or 0.0) >= 2.0 and look is None:
        out.update(state="too_early", reason=f"forward t-statistic is {out['forward_t_stat']:+.1f} but a forward test can be called working only at its "
                                             f"checkpoints ({', '.join(str(c) for c in FORWARD_CHECKPOINT_DAYS)} days after it started); "
                                             f"first look: {_next_checkpoint(deployment, 0)}")
    else:
        out.update(state="tracking", reason=f"forward mean return is within 2 standard errors of the backtest (z = {z:+.1f}); "
                                            f"not yet distinguishable from zero on its own (t = {out['forward_t_stat'] or 0.0:+.1f})")
    return out


def cost_check(lab) -> list[dict[str, Any]]:
    """Measured against assumed: the half-spread seen in the live order-book quotes the paper accounts filled on,
    next to the half-spread each venue's cost model charges in backtests. A model that is too kind flatters every
    backtest on that instrument."""
    from mqlab.paper import PaperBroker
    seen: dict[str, list[float]] = {}
    for d in lab.db.deployments(status=None):
        if d["status"] == "rejected":
            continue
        for fill in PaperBroker(d["account"], capital=d["capital"], allow_short=True).state["fills"]:
            q = fill.get("quote") or {}
            if q.get("source") == "book" and q.get("bid") and q.get("ask"):
                seen.setdefault(fill["instrument"], []).append((q["ask"] - q["bid"]) / (q["ask"] + q["bid"]) * 1e4)
    rows = []
    for instrument_id, values in sorted(seen.items()):
        adapter_id, symbol = adapters.split_id(instrument_id)
        a = adapters.get(adapter_id)
        modelled = float(a.cost_model(a.instrument(symbol)).half_spread_bps)
        measured = float(np.median(values))
        rows.append({"instrument": instrument_id, "fills": len(values), "measured_half_spread_bps": measured, "modelled_half_spread_bps": modelled,
                     "model_is_optimistic": measured > 1.5 * modelled + 0.5})
    return rows


def costs(lab) -> dict[str, Any]:
    """What one trade is charged on every instrument open for research: the venue named in lab.toml, and each part of
    the cost in basis points of the trade (1 bp = 0.01 %) for an order as large as the whole account. Market impact
    from the square-root formula is left out; it is small at the sizes this is meant for."""
    cfg = settings.load()["costs"]
    size = float(cfg["account_size"])
    open_, _ = research_universes(lab)
    rows: dict[str, dict[str, Any]] = {}
    for u in open_.values():
        for instrument_id in _quote_sample(u["instruments"]):       # a universe of hundreds is shown by a sample of twelve
            if instrument_id in rows:
                continue
            adapter_id, symbol = adapters.split_id(instrument_id)
            a = adapters.get(adapter_id)
            model = a.cost_model(a.instrument(symbol))
            row: dict[str, Any] = {"half_spread_bps": round(model.half_spread_bps, 3), "slippage_bps": round(model.slippage_bps, 3)}
            try:
                quote = a.live_quote(symbol)
                price = (quote["bid"] + quote["ask"]) / 2.0
                row["fee_bps"] = round(model.fee(price, size / price) / size * 1e4, 3)
                row["per_side_bps"] = round(row["fee_bps"] + model.half_spread_bps + model.slippage_bps, 3)
                row["round_trip_usd"] = round(2 * row["per_side_bps"] / 1e4 * size, 2)
            except Exception as exc:      # no live price: the per-share part of the fee cannot be converted
                row["fee_bps"] = None
                row["note"] = f"no live price ({type(exc).__name__}): fee not converted"
            if model.has_funding:
                row["plus"] = "funding, at the venue's real rate, while a position is held"
            rows[instrument_id] = row
    return {"settings": cfg, "order_size_usd": size, "per_trade": rows}


def status(lab) -> dict[str, Any]:
    """The funnel: how many ideas are at each stage, how each forward test is doing, and the book as a whole."""
    from mqlab import portfolio
    db = lab.db
    latest: dict[int, str] = {}
    for v in db.verdicts():
        latest[v["hypothesis_id"]] = v["verdict"]
    by_source: dict[str, dict[str, int]] = {}
    for h in db.hypotheses():
        bucket = by_source.setdefault(h["source"], {})
        key = latest.get(h["id"], "untested")
        bucket[key] = bucket.get(key, 0) + 1
    verdicts: dict[str, int] = {}
    for v in latest.values():
        verdicts[v] = verdicts.get(v, 0) + 1
    rows = db.deployments(status=None)
    reviews = [{**review(lab, d), "latest_verdict": latest.get(d["hypothesis_id"])} for d in rows if d["status"] in ("active", "stopped")]
    state = db.ledger_state()
    return {"ideas": len(db.hypotheses()), "untested": len(db.untested()), "verdicts": verdicts, "by_source": by_source,
            **({"ledger": db_ledger_line(state)} if state["state"] in ("empty", "seeded") else {}),
            "forward_tests": {"active": sum(1 for r in reviews if r["status"] == "active"), "stopped": sum(1 for r in reviews if r["status"] != "active"),
                              "deployments": reviews},
            "rejected_at_promotion": [{"hypothesis_id": d["hypothesis_id"], "title": d["title"], "reason": d["note"]} for d in rows if d["status"] == "rejected"],
            "book": portfolio.book(lab), "cost_check": cost_check(lab)}


def monitor(lab) -> dict[str, Any]:
    """The forward tests over time, written where they can be opened at any moment: `data/monitor/forward_tests.md`
    (one row per test) and `data/monitor/equity.csv` (every mark of every test). Rewritten on every scheduled step."""
    from mqlab import portfolio
    folder = data_dir() / "monitor"
    folder.mkdir(parents=True, exist_ok=True)
    rows, marks = [], []
    for d in lab.db.deployments(status=None):
        if d["status"] not in ("active", "stopped"):
            continue
        r = review(lab, d)
        rows.append(r)
        marks.extend({"deployment_id": d["id"], "hypothesis_id": d["hypothesis_id"], "bar": m["bar"], "marked_at": m["ts"], "equity": m["equity"],
                      "fees": m["fees"], "carry": m["carry"], "fills": m["n_fills"]} for m in lab.db.paper_marks(d["id"]))
    pd.DataFrame(marks).to_csv(folder / "equity.csv", index=False)
    fmt = lambda v, spec: "" if v is None else format(v, spec)  # noqa: E731
    lines = ["# Forward tests", "", f"Updated {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}. Simulated fills on live quotes; no real orders.",
             "", "| Test | Idea | State | Marks | Days live | Return | Drawdown | Forward Sharpe | t-stat | z vs backtest | Fees | Why |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['deployment_id']} | {r['hypothesis_id']}: {r['title'][:60]} | {r['status'] if r['status'] != 'active' else r['state']} | {r['marks']} | "
                     f"{fmt(r.get('days_live'), '.1f')} | {r['forward_return']:+.2%} | {r.get('forward_drawdown', 0.0):.2%} | {fmt(r.get('forward_sharpe'), '.2f')} | "
                     f"{fmt(r.get('forward_t_stat'), '+.1f')} | {fmt(r.get('z_vs_backtest'), '+.1f')} | {r['fees']:.0f} | {(r.get('note') or r.get('reason') or '')[:110]} |")
    book = portfolio.book(lab)
    if book.get("deployments"):
        lines += ["", f"Book: {book['deployments']} tests, capital {book['capital']:,.0f}, equity {book['equity']:,.0f} ({book['return']:+.2%}), "
                      f"drawdown {book['drawdown']:.2%}."]
    lines += ["", "States: `too_early` (fewer marks than lab.toml's min_marks), `tracking` (in line with the backtest, not yet distinguishable from zero), "
                  "`working` (positive at the 182, 365 or 730-day checkpoint after the test began, at 2.13 standard errors: the 5 % level split over three looks; never declared between checkpoints), `underperforming` (2 standard errors below the backtest: stopped by the risk rules)."]
    (folder / "forward_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:                                        # keep the idea browser (python -m mqlab app) current; it must never break monitoring
        from mqlab import ideas_app
        ideas_app.build(lab)
    except Exception:
        pass
    return {"report": str(folder / "forward_tests.md"), "equity_history": str(folder / "equity.csv"), "tests": len(rows),
            "states": {s: sum(1 for r in rows if (r["state"] if r["status"] == "active" else r["status"]) == s)
                       for s in sorted({(r["state"] if r["status"] == "active" else r["status"]) for r in rows})}}


def read_ideas(path: str | os.PathLike) -> list[dict[str, Any]]:
    """The ideas in a file for `submit`. A `.json` file holds one idea or a list of them (title, reason, universe,
    instruments, code). A `.py` file is one idea: the signal file itself, with its title, reason, universe and
    instruments in a top-level `IDEA = {...}` dict literal (see examples/my_first_idea.py). The .py file is read as
    text and its IDEA parsed as a literal: nothing in it is executed here (the code runs only in the sandbox)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no such file: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() != ".py":
        try:
            ideas = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} is not valid JSON ({exc}); give a .json idea file or a .py signal file with an IDEA dict") from None
        ideas = ideas if isinstance(ideas, list) else [ideas]
        if not all(isinstance(i, dict) for i in ideas):
            raise ValueError(f"{path.name} must hold one idea object or a list of them")
        return ideas
    try:
        tree = ast.parse(text, filename=path.name)
    except SyntaxError as exc:
        raise ValueError(f"{path.name} does not parse as Python: line {exc.lineno}: {exc.msg}") from None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "IDEA" for t in node.targets):
            try:
                idea = ast.literal_eval(node.value)
            except ValueError:
                raise ValueError(f"{path.name}: IDEA must be a plain dict literal (strings and lists only, nothing computed)") from None
            if not isinstance(idea, dict):
                raise ValueError(f"{path.name}: IDEA must be a dict")
            return [{**idea, "code": text}]
    raise ValueError(f'{path.name} has no top-level IDEA = {{"title": ..., "reason": ..., "universe": ..., "instruments": ...}}: '
                     "see examples/my_first_idea.py")


def submit(lab, ideas: list[dict[str, Any]], source: str = "pilot", llm: str | None = None, use_llm: bool = True) -> dict[str, Any]:
    """Run ideas written outside the lab's own proposers (by a person, or by whoever is piloting) through exactly the
    same gates: universe open for research, novelty, sandbox, look-ahead check, judge. Each idea is a dict with
    title, reason, universe, instruments and code (a signal file obeying the contract).

    The code always runs in the Docker sandbox, whoever wrote it: the lab cannot tell a person's file from a model's.
    Without Docker nothing is judged or recorded (RuntimeError, said before anything else is done). The novelty check
    compares the wording with every earlier idea; a model, when one is configured and `use_llm` is true, also judges
    whether the mechanism repeats one. With no model that second check is skipped, and the result says so."""
    from mqlab import llm as llm_module
    from mqlab.experiments import proposers
    from mqlab.experiments.generated import run_generated
    sandbox_or_fail("submit")
    model = None
    if use_llm and settings.get("research", "novelty_llm_check"):
        try:
            model = llm or llm_module.default_spec()
        except llm_module.LLMError:
            model = None
    novelty_note = (f"wording compared with every earlier idea; mechanism checked by the model {model}" if model else
                    "wording compared with every earlier idea; the model check of the mechanism was skipped ("
                    + ("--no-llm" if not use_llm else "novelty_llm_check is off in lab.toml" if not settings.get("research", "novelty_llm_check")
                       else "no model configured: set MQLAB_LLM or pass --llm to add it") + ")")
    ask = (lambda system, prompt: llm_module.complete_json(prompt, system, model)) if model else None
    available = workflow.available_universes()
    results: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    open_: dict[str, dict[str, Any]] = {}
    for idea in ideas:
        title = str(idea.get("title"))[:100]
        key = idea.get("universe")
        try:
            if not isinstance(key, str) or key not in available:
                raise ValueError(f"universe must be one of the universes available here ({len(available)}; `python -m mqlab universes` "
                                 f"lists which are open), not {key!r}")
            if key not in open_:                                 # only the universe the idea names is probed (remembered 12 hours)
                found, left_out = research_universes(lab, universe=key)
                if not found:
                    raise ValueError(f"universe {key} is not open for research here: " + (left_out[0]["reason"] if left_out else "unknown reason"))
                open_.update(found)
            used = proposers.used_titles(lab.db)
            proposal = proposers.check_novelty(lab.db, proposers.check_proposal(idea, open_, used), open_, ask)
            code = proposers.extract_code(idea)
        except (ValueError, llm_module.LLMError) as exc:
            refused.append({"title": title, "reason": str(exc)[:400]})
            continue
        hypothesis = proposers.to_hypothesis(proposal, open_, source)
        results.append(run_generated(lab, hypothesis, code, _no_revision, attempts=1))
    if results and lab._db_path is None:
        lab.db.export_jsonl()
    return {"judged": len(results), "refused": refused, "novelty_check": novelty_note, "results": [_brief(r) for r in results]}


def daily(lab, force: bool = False) -> dict[str, Any]:
    """The scheduled research run (see `_daily`), one at a time: a run still going when the next hourly call arrives,
    or one started by hand, is left to finish and the new call does nothing."""
    with _one_at_a_time(data_dir() / "research" / "run.lock") as mine:
        if not mine:
            return {"ok": True, "ran": False, "reason": "another research run is still going; it is left to finish and this call does nothing"}
        result = _daily(lab, force)
        result["ledger_mirror"] = _mirror_ledger()
        return result


def _mirror_ledger() -> dict[str, Any]:
    """Copy the findings ledger to the hosted mirror, when one is named in .env (see mqlab/ledger_sync.py). The local
    file stays the original and a failed copy never fails the run: the next run sends what this one could not. Skipped
    in tests and offline runs, so a test's temporary ledger can never be sent over the real mirror."""
    if os.environ.get("MQLAB_OFFLINE") or os.environ.get("PYTEST_CURRENT_TEST"):
        return {"skipped": "offline"}
    try:
        from mqlab import ledger_sync
        return ledger_sync.sync_quietly()
    except Exception as exc:    # the mirror is a convenience; nothing about it may stop research
        return {"ok": False, "error": type(exc).__name__}


#: A scheduled run stops trying further models once it has been going this long. Models that answer the probe and
#: then fail slowly (overloaded, timing out) can each take half an hour to give up; on 2026-12-04 one run spent two and
#: a quarter hours going down the list with nothing judged, and no other run can start while one is going.
RUN_BUDGET_MINUTES = 60.0


#: What OpenCode's free models answer once the day's free allowance is gone and the account would be charged instead.
#: The owner's balance is empty and must stay so: such an answer is a refusal, and the model is left alone until the next UTC day.
BILLING_TEXT = "billed from your balance"


def _used_up_today(state: dict[str, Any], today: str) -> dict[str, str]:
    """{model: 'HH:MM'} of the models that said, today (UTC), that their free allowance is used up. A new day starts empty."""
    memory = state.get("allowance_used_up") or {}
    return dict(memory.get("models") or {}) if memory.get("day") == today else {}


def _note_if_billing(used_up: dict[str, str], spec: str, text: str) -> None:
    if BILLING_TEXT in (text or "").lower():
        used_up[spec] = pd.Timestamp.now(tz="UTC").strftime("%H:%M")


def _daily(lab, force: bool = False) -> dict[str, Any]:
    """The scheduled research run, made to be called every hour. Each call that finds room under today's limit
    (`max_ideas_per_day` in lab.toml, counted in UTC days) tries the free models in lab.toml in order and runs the whole
    pipeline for `ideas_per_run` ideas with the first that answers. If none answers (an allowance is used up, a service
    is down, Docker is not running) it reports failure and the next hourly call tries again; that is what keeps the lab
    inside the free allowances without knowing what they are. State is kept in data/research/daily.json."""
    from mqlab import llm as llm_module
    cfg = settings.load()["research"]
    folder = data_dir() / "research"
    folder.mkdir(parents=True, exist_ok=True)
    state_path, today = folder / "daily.json", pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    same_day = state.get("day", state.get("last_success")) == today
    judged_today = int(state.get("judged_today", state.get("judged", 0))) if same_day else 0
    runs_today = int(state.get("runs_today", 1 if state.get("last_success") == today else 0)) if same_day else 0
    per_run, limit = int(cfg["ideas_per_run"]), int(cfg["max_ideas_per_day"])
    if judged_today >= limit and not force:
        return {"ok": True, "ran": False, "judged_today": judged_today, "runs_today": runs_today,
                "reason": f"today's limit is reached: {judged_today} ideas judged in {runs_today} run(s), limit {limit} (max_ideas_per_day in lab.toml); "
                          f"the last run finished at {state.get('finished_at')}"}
    asked = per_run if force else max(1, min(per_run, limit - judged_today))
    attempts = []
    try:                                           # generated code only runs in the sandbox: without it no model's idea can be judged,
        from mqlab.experiments.generated import ensure_image          # so do not spend any model's free allowance finding that out
        ensure_image()
    except Exception as exc:
        state.update(last_failure=pd.Timestamp.now(tz="UTC").isoformat(), last_failure_attempts=[{"sandbox": f"{type(exc).__name__}: {exc}"[:240]}])
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return {"ok": False, "ran": False, "reason": f"the code sandbox is not available ({exc}); is Docker Desktop running? No model was called. "
                                                      "The next hourly call will try again", "attempts": []}
    started, tried = time.monotonic(), 0
    used_up = _used_up_today(state, today)               # models that said today that their free allowance is gone: never billed
    for spec in cfg["free_models"]:
        if spec in used_up:
            attempts.append({"llm": spec, "skipped": f"free allowance used up today (said so at {used_up[spec]} UTC); it is asked again tomorrow"})
            continue
        if tried and (time.monotonic() - started) / 60.0 >= RUN_BUDGET_MINUTES:
            attempts.append({"llm": spec, "error": f"not tried: the run had already spent {RUN_BUDGET_MINUTES:g} minutes on the models before it"})
            break
        tried += 1
        probe = llm_module.describe(spec)
        if not probe["ok"]:
            attempts.append({"llm": spec, "error": probe["error"][:240]})
            _note_if_billing(used_up, spec, probe["error"])
            continue
        try:
            out = run(lab, "code", asked, llm=spec)
        except Exception as exc:
            attempts.append({"llm": spec, "error": f"{type(exc).__name__}: {exc}"[:240]})
            _note_if_billing(used_up, spec, str(exc))
            continue
        judged = len(out["ideate"].get("results", []))
        if judged == 0:                        # the model answered the probe but produced nothing usable: try the next one
            notes = "; ".join(out["ideate"].get("notes", []))
            attempts.append({"llm": spec, "error": "no idea was judged: " + notes[:240]})
            _note_if_billing(used_up, spec, notes)
            continue
        verdicts = [r["verdict"] for r in out["ideate"]["results"]]
        state = {"day": today, "last_success": today, "finished_at": pd.Timestamp.now(tz="UTC").isoformat(), "llm": spec, "judged": judged,
                 "judged_today": judged_today + judged, "runs_today": runs_today + 1, "limit_today": limit,
                 "verdicts": verdicts, "verdicts_today": (state.get("verdicts_today", []) if same_day else []) + verdicts,
                 "promoted": [p["hypothesis_id"] for p in out["promote"]["promoted"]],
                 "asked_for": asked, "notes": out["ideate"].get("notes", [])}     # the notes say why a round produced no idea
        if used_up:
            state["allowance_used_up"] = {"day": today, "models": used_up}
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return {"ok": True, "ran": True, **state, "earlier_attempts": attempts, "results": out["ideate"]["results"]}
    state.update(last_failure=pd.Timestamp.now(tz="UTC").isoformat(), last_failure_attempts=attempts)
    if used_up:
        state["allowance_used_up"] = {"day": today, "models": used_up}
    state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return {"ok": False, "ran": False, "judged_today": judged_today, "runs_today": runs_today,
            "reason": "no free model produced a judged idea; the next hourly call will try again", "attempts": attempts}


# ---- recording what venues do not keep ---------------------------------------------------------------------------------
def record(lab) -> dict[str, Any]:
    """Save data that exists only in the present: the hourly funding rate of Coinbase's US perpetuals, which the venue
    shows but keeps no public history of. Next to each contract's record is Hyperliquid's average funding over the
    same hours, the offshore rate the three promising carry ideas were tested on, so the two can be compared as the
    record grows."""
    a = adapters.get("coinbase_perp")
    out = a.record_funding()
    for symbol, twin in (("BIP", "BTC"), ("ETP", "ETH")):
        row = out.get(symbol) or {}
        if row.get("hours", 0) >= 2:
            try:
                mine = a.fetch(symbol, adapters.base.DataKind.FUNDING, None, pd.Timestamp.now(tz="UTC"), "native")["rate"]
                theirs = adapters.get("hyperliquid").fetch(twin, adapters.base.DataKind.FUNDING, mine.index[0], mine.index[-1] + pd.Timedelta(hours=1), "native")["rate"]
                theirs.index = theirs.index.floor("h")
                both = pd.concat([mine.rename("coinbase"), theirs[~theirs.index.duplicated()].rename("hyperliquid")], axis=1).dropna()
                if len(both):
                    row["same_hours"] = int(len(both))
                    row["hyperliquid_average_rate_per_year_same_hours"] = float(both["hyperliquid"].mean() * 24 * 365)
                    row["coinbase_average_rate_per_year_same_hours"] = float(both["coinbase"].mean() * 24 * 365)
            except Exception as exc:
                row["comparison_error"] = f"{type(exc).__name__}: {exc}"[:160]
    return {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "coinbase_perp_funding": out}


# ---- replication -----------------------------------------------------------------------------------------------------
#: A replication passes when the frozen rule's daily returns after costs are positive at this many standard errors, both
#: as they are and after removing exposure to buy-and-hold of the same instruments. Fixed before any replication was run.
REPLICATION_T = 2.0
#: Every replication ever recorded in the ledger is one more look at the same pool of ideas, so the bar rises with their
#: number: one-sided 5 % level divided by K (Bonferroni), K = replications recorded so far + 1. REPLICATION_T is a floor,
#: so the bar is never lower than it was before this correction (at K = 1 or 2 the plain z would be 1.96 or less).
REPLICATION_ALPHA = 0.05


def replication_needed_t(earlier: int) -> float:
    """The t-statistic a replication must reach when `earlier` replications are already in the ledger (this one is
    counted too: K = earlier + 1)."""
    return max(REPLICATION_T, _z_one_sided(REPLICATION_ALPHA / (int(earlier) + 1)))


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _t_stat(returns: pd.Series) -> tuple[float, int]:
    """(mean over its standard error, number of days) of returns summed by calendar day: a rule that trades a few bars a
    day has returns that are mostly zero and not independent from bar to bar, but its days are close to independent."""
    daily = returns.groupby(returns.index.normalize()).sum()
    daily = daily[daily.index.isin(returns.index.normalize())]
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    return (float(daily.mean()) / std * math.sqrt(len(daily)) if std > 0 else 0.0), int(len(daily))


#: A replication on another universe with no dates given runs on the part of that universe's history the idea never
#: saw. If that part is shorter than this, the run is refused rather than silently put on overlapping dates.
MIN_INDEPENDENT_YEARS = 3.0
#: Calendar columns that are empty on daily bars by construction (they measure time inside a session): an idea on daily
#: bars that names them never had them either, so their absence says nothing about the new universe.
_EMPTY_ON_DAILY_BARS = ("minutes_since_open", "minutes_to_close")


def replication_universe(key: str) -> dict[str, Any]:
    """{key, kind, instruments, interval, start, end} of the universe `key` ('<adapter>/<name>'): the adapter's
    `replication_universes` first (sets kept only for running frozen rules on history, such as CRSP's), then its
    `research_universes`; `cross/<name>` is one of `workflow.CROSS_UNIVERSES`. ValueError naming what exists otherwise."""
    adapter_id, sep, name = str(key).partition("/")
    if not sep or not adapter_id or not name:
        raise ValueError(f"a universe key looks like '<adapter>/<name>' (e.g. crsp/sp500_1995), not {key!r}")
    if adapter_id == "cross":
        tables = {"research": dict(workflow.CROSS_UNIVERSES)}
    else:
        try:
            a = adapters.get(adapter_id)
        except KeyError:
            raise ValueError(f"unknown universe {key!r}: there is no adapter {adapter_id!r}") from None

        def table(attribute: str) -> dict[str, Any]:
            value = getattr(a, attribute, None) or {}
            return dict((value() if callable(value) else value) or {})
        tables = {"replication": table("replication_universes"), "research": table("research_universes")}
    for kind, table_ in tables.items():
        if name in table_:
            u = table_[name]
            members = list(u.get("instruments") or [f"{adapter_id}:{s}" for s in u.get("symbols", [])])
            if not members:
                raise ValueError(f"universe {key!r} lists no instruments")
            return {"key": key, "kind": kind, "instruments": members, "interval": u.get("interval", "1d"), "start": u.get("start"), "end": u.get("end")}
    offered = sorted({n for t in tables.values() for n in t})
    raise ValueError(f"unknown universe {key!r}: {adapter_id} offers {', '.join(offered) if offered else 'no universes'}")


def _day(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.isoformat()


def _independent_window(u: dict[str, Any], old_start: Any, old_end: Any) -> tuple[str, str, str]:
    """(start, end, which side) of the longest stretch of universe `u`'s span that lies wholly outside the sample the
    idea was developed and judged on [old_start, old_end] (an open end is today): before it or after it. ValueError
    when neither stretch is MIN_INDEPENDENT_YEARS long."""
    now = pd.Timestamp.now(tz="UTC")
    if not u.get("start"):
        raise ValueError(f"universe {u['key']} has no start date to take a window from: give --start and --end")
    first, last = _utc(u["start"]), min(_utc(u["end"]), now) if u.get("end") else now
    pieces = []
    if old_start is not None:
        pieces.append((first, min(last, _utc(old_start)), "before"))
    pieces.append((max(first, _utc(old_end) if old_end is not None else now), last, "after"))
    usable = [p for p in pieces if p[1] - p[0] >= pd.Timedelta(days=365.25 * MIN_INDEPENDENT_YEARS)]
    if not usable:
        raise ValueError(f"no stretch of at least {MIN_INDEPENDENT_YEARS:g} years of {u['key']} ({_day(first)} to {_day(last)}) lies outside the dates the "
                         f"idea was developed and judged on ({old_start} to {old_end or 'today'}), so there is nothing independent to run it on. "
                         "Give --start and --end to run it on overlapping dates anyway; it is then recorded as supporting only")
    a, b, side = max(usable, key=lambda p: p[1] - p[0])          # the first of equals: the earlier stretch
    return _day(a), _day(b), side


def _fixed_column(node: ast.Subscript) -> bool:
    """`x.iloc[..., 3]`, `x.iat[..., 3]`, `x.iloc[:, :5]` or `x.columns[0]`: a column picked by a fixed position."""
    if not isinstance(node.value, ast.Attribute):
        return False

    def fixed(n: ast.AST) -> bool:
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            n = n.operand
        if isinstance(n, ast.Constant):
            return isinstance(n.value, int) and not isinstance(n.value, bool)
        if isinstance(n, ast.Slice):
            bounds = [b for b in (n.lower, n.upper) if b is not None]
            return bool(bounds) and all(fixed(b) for b in bounds)
        return False
    if node.value.attr in ("iloc", "iat") and isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 2:
        return fixed(node.slice.elts[1])
    return node.value.attr == "columns" and fixed(node.slice)


def _string_literals(source: str) -> set[str]:
    try:
        return {n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    except SyntaxError:
        return set()


def _instruments_named(source: str, instruments: Sequence[str]) -> list[str]:
    """What in the code addresses particular instruments: a string that is one of their ids (`alpaca:AAPL@2015`), symbols
    (`AAPL@2015`) or tickers of two letters or more (`AAPL`; one letter is too often something else, such as a resample
    frequency), or a column picked by a fixed position. Empty for code that only ranks, counts and sizes `prices.columns`."""
    names: set[str] = set()
    for i in instruments:
        symbol = str(i).partition(":")[2]
        ticker = symbol.partition("@")[0]
        names |= {str(i), symbol} | ({ticker} if len(ticker) >= 2 else set())
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ["(the code does not parse)"]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
            found.append(repr(node.value))
        elif isinstance(node, ast.Subscript) and _fixed_column(node):
            found.append(f"a column by fixed position on line {node.lineno}")
    return list(dict.fromkeys(found))


def _not_generic(row: dict[str, Any], exp: dict[str, Any]) -> str:
    """"" when the idea's frozen rule can run on a universe of another size, otherwise why not. Only generated signal
    code written for a whole universe can: its spec names the universe (`proposers.to_hypothesis`), it was run on every
    member of it (the proposal said "all"), and its code names no instrument and picks no column by a fixed position,
    so it works on whatever `prices.columns` it is handed. A built-in strategy reads its instruments as positional legs
    (a pair, spot then perpetual), and a hand-picked list was chosen for those names."""
    if exp["strategy"] != "generated":
        return f"'{exp['strategy']}' is a built-in strategy, whose instruments are positional legs"
    key = (row.get("spec") or {}).get("universe")
    if not key:
        return "the idea was written for a hand-picked list of instruments, not for a whole universe"
    try:
        members = replication_universe(key)["instruments"]
    except ValueError as exc:
        return f"its universe {key} cannot be looked up here ({exc})"
    if set(exp["instruments"]) != set(members):
        return f"the idea used {len(exp['instruments'])} chosen instruments of {key}, not all {len(members)} of them"
    if not exp["meta"].get("code_path"):
        return "its archived signal code is missing"
    path = generated_code_file(exp["meta"]["code_path"])
    if not path.is_file():
        return "its archived signal code is missing"
    named = _instruments_named(path.read_text(encoding="utf-8"), exp["instruments"])
    if named:
        return "its code addresses particular instruments: " + ", ".join(named[:5])
    return ""


def _inputs_lacking(source: str, data) -> list[str]:
    """The inputs the signal code names that the replication data does not have on any bar: per-instrument inputs
    (named the way `generated.sent_features` decides what to send: the key appears in the text) and calendar or
    context columns (named as a string). Such a rule would run on something other than the rule that was judged."""
    from mqlab import calendar_features, instrument_inputs
    from mqlab.api import Lab
    from mqlab.sources import market_context
    features = data.features or {}

    def has_values(frame: Any) -> bool:
        return frame is not None and bool(pd.DataFrame(frame).notna().to_numpy().any())
    try:
        per_instrument = [k for g in instrument_inputs.GROUPS for k in instrument_inputs.keys(g)]
    except Exception:
        per_instrument = []
    lacking = [k for k in per_instrument if k in source and not has_values(features.get(k))]
    calendar = set(calendar_features.COLUMNS) | {f"auction_{term[:-5]}y_day" for term in market_context.AUCTION_TERMS}
    context = set(Lab.CONTEXT_SERIES) | set(market_context.SERIES)
    daily = data.interval in ("1d", "D")
    for name in sorted(_string_literals(source) & (calendar | context)):
        if daily and name in _EMPTY_ON_DAILY_BARS:
            continue
        frame = features.get("calendar" if name in calendar else "context")
        if frame is None or name not in frame.columns or not has_values(frame[name]):
            lacking.append(name)
    return lacking


def replicate(lab, hypothesis_id: int, start: Any = None, end: Any = None, instruments: Sequence[str] | None = None,
              universe: str | None = None) -> dict[str, Any]:
    """Run an idea's frozen rule (the code and the one parameter set its verdict chose) ONCE on data it was not
    developed on: other dates for the same instruments, or other instruments. Nothing is chosen on that data, so the
    result is a single test of the rule, but not a single test of the lab: every replication ever run is a chance for
    some idea to pass by luck, so the bar is corrected for all of them (`replication_needed_t`).

    The outcome is a new verdict, by rules fixed in advance:
      * net Sharpe at or below zero                                -> negative (it did not replicate);
      * both t-statistics at least the corrected bar, 10 trades or more -> replicated. If luck (the deflated Sharpe) was the
        only thing the original verdict held against it, the idea becomes promising; other failures still stand;
      * anything else                                               -> the verdict stays, with the replication noted.
    A replication whose dates overlap the dates the idea was judged on (other instruments, same period) is run and
    recorded but is "supporting only": it can never upgrade a verdict, because it is not independent evidence.

    `universe` ('<adapter>/<name>', see `replication_universe`) runs it on that universe's instruments; with no dates
    given, on the longest stretch of that universe's span outside the idea's own sample, of at least
    MIN_INDEPENDENT_YEARS (refused otherwise). A universe of another size is allowed only for generated code written
    for a whole universe (`_not_generic`). Two outcomes are reported and recorded NOWHERE, so they do not count among
    the replications the bar is corrected for: "cannot_replicate" (the code names an input the data lacks on every bar
    of the window) and "not_testable" (the frozen rule never traded there)."""
    from mqlab.metrics import sharpe, summarize
    db = lab.db
    row, verdict = db.hypothesis(int(hypothesis_id)), db.latest_verdict(int(hypothesis_id))
    if not verdict or not verdict.get("best_experiment_id"):
        raise ValueError("no tested parameter set to replicate (run the test stage first)")
    exp = db.rows("SELECT * FROM experiments WHERE id = ?", (verdict["best_experiment_id"],))[0]
    generated = exp["strategy"] == "generated"
    old_start, old_end = _date(exp["start"]), _date(exp["end"])
    window = "given"
    if universe:
        if instruments:
            raise ValueError("give a universe or a list of instruments, not both")
        u = replication_universe(universe)
        if u["interval"] != exp["interval"]:
            raise ValueError(f"universe {universe} has {u['interval']} bars; the idea was developed on {exp['interval']} bars")
        instruments = u["instruments"]
        if start is None and end is None:
            start, end, side = _independent_window(u, old_start, old_end)
            window = f"default: the part of {universe} {side} the sample the idea was developed and judged on ({old_start} to {old_end or 'today'})"
        else:
            start, end = (u["start"] if start is None else start), (u["end"] if end is None else end)
            if (u.get("end") and start is not None and _utc(start) >= _utc(u["end"])) or (u.get("start") and end is not None and _utc(end) <= _utc(u["start"])):
                raise ValueError(f"{start} to {end} lies outside universe {universe} ({u.get('start')} to {u.get('end') or 'today'})")
    instruments = list(instruments or exp["instruments"])
    if len(instruments) != len(exp["instruments"]):
        why = _not_generic(row, exp)
        if why:
            shown = exp["instruments"] if len(exp["instruments"]) <= 10 else f"{len(exp['instruments'])} instruments"
            raise ValueError(f"a replication needs {len(exp['instruments'])} instruments, like the original ({shown}), not {len(instruments)}: only generated "
                             f"code written for a whole universe, addressing instruments generically, can run on a universe of another size, and {why}")
    if set(instruments) & set(exp["instruments"]):
        stamp = lambda v: None if v is None else pd.Timestamp(v, tz="UTC") if pd.Timestamp(v).tzinfo is None else pd.Timestamp(v).tz_convert("UTC")  # noqa: E731
        before = end is not None and old_start is not None and stamp(end) <= stamp(old_start)
        after = start is not None and old_end is not None and stamp(start) >= stamp(old_end)
        if not (before or after):
            raise ValueError(f"the replication sample must not overlap the one the idea was developed on ({old_start} to {old_end}): "
                             "give dates wholly before or after it, or other instruments")
    needs_funding = bool(row["spec"].get("has_funding")) if generated else "funding" in strategies.STRATEGIES[exp["strategy"]].needs
    config = {"kind": "generated" if generated else "builtin", "strategy": exp["strategy"], "params": exp["params"], "instruments": instruments,
              "interval": exp["interval"], "needs_funding": needs_funding, "gross_limit": float(exp["meta"].get("gross_target_limit") or 1.0),
              **({"code_path": exp["meta"]["code_path"]} if generated else {})}
    data = lab.backtest_inputs(instruments, start, end, exp["interval"], needs_funding=needs_funding, features=generated)
    earlier = sum(1 for e in db.rows("SELECT meta FROM experiments") if e["meta"].get("replication"))
    where = {"hypothesis_id": int(hypothesis_id), "title": row["title"], "universe": universe, "window": window, "start": str(start), "end": str(end),
             "n_instruments": len(instruments)}

    def not_recorded(status: str, reason: str) -> dict[str, Any]:
        """An outcome that is no test of the rule: reported, recorded nowhere, and not counted among the replications."""
        return {**where, "status": status, "recorded": False, "replicated": None, "replications_run_before_this_one": earlier, "reason": reason}
    if generated:
        if not exp["meta"].get("code_path"):
            raise ValueError("the idea's archived signal code is missing: nothing to replicate")
        code_file = generated_code_file(exp["meta"]["code_path"])
        if not code_file.is_file():
            raise ValueError("the idea's archived signal code is missing: nothing to replicate")
        lacking = _inputs_lacking(code_file.read_text(encoding="utf-8"), data)
        if lacking:
            return not_recorded("cannot_replicate", f"cannot be replicated here: needs {', '.join(lacking)}, which {universe or 'these instruments'} "
                                                    f"{'does' if universe else 'do'} not have on any bar from {start} to {end}. Nothing was recorded")
    try:
        weights = _frozen_weights(lab, config, data)
    except ValueError as exc:
        raise ValueError(f"cannot be replicated here: the frozen rule failed on this data ({exc}). Nothing was recorded") from exc
    res = data.run(weights, exp["strategy"], exp["params"], gross_target_limit=config["gross_limit"] if generated else None)
    if int(res.n_trades) == 0:
        return not_recorded("not_testable", f"not testable here: the frozen rule never traded on {universe or 'these instruments'} from "
                                            f"{data.prices.index[0].date()} to {data.prices.index[-1].date()}. Nothing was recorded")
    hold = data.run(strategies.run("buy_and_hold", data.prices, {}), "buy_and_hold", {})
    ppy, r, b = res.meta["periods_per_year"], res.returns.iloc[1:], hold.returns.iloc[1:]
    diluted = workflow.basket_diluted(hold.weights)
    if diluted:          # the buy-and-hold book was left materially in cash: exposure is to the basket of what traded each bar
        b = workflow.tradable_basket(data.prices.pct_change(fill_method=None)).reindex(r.index).fillna(0.0)
    beta = float(r.cov(b) / b.var()) if float(b.var()) > 0 else 0.0
    residual = r - beta * b
    t_net, days = _t_stat(r)
    t_residual, _ = _t_stat(residual)
    m = summarize(r, ppy)
    needed_t = replication_needed_t(earlier)
    spreads = ("per-date spreads carried by the data" if getattr(data, "spreads", None) is not None
               else "each instrument's fixed half-spread from its cost model")
    passed = t_net >= needed_t and t_residual >= needed_t and res.n_trades >= 10
    rep_start, rep_end = _utc(data.prices.index[0]), _utc(data.prices.index[-1])      # the dates actually run, not the ones asked for
    independent = not ((old_start is None or rep_end >= _utc(old_start)) and (old_end is None or rep_start <= _utc(old_end)))
    out = {"hypothesis_id": int(hypothesis_id), "title": row["title"], "params": exp["params"], "instruments": instruments,
           "start": str(data.prices.index[0]), "end": str(data.prices.index[-1]), "bars": int(len(r)), "days": days, "trades": int(res.n_trades),
           "sharpe": m.get("sharpe"), "total_return": m.get("total_return"), "max_drawdown": m.get("max_drawdown"), "t_stat": t_net,
           "beta_to_buy_and_hold": beta, "sharpe_after_removing_market_exposure": sharpe(residual, ppy), "t_stat_after_removing_market_exposure": t_residual,
           "buy_and_hold_sharpe": summarize(hold.returns.iloc[1:], ppy).get("sharpe"), "needed_t_stat": needed_t, "replicated": passed,
           **({"exposure_measured_against": "the equal-weight basket of what traded on each bar (buy-and-hold was materially in cash on a bar "
                                            "where it re-spread its money after members had left)"} if diluted else {}),
           "replications_run_before_this_one": earlier, "replications_counted": earlier + 1, "independent_dates": independent,
           "dates": "independent" if independent else "overlapping the original sample: supporting only",
           "universe": universe, "window": window, "n_instruments": len(instruments), "spreads": spreads, "status": "recorded", "recorded": True,
           "costs": res.costs}
    eid = db.add_experiment(int(hypothesis_id), engine=res.engine, fidelity=res.fidelity, strategy=exp["strategy"], params=exp["params"], instruments=instruments,
                            interval=exp["interval"], start=start, end=end, status="ok", metrics_full=res.metrics, costs=res.costs, n_trades=res.n_trades,
                            data_manifests=res.meta.get("data_manifests"),
                            meta={"replication": True, "of_experiment": exp["id"], "capital": res.meta["capital"], "lag": res.meta["lag"],
                                  "periods_per_year": ppy, **({k: exp["meta"][k] for k in ("code_path", "code_sha256") if k in exp["meta"]}),
                                  **({"universe": universe, "window": window} if universe else {}),
                                  "result": {k: out[k] for k in ("days", "trades", "sharpe", "t_stat", "t_stat_after_removing_market_exposure", "replicated",
                                                                 "needed_t_stat", "replications_counted", "independent_dates", "universe", "n_instruments",
                                                                 "spreads")}})
    was, old_reason = verdict["verdict"], verdict.get("reason") or ""
    held_against = old_reason.split(" but ", 1)[1].split("; ") if " but " in old_reason else []
    only_luck = was == "inconclusive" and len(held_against) == 1 and "deflated Sharpe" in held_against[0]
    on = f" on {universe} ({len(instruments)} instruments; costs from {spreads})" if universe else ""
    summary = (f"the frozen rule, run once on {out['start'][:10]} to {out['end'][:10]}{on} (data it was not developed on), earned Sharpe {out['sharpe'] or 0.0:.2f} "
               f"after costs over {days} days: t = {t_net:.1f}, and {t_residual:.1f} after removing market exposure "
               f"(needed: {needed_t:.2f}, corrected for {earlier + 1} replications in the ledger)")
    if (out["sharpe"] or 0.0) <= 0:
        new, reason = "negative", f"did not replicate: {summary}. Before that: {old_reason}"
    elif not independent:
        new, reason = was, f"{old_reason}. Replication, supporting only: same dates as the original ({'passed' if passed else 'not conclusive'}; {summary}); it cannot change the verdict"
    elif passed and (only_luck or was == "promising"):
        new, reason = "promising", f"replicated: {summary}. Before that: {old_reason}"
    elif passed:
        new, reason = was, f"{old_reason}. It did replicate ({summary}), which answers luck but not the rest"
    else:
        new, reason = was, f"{old_reason}. Replication was not conclusive: {summary}"
    details = {**(verdict.get("details") or {}), "replication": {**{k: v for k, v in out.items() if k != "costs"}, "experiment_id": eid}}
    db.add_verdict(int(hypothesis_id), new, reason[:1500], best_experiment_id=exp["id"], n_trials=int(verdict.get("n_trials") or 0) + 1,
                   deflated_sharpe=verdict.get("deflated_sharpe"), details=details)
    if lab._db_path is None:
        db.export_jsonl()
    return {**out, "verdict_before": was, "verdict": new, "reason": reason[:1500]}


# ---- all of it -------------------------------------------------------------------------------------------------------
def run(lab, proposer: str = "template", ideas: int = 3, universe: str | None = None, capital: float | None = None, llm: str | None = None) -> dict[str, Any]:
    """One pass of the whole lab: propose, test, promote what passed, step every forward test, report."""
    out: dict[str, Any] = {"ideate": ideate(lab, proposer, ideas, universe, llm=llm)}
    out["test"] = test(lab)
    out["promote"] = promote(lab, capital=capital)
    out["paper"] = paper(lab)
    out["status"] = status(lab)
    return out
