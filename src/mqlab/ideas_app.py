"""The idea browser: every idea in the ledger and what became of it, as one page that opens in a browser.

`python -m mqlab app` writes data/app/ideas.html and opens it. The page is a single file with the ledger's contents
inside it: no server, no network, nothing to install. The scheduled forward step rewrites it every few minutes, so
reloading the page shows the current ledger.

What is deliberately NOT on the page: the locked holdout (the last 15 % of every sample). It takes no part in any
verdict and is read only at promotion; showing it here would invite choosing ideas by it. For the same reason the
whole-sample figures, which include that period, are left out, and the page shows the development-sample numbers the
verdict was actually reached on.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from mqlab import settings
from mqlab.experiments.db import instrument_list, ledger_line
from mqlab.paths import data_dir, generated_code_file
from mqlab.settings import BAR_SECONDS

SOURCES = {"template": "Built-in template", "llm": "AI, using a built-in strategy", "llm-code": "AI-written code",
           "pilot": "Pilot run, hand-written", "rdagent": "RD-Agent"}
MAX_CODE_CHARS = 20_000


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean(value: Any) -> Any:
    """JSON a browser can parse: no NaN or infinity, plain containers."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    f = _num(value)
    return f if f is not None else str(value)


def _checks(verdict: dict[str, Any], details: dict[str, Any], best_trades: int | None) -> list[dict[str, Any]]:
    """The judge's conditions for "promising", each with whether this idea met it and the number behind it. Only the
    conditions the ledger has a number for are listed."""
    th = details.get("thresholds") or {}
    need_dsr, min_trades, min_stability = float(th.get("promising_dsr", 0.95)), int(th.get("min_trades", 10)), float(th.get("min_stability", 0.5))
    out: list[dict[str, Any]] = []

    def add(name: str, ok: bool, shown: str) -> None:
        out.append({"name": name, "ok": bool(ok), "shown": shown})
    sharpe = _num(details.get("best_test_sharpe"))
    if sharpe is not None:
        add("Made money out of sample, after costs", sharpe > 0, f"Sharpe {sharpe:.2f}")
    if best_trades is not None and sharpe is not None:
        add(f"Traded at least {min_trades} times", best_trades >= min_trades, f"{best_trades:,} trades")
    dsr = _num(verdict.get("deflated_sharpe"))
    if dsr is not None:
        unit = details.get("trial_unit") or "trials"            # verdicts before 2026-12-09 counted experiment rows
        add(f"Unlikely to be luck, counting every earlier {'idea' if unit == 'ideas' else 'trial'} on the same assets", dsr >= need_dsr,
            f"{dsr:.0%} (needs {need_dsr:.0%}); {int(verdict.get('n_trials') or 0):,} {unit} counted")
    neutral = _num(details.get("sharpe_after_removing_market_exposure"))
    if neutral is not None:
        add("Still makes money after removing exposure to the market", neutral > 0, f"Sharpe {neutral:.2f}")
    share = _num(details.get("share_of_parameter_sets_profitable_oos"))
    if share is not None:
        add("At least half of the parameter settings made money", share >= min_stability, f"{share:.0%} of settings")
    held, limit = _num(details.get("average_holding_bars")), _num(details.get("holding_limit_bars"))
    if held is not None and limit is not None:
        add("Positions are closed within a day (day-trading focus)", held <= limit, f"held {held:.1f} bars on average (limit {limit:.0f})")
    replication = details.get("replication") or {}
    if "replicated" in replication:
        add("Held up when re-run once on data it was not developed on", bool(replication["replicated"]),
            f"Sharpe {_num(replication.get('sharpe')) or 0.0:.2f} over {int(replication.get('days') or 0):,} days")
    return out


def _trial(e: dict[str, Any]) -> dict[str, Any]:
    meta, costs = e.get("meta") or {}, e.get("costs") or {}
    capital = _num(meta.get("capital"))
    paid = sum(_num(costs.get(k)) or 0.0 for k in ("fees", "spread_slippage_impact", "borrow", "financing"))
    replication = bool(meta.get("replication"))
    # a replication run has no locked part (it is one run on other data), so its own figures can be shown
    test = e["metrics_full"] if replication else e["metrics_test"]
    return {"id": e["id"], "benchmark": e["strategy"] == "buy_and_hold", "replication": replication, "params": e.get("params") or {},
            "status": e["status"], "error": (e.get("error") or "")[:600], "trades": int(e.get("n_trades") or 0), "attempt": meta.get("attempt"),
            "train_sharpe": None if replication else _num((e.get("metrics_train") or {}).get("sharpe")),
            "test_sharpe": _num((test or {}).get("sharpe")), "test_return": _num((test or {}).get("total_return")),
            "test_drawdown": _num((test or {}).get("max_drawdown")),
            "costs_share": paid / capital if capital and e["status"] == "ok" else None,
            "funding_share": (-(_num(costs.get("funding")) or 0.0) / capital) if capital and _num(costs.get("funding")) else None}


def _forward(db, deployment: dict[str, Any]) -> dict[str, Any]:
    marks = db.paper_marks(deployment["id"])
    equity = [float(m["equity"]) for m in marks]
    base = deployment.get("baseline") or {}
    return {"id": deployment["id"], "account": deployment["account"], "status": deployment["status"], "started": deployment["created_at"],
            "capital": _num(deployment["capital"]), "marks": len(marks), "last_bar": marks[-1]["bar"] if marks else None,
            "equity": equity[-1] if equity else None, "return": (equity[-1] / equity[0] - 1.0) if equity and equity[0] else None,
            "fees": float(sum(m["fees"] for m in marks)), "fills": int(sum(m["n_fills"] for m in marks)),
            "note": deployment.get("note") or "", "backtest_sharpe": _num(base.get("test_sharpe"))}


def _behaviour(best: dict[str, Any] | None, instruments: int, interval: str) -> str | None:
    """What the judged code does, in words (trades, holding period, cost of its turnover): recorded since 2026-12-04."""
    report = ((best or {}).get("meta") or {}).get("behaviour")
    if not isinstance(report, dict):
        return None
    from mqlab.experiments import behaviour
    try:
        return behaviour.text([report], instruments, interval)
    except (KeyError, TypeError, ValueError):
        return None


def _code(experiments: list[dict[str, Any]], best_id: int | None) -> str | None:
    """The signal code an idea was judged with, read only from experiments/generated/ (a path in the ledger that
    points anywhere else gets no code on the page)."""
    paths = [(e["id"], (e.get("meta") or {}).get("code_path")) for e in experiments if (e.get("meta") or {}).get("code_path")]
    if not paths:
        return None
    chosen = next((p for i, p in paths if i == best_id), paths[-1][1])
    try:
        return generated_code_file(chosen).read_text(encoding="utf-8")[:MAX_CODE_CHARS]
    except (OSError, ValueError):
        return None


def collect(lab) -> dict[str, Any]:
    """Everything the page shows, read from the ledger. No network and no model calls."""
    db = lab.db
    verdicts: dict[int, list[dict[str, Any]]] = {}
    for v in db.rows("SELECT * FROM verdicts ORDER BY id"):
        verdicts.setdefault(v["hypothesis_id"], []).append(v)
    experiments: dict[int, list[dict[str, Any]]] = {}
    for e in db.experiments():
        experiments.setdefault(e["hypothesis_id"], []).append(e)
    deployments: dict[int, list[dict[str, Any]]] = {}
    for d in db.deployments(status=None):
        deployments.setdefault(d["hypothesis_id"], []).append(d)
    ideas = []
    for h in db.hypotheses():
        spec, hid = h.get("spec") or {}, h["id"]
        history, runs = verdicts.get(hid, []), experiments.get(hid, [])
        latest = history[-1] if history else None
        details = dict((latest or {}).get("details") or {})
        details.pop("holdout", None)
        best_id = (latest or {}).get("best_experiment_id")
        best = next((e for e in runs if e["id"] == best_id), None)
        instruments = instrument_list(spec.get("instruments"))
        interval = spec.get("interval") or (runs[0]["interval"] if runs else "")
        replication = details.get("replication") or None
        if replication:
            replication = {k: replication.get(k) for k in ("start", "end", "days", "bars", "trades", "sharpe", "total_return", "max_drawdown", "t_stat",
                                                           "t_stat_after_removing_market_exposure", "needed_t_stat", "replicated", "buy_and_hold_sharpe", "instruments")}
        ideas.append({
            "id": hid, "created": h["created_at"], "title": h["title"], "rationale": spec.get("rationale") or h.get("rationale") or "",
            "source": h["source"], "source_label": SOURCES.get(h["source"], h["source"]), "proposed_by": spec.get("proposed_by"),
            "family": h["family"], "market_type": h["market_type"], "universe": spec.get("universe"), "interval": interval,
            "intraday": BAR_SECONDS.get(interval, 86400) < 86400, "start": spec.get("start"), "end": spec.get("end"),
            "instruments": instruments, "closed_venues": settings.closed_to_owner(instruments),
            "strategy": spec.get("strategy"), "grid": spec.get("grid"),
            "published_effect": spec.get("published_effect"), "published_effect_source": spec.get("published_effect_source"),
            "verdict": latest["verdict"] if latest else "untested", "reason": latest["reason"] if latest else "not tested yet",
            "judged_at": latest["created_at"] if latest else None, "n_trials": (latest or {}).get("n_trials"),
            "deflated_sharpe": _num((latest or {}).get("deflated_sharpe")),
            "oos_sharpe": _num(details.get("best_test_sharpe")), "oos_return": _num(details.get("best_test_return")),
            "oos_drawdown": _num(details.get("best_test_max_drawdown")), "train_sharpe": _num(details.get("best_train_sharpe")),
            "neutral_sharpe": _num(details.get("sharpe_after_removing_market_exposure")),
            "benchmark_sharpe": _num(details.get("benchmark_test_sharpe")), "beta": _num(details.get("beta_to_buy_and_hold")),
            "blocks": details.get("walk_forward_blocks"), "positive_blocks": details.get("walk_forward_positive_blocks"),
            "best_params": details.get("best_params"), "best_trades": int(best["n_trades"]) if best else None,
            "earlier_trials": details.get("earlier_trials_sharing_an_instrument"), "own_trials": details.get("trials_this_hypothesis"),
            "trial_unit": details.get("trial_unit") or "trials",
            "checks": _checks(latest or {}, details, int(best["n_trades"]) if best else None) if latest else [],
            "replication": replication,
            "history": [{"at": v["created_at"], "verdict": v["verdict"], "reason": v["reason"]} for v in history],
            "trials": [_trial(e) for e in runs],
            "forward": [_forward(db, d) for d in deployments.get(hid, [])],
            "code": _code(runs, best_id), "behaviour": _behaviour(best, len(instruments), interval),
        })
    state = db.ledger_state()
    return _clean({"built_at": pd.Timestamp.now(tz="UTC").isoformat(), "horizon": settings.get("research", "horizon"),
                   "closed_venues": sorted(settings.get("access", "closed_venues")), "ideas": ideas,
                   # an empty ledger says how to load the published one; a loaded one says so (the owner's own: nothing)
                   "notice": ledger_line(state) if state["state"] in ("empty", "seeded") else None})


def build(lab, path: str | Path | None = None) -> Path:
    """Write the page and return where it is."""
    target = Path(path) if path else data_dir() / "app" / "ideas.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("ideas_app.html").read_text(encoding="utf-8")
    payload = json.dumps(collect(lab), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")     # text from models cannot close the script tag
    if template.count("__DATA__") != 1:
        raise RuntimeError("ideas_app.html must contain the data placeholder exactly once")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(template.replace("__DATA__", payload), encoding="utf-8", newline="\n")
    tmp.replace(target)                                                                                   # a reader never sees half a page
    return target


def build_published(path: str | Path, ledger: str | Path | None = None) -> dict[str, Any]:
    """Write the page for the PUBLISHED ledger (experiments/ledger.jsonl, or `ledger`) alone, to `path`. It is loaded
    into a throwaway database that is deleted afterwards, so your own ledger and data folder are not read or changed.
    No network, no keys. Returns {"page", "ideas"}."""
    from tempfile import TemporaryDirectory

    from mqlab.api import Lab

    with TemporaryDirectory(prefix="mqlab-published-") as tmp:
        lab = Lab(db_path=str(Path(tmp) / "published.sqlite"))
        try:
            lab.db.import_jsonl(ledger)
            page = build(lab, path)
            ideas = len(lab.db.hypotheses())
        finally:
            lab.db.close()
    return {"page": str(page), "ideas": ideas}


def open_app(lab, show: bool = True, path: str | Path | None = None) -> dict[str, Any]:
    """Write the page (to `path`, else data/app/ideas.html) and, with `show`, open it in the browser."""
    target = build(lab, path)
    opened = False
    if show:
        import webbrowser
        opened = bool(webbrowser.open(target.as_uri()))
    out = {"page": str(target), "opened_in_browser": opened, "ideas": len(lab.db.hypotheses()),
           "note": "one self-contained file; the scheduled forward step rewrites it, so reload the page to see new ideas"}
    state = lab.db.ledger_state()
    if state["state"] in ("empty", "seeded"):
        out["ledger"] = ledger_line(state)
    return out
