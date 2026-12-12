"""The portfolio and risk layer over the forward tests: how much of the book each promoted idea gets, and when one is cut.

Sizing (`allocate`) uses each frozen rule's backtest returns up to the start of the locked holdout:
  * ideas whose returns are correlated above `cluster_corr` are one bet, not several, and share one slot
    (four spellings of the same cash-and-carry trade get a quarter of a slot each);
  * within that, weight is proportional to 1 / volatility, so each bet contributes similar risk;
  * no bet gets more than `max_weight` of the book;
  * the whole book is scaled DOWN to `target_vol` annual volatility if it would run hotter. It is never levered up.
The result is a `risk_scale` per deployment, applied to its targets at every forward step.

Cutting (`risk_check`, run after every forward step): a forward test is stopped and its account flattened when
  * its drawdown exceeds `drawdown_multiple` times the worst out-of-sample drawdown of its backtest (never less than
    `min_drawdown_limit`);
  * `pipeline.review` finds its forward mean return more than two standard errors below the backtest; or
  * its idea no longer has a "promising" verdict (it was re-tested and failed), unless it was promoted by hand.
A stopped test stays stopped; its account file and marks are kept.

What this is not: there is no margin model, no intraday risk, and the correlation and volatility estimates are
backtest numbers with all the sampling error that implies.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

DEFAULTS = {"target_vol": 0.10, "max_weight": 0.35, "cluster_corr": 0.7, "drawdown_multiple": 1.5, "min_drawdown_limit": 0.05}


def daily(returns: pd.Series) -> pd.Series:
    """Any bar interval to calendar-day returns, so strategies on different calendars can be compared."""
    return (1.0 + returns).resample("1D").prod() - 1.0


def clusters(corr: pd.DataFrame, threshold: float) -> dict[Any, int]:
    """Greedy grouping: an idea joins the first cluster whose founding member it is correlated with above `threshold`."""
    founders: list[Any] = []
    out: dict[Any, int] = {}
    for name in corr.index:
        for k, founder in enumerate(founders):
            if corr.loc[name, founder] >= threshold:
                out[name] = k
                break
        else:
            founders.append(name)
            out[name] = len(founders) - 1
    return out


def weights(returns: pd.DataFrame, target_vol: float = DEFAULTS["target_vol"], max_weight: float = DEFAULTS["max_weight"],
            cluster_corr: float = DEFAULTS["cluster_corr"]) -> dict[str, Any]:
    """Book weights for the columns of `returns` (calendar-day returns, one column per idea). Pure arithmetic."""
    r = returns.fillna(0.0)
    vol = r.std(ddof=1) * math.sqrt(365.0)
    live = [c for c in r.columns if vol[c] > 0]          # an idea that never moved in backtest gets no risk budget
    if not live:
        return {"weights": {c: 0.0 for c in r.columns}, "clusters": {}, "volatility": vol.to_dict(), "book_volatility": 0.0, "scale": 0.0}
    corr = r[live].corr().fillna(0.0)
    group = clusters(corr, cluster_corr)
    size = {k: sum(1 for g in group.values() if g == k) for k in set(group.values())}
    raw = pd.Series({c: 1.0 / vol[c] / size[group[c]] for c in live})
    w = raw / raw.sum()
    for _ in range(len(live)):                            # cap, then hand the excess to the uncapped ideas
        over = w > max_weight + 1e-12
        if not over.any() or (~over).sum() == 0:
            break
        excess = float((w[over] - max_weight).sum())
        w[over] = max_weight
        w[~over] += excess * w[~over] / w[~over].sum()
    w = w.clip(upper=max_weight)                          # with too few ideas to absorb the excess, the rest stays in cash
    cov = r[live].cov() * 365.0
    book_vol = float(math.sqrt(max(float(w.values @ cov.values @ w.values), 0.0)))
    scale = min(1.0, target_vol / book_vol) if book_vol > 0 else 0.0
    final = {c: float(w.get(c, 0.0) * scale) for c in r.columns}
    return {"weights": final, "clusters": {str(c): int(g) for c, g in group.items()}, "volatility": {str(c): float(v) for c, v in vol.items()},
            "book_volatility": book_vol, "book_volatility_after_scaling": book_vol * scale, "scale": scale, "cash": 1.0 - sum(final.values())}


def allocate(lab, **options: float) -> dict[str, Any]:
    """Size every active forward test and store its `risk_scale`. Returns the table."""
    from mqlab import pipeline
    opt = {**DEFAULTS, **{k: v for k, v in options.items() if v is not None}}
    active = lab.db.deployments("active")
    if not active:
        return {"deployments": [], "note": "no active forward tests to size"}
    series, failed = {}, []
    for d in active:
        try:
            series[d["id"]] = daily(pipeline.frozen_backtest(lab, d["config"]))
        except Exception as exc:
            failed.append({"deployment_id": d["id"], "error": f"{type(exc).__name__}: {exc}"[:300]})
    book = weights(pd.DataFrame(series), opt["target_vol"], opt["max_weight"], opt["cluster_corr"]) if series else {"weights": {}, "clusters": {}, "volatility": {}}
    total, rows = sum(d["capital"] for d in active), []
    for d in active:
        w = book["weights"].get(d["id"])
        if w is None:
            continue
        # A deployment trades its own account, so its share of the book becomes a scale on its targets (never above 1x).
        scale = min(1.0, w * total / d["capital"])
        lab.db.update_deployment_config(d["id"], {"risk_scale": scale, "book_weight": w})
        rows.append({"deployment_id": d["id"], "hypothesis_id": d["hypothesis_id"], "title": d["title"][:70], "cluster": book["clusters"].get(str(d["id"])),
                     "backtest_volatility": book["volatility"].get(str(d["id"])), "book_weight": w, "risk_scale": scale})
    return {"options": opt, "book_capital": total, "book_volatility_before": book.get("book_volatility"), "book_volatility_after": book.get("book_volatility_after_scaling"),
            "cash_weight": book.get("cash"), "deployments": rows, "failed": failed}


def drawdown(equity: list[float]) -> float:
    """Worst peak-to-trough fall of an equity path, as a negative fraction (0.0 if it never fell)."""
    e = np.asarray(equity, dtype=float)
    return float((e / np.maximum.accumulate(e) - 1.0).min()) if len(e) else 0.0


def risk_check(lab, **options: float) -> dict[str, Any]:
    """Apply the kill rules to every active forward test; stop and flatten the ones that breach."""
    from mqlab import pipeline
    opt = {**DEFAULTS, **{k: v for k, v in options.items() if v is not None}}
    stopped, watched = [], []
    for d in lab.db.deployments("active"):
        marks = lab.db.paper_marks(d["id"])
        dd = drawdown([d["capital"]] + [m["equity"] for m in marks])
        limit = max(opt["drawdown_multiple"] * abs(float(d["baseline"].get("max_drawdown") or 0.0)), opt["min_drawdown_limit"])
        state = pipeline.review(lab, d)["state"]
        verdict = (lab.db.latest_verdict(d["hypothesis_id"]) or {}).get("verdict")
        reason = (f"forward drawdown {dd:.1%} exceeded the limit {-limit:.1%} ({opt['drawdown_multiple']}x the backtest's worst)" if dd < -limit
                  else "forward returns are more than two standard errors below the backtest" if state == "underperforming"
                  else f"demoted: the idea's latest verdict is '{verdict}', not 'promising'" if verdict != "promising" and "promoted by hand" not in d["note"]
                  else "")
        if reason:
            stopped.append({**pipeline.stop(lab, d["id"], note=f"risk rule: {reason}"), "hypothesis_id": d["hypothesis_id"], "reason": reason})
        else:
            watched.append({"deployment_id": d["id"], "drawdown": dd, "limit": -limit})
    return {"stopped": stopped, "within_limits": watched}


def book(lab) -> dict[str, Any]:
    """The forward tests as one portfolio: capital, equity and drawdown of the sum of the accounts."""
    rows = lab.db.deployments(status=None)
    rows = [d for d in rows if d["status"] in ("active", "stopped")]
    if not rows:
        return {"deployments": 0}
    paths = {}
    for d in rows:
        marks = lab.db.paper_marks(d["id"])
        paths[d["id"]] = pd.Series({m["bar"][:10]: m["equity"] for m in marks}, dtype=float)
    frame = pd.DataFrame(paths).sort_index().ffill()
    for d in rows:
        frame[d["id"]] = frame[d["id"]].fillna(d["capital"]) if d["id"] in frame else d["capital"]
    capital = float(sum(d["capital"] for d in rows))
    total = [capital] + [float(v) for v in frame.sum(axis=1)]
    return {"deployments": len(rows), "capital": capital, "equity": total[-1], "return": total[-1] / capital - 1.0, "drawdown": drawdown(total),
            "days_marked": len(frame)}
