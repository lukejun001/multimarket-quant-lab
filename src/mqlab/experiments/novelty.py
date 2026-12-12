"""Is a proposed idea new? Every proposal is compared with everything the lab has already tried, before any code is
written or any backtest run.

Two checks, in order:
  1. Wording. The proposal's text (title, reasoning, instruments) is compared with every earlier idea's by TF-IDF
     cosine similarity. At or above `novelty_similarity` it is rejected outright. Cheap and deterministic, but it only
     catches near-copies: measured on the ledger, a plain rewording of an existing idea scored about 0.2. What it does
     do reliably is FIND the closest earlier ideas, which is what the second check needs.
  2. Mechanism. The model is shown the proposal next to the five closest earlier ideas and asked whether it is the same
     trading mechanism on the same market. Different parameters, thresholds or wording do not make an idea new; a
     different signal source, instrument set or direction does. This catches rewordings, and can be wrong in both
     directions; its answer and reason are kept with the rejection.

A rejection names the earlier idea and its verdict, and that text goes back to the model so its next attempt moves
away from it. Built-in strategy specs have an exact test as well: the same strategy on the same instruments has been
tried, whatever the grid.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable

from mqlab import settings

_STOP = frozenset("""the and for with that this from into over under when then than while are was were has have had not but its their
there which will would could should can may also only more most less very such via per each any all both between within across
after before above below long short spot signal strategy idea trading trade trades position positions market markets price prices
returns return using use used based rule rules instrument instruments""".split())
_SAME_MECHANISM = ("You are checking a trading-research proposal for novelty. Decide whether the NEW idea is the same trading mechanism "
                   "on the same market as any EARLIER idea. Different parameters, thresholds, lookbacks, filters added on top, or wording do "
                   "NOT make an idea new. A different signal source, a different set of instruments, a different bar interval, or the "
                   'opposite direction of trade DOES. Reply with ONLY a JSON object: {"novel": true or false, "repeats": the id of the '
                   'earlier idea it repeats or null, "why": one sentence}.')


def tokens(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower()) if w not in _STOP]
    return words + [a + "_" + b for a, b in zip(words, words[1:])]          # pairs of words carry the mechanism ("funding_rate")


def _named(instruments: list[str]) -> list[str]:
    """Instrument ids as they enter a comparison: a universe of hundreds is one market, not hundreds of matching words."""
    return list(instruments) if len(instruments) <= 40 else [f"{len(instruments)}_instruments_{instruments[0].split(':')[0]}"]


def describe(title: str, reasoning: str, instruments: list[str], interval: str = "") -> str:
    return f"{title}. {reasoning[:1200]} {' '.join(_named(instruments))} {interval}"


def earlier_ideas(db) -> list[dict[str, Any]]:
    from mqlab.experiments.db import instrument_list        # a loaded idea may name one licensed-data label instead of a list
    verdicts = {}
    for v in db.verdicts():
        verdicts[v["hypothesis_id"]] = v
    out = []
    for h in db.hypotheses():
        v, spec = verdicts.get(h["id"]), h["spec"]
        out.append({"hypothesis_id": h["id"], "title": h["title"], "verdict": v["verdict"] if v else "untested", "reason": (v["reason"] if v else "")[:200],
                    "interval": spec.get("interval", ""), "instruments": instrument_list(spec.get("instruments")),
                    "text": describe(h["title"], h["rationale"], instrument_list(spec.get("instruments")), spec.get("interval", ""))})
    return out


def nearest(ideas: list[dict[str, Any]], text: str, k: int = 5) -> list[dict[str, Any]]:
    """The `k` earlier ideas whose wording is closest to `text`, each with its cosine `similarity` in [0, 1]."""
    if not ideas:
        return []
    docs = [Counter(tokens(i["text"])) for i in ideas]
    query = Counter(tokens(text))
    df = Counter(term for doc in docs + [query] for term in doc)
    n = len(docs) + 1
    weight = lambda doc: {t: (1 + math.log(c)) * (math.log((n + 1) / (df[t] + 1)) + 1) for t, c in doc.items()}  # noqa: E731
    q = weight(query)
    q_norm = math.sqrt(sum(v * v for v in q.values())) or 1.0
    scored = []
    for idea, doc in zip(ideas, docs):
        d = weight(doc)
        d_norm = math.sqrt(sum(v * v for v in d.values())) or 1.0
        scored.append({**{k_: idea[k_] for k_ in ("hypothesis_id", "title", "verdict", "reason", "interval", "instruments")},
                       "similarity": sum(v * d.get(t, 0.0) for t, v in q.items()) / (q_norm * d_norm)})
    return sorted(scored, key=lambda s: -s["similarity"])[:k]


def check(db, title: str, reasoning: str, instruments: list[str], interval: str = "",
          ask_json: Callable[[str, str], Any] | None = None) -> dict[str, Any]:
    """Raise ValueError (worded for the model) if the idea has been tried; otherwise return what it was compared with."""
    from mqlab.experiments.db import redact_licensed          # licensed ids (CRSP permnos) never reach a hosted model
    cfg = settings.load()["research"]
    close = nearest(earlier_ideas(db), describe(title, reasoning, instruments, interval))
    if close and close[0]["similarity"] >= float(cfg["novelty_similarity"]):
        top = close[0]
        raise ValueError(redact_licensed(f"not new: it repeats idea {top['hypothesis_id']} \"{top['title']}\" (wording similarity {top['similarity']:.2f}; "
                                         f"that idea was {top['verdict']}: {top['reason']}). Propose a different mechanism or a different market."))
    report: dict[str, Any] = {"closest": [{k: (round(c[k], 3) if k == "similarity" else c[k]) for k in ("hypothesis_id", "title", "verdict", "similarity")} for c in close]}
    if ask_json is not None and cfg["novelty_llm_check"] and close:
        import json
        prompt = json.dumps(redact_licensed({"NEW": {"title": title, "reasoning": reasoning[:1500], "instruments": _named(instruments), "interval": interval},
                                             "EARLIER": [{"id": c["hypothesis_id"], "title": c["title"], "instruments": c["instruments"][:8],
                                                          "interval": c["interval"], "verdict": c["verdict"]} for c in close]}), separators=(",", ":"))
        try:
            answer = ask_json(_SAME_MECHANISM, prompt)
        except Exception as exc:              # the mechanism check is advisory: if the model cannot be asked, the wording check stands
            report["mechanism_check"] = f"skipped: {type(exc).__name__}: {exc}"[:200]
            return report
        report["mechanism_check"] = answer
        if isinstance(answer, dict) and answer.get("novel") is False:
            same = next((c for c in close if c["hypothesis_id"] == answer.get("repeats")), close[0])
            raise ValueError(redact_licensed(f"not new: it is the same mechanism as idea {same['hypothesis_id']} \"{same['title']}\" "
                                             f"({str(answer.get('why'))[:300]}; that idea was {same['verdict']}: {same['reason']}). "
                                             "Propose a different mechanism or a different market."))
    return report


def same_strategy_tried(db, strategy: str, instruments: list[str], interval: str) -> int | None:
    """The id of an earlier idea that ran the same built-in strategy on the same instruments and interval, if any."""
    from mqlab.experiments.db import instrument_list
    wanted = sorted(instruments)
    for h in db.hypotheses():
        spec = h["spec"]
        if spec.get("strategy") == strategy and sorted(instrument_list(spec.get("instruments"))) == wanted and spec.get("interval") == interval:
            return int(h["id"])
    return None
