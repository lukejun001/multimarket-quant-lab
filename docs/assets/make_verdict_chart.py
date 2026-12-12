"""Redraw the README's verdict chart from the published ledger.

    python -m pip install matplotlib          # not a dependency of the lab; only this script needs it
    python docs/assets/make_verdict_chart.py  # reads experiments/ledger.jsonl, writes docs/assets/verdict-funnel.png

The counts are the latest verdict of each idea, one idea per line of the ledger. Update the numbers in README.md
("The result so far") to the ones this prints.
"""
import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "ledger.jsonl"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "assets" / "verdict-funnel.png"

rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
counts = collections.Counter((row.get("verdict") or {}).get("verdict", "untested") for row in rows)
total = len(rows)
order = ["negative", "inconclusive", "error", "promising"]
notes = {
    "negative": "lost money out of sample, after costs",
    "inconclusive": "positive, but not distinguishable from luck",
    "error": "the run itself failed",
    "promising": "passed every check",
}
INK = "#6e7781"          # readable on white and on GitHub's dark theme
BAR = "#7d8da1"          # neutral slate
HIGHLIGHT = "#d9822b"    # the one bar worth looking at

fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=130)
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)
values = [counts[k] for k in order]
ys = list(range(len(order)))[::-1]
ax.barh(ys, values, color=[HIGHLIGHT if k == "promising" else BAR for k in order], height=0.62)
gap = max(values) * 0.02
for y, key, value in zip(ys, order, values):
    ax.text(value + gap, y + 0.07, f"{value}  ({value / total:.0%})", va="center", ha="left", color=INK, fontsize=11, fontweight="bold")
    ax.text(value + gap, y - 0.25, notes[key], va="center", ha="left", color=INK, fontsize=8.5)
ax.set_yticks(ys)
ax.set_yticklabels([k.capitalize() for k in order], color=INK, fontsize=11)
ax.set_xlim(0, max(values) * 1.47)
ax.set_xticks([])
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(INK)
ax.tick_params(axis="y", length=0, pad=8)
fig.suptitle(f"{total} ideas judged: {counts['promising']} promising, {total - counts['promising']} not", x=0.02, ha="left",
             color=INK, fontsize=14, fontweight="bold", y=0.97)
fig.text(0.02, 0.86, "Latest verdict per idea, from experiments/ledger.jsonl", color=INK, fontsize=9, ha="left")
fig.subplots_adjust(left=0.17, right=0.98, top=0.78, bottom=0.04)
fig.savefig(out, transparent=True)
print(total, {k: counts[k] for k in order}, "->", out)
