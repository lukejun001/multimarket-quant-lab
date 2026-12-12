"""Draw the repository's social preview image (1280 x 640) from the published ledger.

    python -m pip install matplotlib                # not a dependency of the lab; only the chart scripts need it
    python docs/assets/make_social_preview.py       # reads experiments/ledger.jsonl, writes docs/assets/social-preview.png

Upload the result under Settings > Social preview on GitHub. The numbers are computed from the ledger: one idea per
line, counted by its latest verdict, the same way as make_verdict_chart.py.
"""
import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "ledger.jsonl"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "assets" / "social-preview.png"

rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
counts = collections.Counter((row.get("verdict") or {}).get("verdict", "untested") for row in rows)
total = len(rows)
order = ["negative", "inconclusive", "error", "promising"]
promising = counts["promising"]

BG = "#0d1117"           # GitHub dark
TEXT = "#e6edf3"
MUTED = "#8b949e"
BAR = "#7d8da1"          # same neutral slate as the verdict chart
BAR_DIM = "#586474"
HIGHLIGHT = "#d9822b"    # same accent as the verdict chart

W, H = 1280, 640
LEFT, RIGHT = 90, 1190   # content stays at least 80 px from every edge

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def text(x, y, s, size, color=TEXT, weight="normal", ha="left", va="baseline"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, family="DejaVu Sans")


text(LEFT, 520, "multimarket-quant-lab", 20, MUTED, "bold")
text(LEFT, 420, f"{total} trading ideas tested.", 54, TEXT, "bold")
text(LEFT, 335, f"{promising} survived.", 54, HIGHLIGHT, "bold")
text(LEFT, 268, "Real data · costs included · a strict judge for luck · paper trading only", 17, MUTED)

# One stacked bar of the verdict counts, with direct labels.
BAR_Y, BAR_H = 150, 46
x = LEFT
span = RIGHT - LEFT
for key in order:
    n = counts[key]
    w = span * n / total
    ax.add_patch(Rectangle((x, BAR_Y), w, BAR_H, facecolor=HIGHLIGHT if key == "promising" else (BAR if key != "error" else BAR_DIM),
                           edgecolor=BG, linewidth=2))
    if key in ("negative", "inconclusive"):
        text(x, BAR_Y + BAR_H + 14, f"{n} {key}", 15, TEXT)
    elif key == "error":
        text(x + w / 2, BAR_Y - 14, f"{n} error", 15, MUTED, ha="right", va="top")
        ax.plot([x + w / 2, x + w / 2], [BAR_Y, BAR_Y - 8], color=MUTED, linewidth=1)
    else:
        text(RIGHT, BAR_Y + BAR_H + 14, f"{n} promising", 15, HIGHLIGHT, "bold", ha="right")
    x += w

fig.savefig(out, facecolor=BG)
print(total, {k: counts[k] for k in order}, "->", out)
