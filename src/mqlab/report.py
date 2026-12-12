"""Render the coverage registry as a readable document (`docs/COVERAGE.md`). Everything in it comes from
`registry/coverage.json` and the verification records — nothing is typed in by hand, so it cannot drift from what ran."""
from __future__ import annotations

from typing import Any

from mqlab import registry
from mqlab.paths import REPO_ROOT

_ORDER = {"operational": 0, "partial": 1, "blocked": 2, "unsupported": 3}


def _cell(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "/").replace("\n", " ").strip()


def _day(stamp: Any) -> str:
    return str(stamp)[:10] if stamp else ""


def render() -> str:
    coverage = registry.build(write=True)
    records = registry.load_verifications()
    entries = sorted(coverage["entries"], key=lambda e: (_ORDER[e["status"]], e["market_type"], e["id"]))
    adapters = sorted({e["adapter"] for e in entries if e.get("adapter") and e["id"].split("/")[0] != "declared"})
    summary = coverage["summary"]
    lines = [
        "# Coverage",
        "",
        f"Generated from `registry/coverage.json` at {coverage['generated_at']} by `python -m mqlab report`. Do not edit by hand.",
        "",
        f"**{len(adapters)} adapters; {len(entries)} market entries: {summary['operational']} operational, {summary['partial']} partial, "
        f"{summary['blocked']} blocked, {summary['unsupported']} unsupported.**",
        "",
        "Market types with at least one operational entry: " + (", ".join(f"`{m}`" for m in coverage["market_types_operational"]) or "none") + ".",
        "",
        "A status is derived from a real verification run (see the README). \"Rows\" and \"Range\" are what the adapter's fixed "
        "sample actually returned over the network on the verification date; they describe the sample, not the full history available.",
        "",
        "## By market type",
        "",
        "| Market type | Operational | Partial | Blocked | Unsupported |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for market, counts in coverage["by_market_type"].items():
        lines.append(f"| `{market}` | {counts['operational']} | {counts['partial']} | {counts['blocked']} | {counts['unsupported']} |")
    for status, title in (("operational", "Operational"), ("partial", "Partial"), ("blocked", "Blocked"), ("unsupported", "Unsupported")):
        chosen = [e for e in entries if e["status"] == status]
        if not chosen:
            continue
        lines += ["", f"## {title} ({len(chosen)})", ""]
        if status in ("operational", "partial"):
            lines += ["| Entry | Market type | Access | Engines | Verified | Rows | Range | " + ("Limitation |" if status == "partial" else "Example |"),
                      "| --- | --- | --- | --- | --- | ---: | --- | --- |"]
            for e in chosen:
                span = e.get("verified_range") or [None, None]
                last = e["example"] if status == "operational" else e["reason"]
                lines.append(f"| `{e['id']}` | `{e['market_type']}` | {e['access']} | {', '.join(e.get('engines') or [])} | {_day(e.get('verified_at'))} | "
                             f"{e.get('verified_rows') or 0:,} | {_day(span[0])} to {_day(span[1])} | {_cell(last)} |")
        else:
            lines += ["| Entry | Market type | Access | Why | What would unblock it |", "| --- | --- | --- | --- | --- |"]
            for e in chosen:
                needs = ", ".join(f"`{k}`" for k in e.get("requires_env") or [])
                unblock = _cell(e.get("unblock") or (f"set {needs}" if needs else ""))
                lines.append(f"| `{e['id']}` | `{e['market_type']}` | {e.get('access', '')} | {_cell(e['reason'])} | {unblock} |")
    lines += ["", "## Example results on real data", "",
              "What each adapter's reproducible example reported when it was last verified. These are demonstrations that the pipeline runs "
              "end to end with real costs — not recommendations, and not tuned. For `spread` and `event` examples the percentage and Sharpe "
              "figures scale with an arbitrary account size (and, for electricity storage, exclude the cost of the asset): read each example's "
              "own per-unit figures and stated assumptions instead of comparing rows.", "",
              "| Adapter | Engines | Trades | Periods | Sharpe | Total return | Max drawdown | Run (s) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for adapter_id in adapters:
        example = (records.get(adapter_id) or {}).get("example") or {}
        metrics = ((example.get("summary") or {}).get("metrics")) or {}
        if not example.get("ok"):
            lines.append(f"| `{adapter_id}` | | | | | | | did not run: {_cell(example.get('error', 'not run'))[:120]} |")
            continue

        def num(key: str, pct: bool = False) -> str:
            value = metrics.get(key)
            return "" if not isinstance(value, (int, float)) else (f"{value:.1%}" if pct else f"{value:.2f}")
        lines.append(f"| `{adapter_id}` | {', '.join(example.get('engines') or [])} | {example.get('n_trades') or 0:,} | {example.get('n_periods') or 0:,} | "
                     f"{num('sharpe')} | {num('total_return', True)} | {num('max_drawdown', True)} | {example.get('seconds', '')} |")
    return "\n".join(lines) + "\n"


def write() -> str:
    path = REPO_ROOT / "docs" / "COVERAGE.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8", newline="\n")
    return str(path)
