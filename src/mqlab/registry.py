"""Machine-readable coverage registry: what is operational, partial, blocked or unsupported — and exactly why.

Statuses are DERIVED, never hand-written:

  operational  the adapter fetched real history (record in `registry/verification/<adapter>.json`), its
               reproducible example ran on that data and produced a backtest, a test file exists, and the
               adapter declares no limitation for this market type
  partial      real data verified, but something is missing or limited — the reason says what
  blocked      cannot run here: missing credential, paid data, geo-block, or the real request failed (exact error kept)
  unsupported  no working path yet (no adapter, or never verified)

`registry/declared.yaml` lists markets with no adapter (blocked/unsupported, with the reason and what would
unblock them). `build()` merges both into `registry/coverage.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from mqlab import adapters
from mqlab.paths import REGISTRY_DIR, REPO_ROOT

STATUSES = ("operational", "partial", "blocked", "unsupported")
VERIFICATION_DIR = REGISTRY_DIR / "verification"
DECLARED_FILE = REGISTRY_DIR / "declared.yaml"
COVERAGE_FILE = REGISTRY_DIR / "coverage.json"


def load_verifications() -> dict[str, Any]:
    """{adapter_id: record}. One file per adapter so that adapters can be verified in parallel without clobbering each other."""
    if not VERIFICATION_DIR.is_dir():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(VERIFICATION_DIR.glob("*.json"))}


def save_verification(adapter_id: str, record: dict[str, Any]) -> None:
    VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    (VERIFICATION_DIR / f"{adapter_id}.json").write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


def example_path(adapter_id: str) -> Path:
    return REPO_ROOT / "examples" / f"{adapter_id}.py"


def test_path(adapter_id: str) -> Path:
    return REPO_ROOT / "tests" / f"test_adapter_{adapter_id}.py"


def _adapter_entries(verifications: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for adapter_id in adapters.adapter_ids():
        a = adapters.get(adapter_id)
        record = verifications.get(adapter_id) or {}
        data, example = record.get("data") or {}, record.get("example") or {}
        available, why = a.available()
        has_example, has_test = example_path(adapter_id).is_file(), test_path(adapter_id).is_file()
        for market_type in a.market_types:
            limitation = a.limitations.get(market_type, "")
            if not available:
                status, reason = "blocked", why
            elif not data:
                status, reason = "unsupported", "adapter exists but has never been verified against real data (run `mqlab verify`)"
            elif not data.get("ok"):
                failed = [c for c in data.get("checks", []) if not c.get("ok")]
                status, reason = "blocked", "real-data check failed: " + (data.get("error") or "; ".join(
                    f"{c.get('symbol')} {c.get('kind')}: {c.get('error', 'failed')}" for c in failed))[:600]
            else:
                missing = []
                if not has_example:
                    missing.append("no reproducible example")
                elif not example.get("ok"):
                    missing.append("example did not run: " + str(example.get("error", "not run"))[:300])
                if not has_test:
                    missing.append("no test file")
                if limitation:
                    missing.append(limitation)
                status, reason = ("partial", "; ".join(missing)) if missing else ("operational", "")
            rows = sum(int(c.get("rows") or 0) for c in data.get("checks", []))
            entries.append({
                "id": f"{adapter_id}/{market_type.value}", "adapter": adapter_id, "name": a.name, "market_type": market_type.value,
                "status": status, "reason": reason, "access": a.access, "requires_env": list(a.env_keys), "source": a.source_url,
                "data_kinds": [k.value for k in a.kinds], "intervals": list(a.intervals), "fidelity": a.fidelity,
                "engines": sorted(set(example.get("engines") or [])), "verified_at": data.get("checked_at"), "verified_rows": rows,
                "verified_range": [min((c["first_ts"] for c in data.get("checks", []) if c.get("first_ts")), default=None),
                                   max((c["last_ts"] for c in data.get("checks", []) if c.get("last_ts")), default=None)],
                "example": f"examples/{adapter_id}.py" if has_example else None, "test": f"tests/test_adapter_{adapter_id}.py" if has_test else None,
            })
    return entries


def _declared_entries() -> list[dict[str, Any]]:
    if not DECLARED_FILE.is_file():
        return []
    entries = []
    for item in yaml.safe_load(DECLARED_FILE.read_text(encoding="utf-8")) or []:
        if item.get("status") not in ("blocked", "unsupported"):
            raise ValueError(f"declared entry {item.get('id')!r}: only 'blocked' or 'unsupported' may be declared by hand; "
                             "'operational' and 'partial' must come from a real verification")
        if not item.get("reason"):
            raise ValueError(f"declared entry {item.get('id')!r} needs an exact reason")
        entries.append({"adapter": None, "access": item.get("access", "unknown"), "requires_env": item.get("requires_env", []), "engines": [],
                        "verified_at": None, "verified_rows": 0, "example": None, "test": None, **item})
    return entries


def build(write: bool = True) -> dict[str, Any]:
    import_errors = adapters.load_all()
    entries = _adapter_entries(load_verifications()) + _declared_entries()
    for module, error in import_errors.items():
        entries.append({"id": f"{module}/import", "adapter": module, "name": module, "market_type": "other", "status": "blocked",
                        "reason": "adapter module failed to import: " + error.strip().splitlines()[-1][:300], "access": "unknown",
                        "requires_env": [], "engines": [], "verified_at": None, "verified_rows": 0, "example": None, "test": None})
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    by_market: dict[str, dict[str, int]] = {}
    for e in entries:
        by_market.setdefault(e["market_type"], {s: 0 for s in STATUSES})[e["status"]] += 1
    coverage = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "summary": summary,
                "market_types_operational": sorted(m for m, c in by_market.items() if c["operational"]),
                "by_market_type": dict(sorted(by_market.items())), "entries": sorted(entries, key=lambda e: (STATUSES.index(e["status"]), e["id"]))}
    if write:
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        COVERAGE_FILE.write_text(json.dumps(coverage, indent=1, default=str) + "\n", encoding="utf-8")
    return coverage
