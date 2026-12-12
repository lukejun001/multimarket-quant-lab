"""Real-data verification runner. This is what turns "there is code" into a registry status.

For each adapter: (1) `adapter.verify()` — real network fetches of a fixed sample, cache bypassed; (2) the
adapter's reproducible example `examples/<adapter_id>.py` is run in a fresh interpreter and must return a
backtest summary. Both records, successes and failures alike, are written to `registry/verification/<adapter>.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Sequence

from mqlab import adapters, registry
from mqlab.paths import REPO_ROOT

_MARK = "MQLAB_RESULT="
_RUNNER = ("import json, runpy, sys\n"
           "ns = runpy.run_path(sys.argv[1], run_name='mqlab_example')\n"
           f"print('{_MARK}' + json.dumps(ns['main'](), default=str))\n")


def run_example(adapter_id: str, timeout_s: float = 3600.0) -> dict[str, Any]:   # slow, throttled sources need a long cold start
    """Run `examples/<adapter_id>.py:main()` in a subprocess. The example must return a dict with at least
    `engines` (list), `n_trades` (int) and `metrics` (dict with `n_periods`)."""
    path = registry.example_path(adapter_id)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if not path.is_file():
        return {"ok": False, "ran_at": stamp, "error": "no example file"}
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONIOENCODING": "utf-8"}
    started = time.monotonic()
    try:
        proc = subprocess.run([sys.executable, "-c", _RUNNER, str(path)], capture_output=True, text=True, timeout=timeout_s, env=env,
                              cwd=str(REPO_ROOT), encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"ok": False, "ran_at": stamp, "error": f"example timed out after {timeout_s:g}s"}
    seconds = round(time.monotonic() - started, 1)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(_MARK)), None)
    if proc.returncode != 0 or line is None:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        return {"ok": False, "ran_at": stamp, "seconds": seconds, "error": f"exit {proc.returncode}: " + " | ".join(tail)[:800]}
    result = json.loads(line[len(_MARK):])
    periods = int((result.get("metrics") or {}).get("n_periods") or 0)
    ok = periods > 0 and bool(result.get("engines"))
    record = {"ok": ok, "ran_at": stamp, "seconds": seconds, "engines": result.get("engines", []), "n_trades": result.get("n_trades", 0),
              "n_periods": periods, "summary": result}
    if not ok:
        record["error"] = "example returned no backtest periods or named no engine"
    return record


def verify_adapters(adapter_ids: Sequence[str] | None = None, run_examples: bool = True, rebuild_coverage: bool = True) -> dict[str, Any]:
    out = {}
    for adapter_id in adapter_ids or adapters.adapter_ids():
        data = adapters.get(adapter_id).verify().to_dict()
        record: dict[str, Any] = {"data": data}
        if run_examples:
            record["example"] = run_example(adapter_id) if data["ok"] else {"ok": False, "error": "skipped: data verification failed"}
        else:
            record["example"] = (registry.load_verifications().get(adapter_id) or {}).get("example", {})
        registry.save_verification(adapter_id, record)
        out[adapter_id] = record
    if rebuild_coverage:
        registry.build(write=True)
    return out
