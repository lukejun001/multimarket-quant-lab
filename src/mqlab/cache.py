"""Parquet cache with provenance. One file per (adapter, kind, symbol, interval, start, end) request.

Each data file has a `.json` sidecar recording where it came from and when, so every backtest can cite the
exact data it ran on (`manifest()`), and results stay reproducible after the upstream source changes.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from mqlab.paths import cache_dir

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(text: str, limit: int = 60) -> str:
    s = _SAFE.sub("_", str(text)).strip("_")
    return s if len(s) <= limit else s[:limit - 9] + "_" + hashlib.sha1(str(text).encode()).hexdigest()[:8]


def _day(value: Any) -> str:
    return "none" if value is None else pd.Timestamp(value).strftime("%Y%m%dT%H%M")


def cache_path(adapter: str, kind: str, symbol: str, interval: str, start: Any, end: Any) -> Path:
    name = f"{_slug(symbol)}__{_slug(interval)}__{_day(start)}__{_day(end)}.parquet"
    return cache_dir() / _slug(adapter) / _slug(kind) / name


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.is_file() else None


def manifest(path: Path) -> dict[str, Any] | None:
    side = path.with_suffix(".json")
    return json.loads(side.read_text(encoding="utf-8")) if side.is_file() else None


def write(path: Path, df: pd.DataFrame, provenance: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)
    indexed = isinstance(df.index, pd.DatetimeIndex) and len(df) > 0
    record = {
        **provenance,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "first_ts": df.index[0].isoformat() if indexed else None,
        "last_ts": df.index[-1].isoformat() if indexed else None,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "file": path.name,
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def get_or_fetch(path: Path, fetch: Callable[[], pd.DataFrame], provenance: dict[str, Any], refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The cached frame and its manifest; calls `fetch` (a real network request) only on a miss or `refresh`."""
    if not refresh:
        cached, record = read(path), manifest(path)
        if cached is not None and record is not None:
            return cached, {**record, "cache": "hit"}
    df = fetch()
    return df, {**write(path, df, provenance), "cache": "miss"}


def usage_bytes() -> int:
    return sum(p.stat().st_size for p in cache_dir().rglob("*") if p.is_file())
