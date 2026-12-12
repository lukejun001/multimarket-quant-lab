"""The contract every market adapter implements, and the adapter registry.

An adapter knows one data source / venue: how to enumerate instruments, fetch real history in the canonical
schemas (`mqlab.types`), and what trading there costs (`mqlab.costs`). It never places orders.

`verify()` is what "supported" means in this project: it makes real network requests for a small, fixed sample
(`verify_spec`), validates the result, and returns a record that the coverage registry stores. A status of
"operational" is only ever derived from such a record — never from an import succeeding or a mock.
"""
from __future__ import annotations

import importlib
import os
import pkgutil
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

import pandas as pd

from mqlab import cache
from mqlab.costs import CostModel
from mqlab.paths import load_env
from mqlab.types import DataKind, Instrument, MarketType, validate_frame

_INTERVAL_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "30m": 48, "1h": 24, "4h": 6, "8h": 3}


@dataclass
class Verification:
    adapter: str
    ok: bool
    checked_at: str
    checks: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdapterUnavailable(RuntimeError):
    """The adapter cannot run here: a missing credential, a geo-block, a paid tier. The message is the exact reason."""


class MarketAdapter(ABC):
    id: ClassVar[str]
    name: ClassVar[str]
    market_types: ClassVar[tuple[MarketType, ...]]
    source_url: ClassVar[str] = ""
    access: ClassVar[str] = "keyless"            # keyless | free_key | account | paid
    env_keys: ClassVar[tuple[str, ...]] = ()     # environment variables that must be set (free_key/account adapters)
    kinds: ClassVar[tuple[DataKind, ...]] = (DataKind.BARS,)
    intervals: ClassVar[tuple[str, ...]] = ("1d",)
    trading_days: ClassVar[float] = 252.0        # 365 for markets that never close
    session_hours: ClassVar[float] = 6.5         # 24 for markets that never close
    fidelity: ClassVar[str] = "bars"             # bars | trades | quotes | orderbook: the best data this adapter backs a fill model with
    #: The bar column a backtest should mark positions with. "close" unless income is paid outside the price (a bond's
    #: coupons): then a total-return column, so that holding the instrument earns that income.
    price_field: ClassVar[str] = "close"
    #: Market types this adapter covers only partly, with the exact limitation. Caps registry status at "partial".
    limitations: ClassVar[dict[MarketType, str]] = {}
    #: Real requests `verify()` makes: dicts of symbol, kind, interval, start, end, min_rows.
    verify_spec: ClassVar[tuple[dict[str, Any], ...]] = ()
    #: Named instrument sets the automated research loop may draw from:
    #: {"name": {"symbols": [...], "interval": "1d", "start": "2018-01-01", "end": None}}.
    research_universes: ClassVar[dict[str, dict[str, Any]]] = {}

    # ---- availability -------------------------------------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        load_env()
        missing = [k for k in self.env_keys if not os.environ.get(k)]
        return (False, f"missing credential(s): {', '.join(missing)}") if missing else (True, "")

    def require(self) -> None:
        ok, why = self.available()
        if not ok:
            raise AdapterUnavailable(f"{self.id}: {why}")

    # ---- what adapters implement --------------------------------------------------------------------------
    @abstractmethod
    def list_instruments(self, **filters: Any) -> list[Instrument]:
        """Instruments this adapter can fetch. May be a curated subset; say so in the docstring."""

    @abstractmethod
    def instrument(self, symbol: str) -> Instrument:
        """Metadata for one symbol (contract size, tick, expiry, settlement...)."""

    @abstractmethod
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """One real network fetch in the canonical schema. No caching here; `history()` wraps it."""

    @abstractmethod
    def cost_model(self, instrument: Instrument) -> CostModel:
        """Fees, spread, slippage, liquidity limit and carry for this instrument on this venue."""

    # ---- what callers use ---------------------------------------------------------------------------------
    def history(self, symbol: str, kind: DataKind | str = DataKind.BARS, start: Any = None, end: Any = None,
                interval: str = "1d", refresh: bool = False) -> pd.DataFrame:
        """Cached, schema-validated history. `df.attrs["manifest"]` records the source, fetch time and file hash."""
        kind = DataKind(kind)
        if kind not in self.kinds:
            raise ValueError(f"{self.id} does not provide {kind.value}; it provides {[k.value for k in self.kinds]}")
        self.require()
        start_ts = None if start is None else pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
        end_ts = None if end is None else pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
        path = cache.cache_path(self.id, kind.value, symbol, interval, start_ts, end_ts)
        provenance = {"adapter": self.id, "symbol": symbol, "kind": kind.value, "interval": interval,
                      "start": str(start_ts), "end": str(end_ts), "source": self.source_url}

        def fetch_validated() -> pd.DataFrame:
            fetched = validate_frame(self.fetch(symbol, kind, start_ts, end_ts, interval), kind)
            if fetched.attrs.get("allow_nonpositive"):
                provenance["allow_nonpositive"] = True      # frame attributes do not survive Parquet; the manifest carries the flag
            return fetched

        df, record = cache.get_or_fetch(path, fetch_validated, provenance, refresh)
        if record.get("allow_nonpositive"):
            df.attrs["allow_nonpositive"] = True
        df = validate_frame(df, kind)
        df.attrs["manifest"] = record
        return df

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """A current two-sided quote for paper trading: {bid, ask, ts, source}. Read-only public data.

        Default: the latest completed bar's close, widened by the cost model's half-spread ("source": "last_bar").
        Adapters whose venue publishes a real top-of-book override this ("source": "book")."""
        interval = "1d" if "1d" in self.intervals else self.intervals[0]
        bars = validate_frame(self.fetch(symbol, DataKind.BARS, pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10), None, interval), DataKind.BARS)
        if bars.empty:
            raise AdapterUnavailable(f"{self.id}: no recent bars for {symbol}")
        close = float(bars["close"].iloc[-1])
        half = self.cost_model(self.instrument(symbol)).half_spread_bps / 1e4
        return {"bid": close * (1 - half), "ask": close * (1 + half), "ts": bars.index[-1].isoformat(), "source": "last_bar"}

    def quotable(self, symbol: str) -> bool:
        """False for an instrument that can no longer have a live quote (a company since bought or delisted): a universe
        fixed in the past holds some, and a forward test must not wait for them."""
        return True

    def fill_quote(self, symbol: str, quantity: float) -> dict[str, Any]:
        """The quote an order of `quantity` units (negative = sell) would fill against, for the paper account.
        Default: the top of the book whatever the size. A venue whose book is thin overrides this to walk the book."""
        return self.live_quote(symbol)

    def annualization(self, interval: str = "1d") -> float:
        """Bars per year for this market and interval (252 daily bars for stocks, 365 for crypto, and so on)."""
        if interval in ("1d", "D"):
            return self.trading_days
        if interval in ("1w", "W"):
            return 52.0
        if interval in ("1M", "1mo", "M"):
            return 12.0
        if interval in _INTERVAL_PER_DAY:
            return self.trading_days * _INTERVAL_PER_DAY[interval] * self.session_hours / 24.0
        raise ValueError(f"unknown interval {interval!r}")

    def verify(self) -> Verification:
        """Fetch the fixed sample for real (cache bypassed) and report exactly what came back."""
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ok, why = self.available()
        if not ok:
            return Verification(self.id, False, stamp, error=why)
        if not self.verify_spec:
            return Verification(self.id, False, stamp, error="adapter declares no verify_spec; nothing was tested")
        checks: list[dict[str, Any]] = []
        for spec in self.verify_spec:
            check = {k: spec.get(k) for k in ("symbol", "kind", "interval", "start", "end")}
            try:
                df = self.history(spec["symbol"], spec.get("kind", "bars"), spec.get("start"), spec.get("end"), spec.get("interval", "1d"), refresh=True)
                record = df.attrs["manifest"]
                check.update(rows=record["rows"], first_ts=record["first_ts"], last_ts=record["last_ts"], sha256=record["sha256"],
                             ok=record["rows"] >= int(spec.get("min_rows", 1)))
                if not check["ok"]:
                    check["error"] = f"only {record['rows']} rows; expected at least {spec.get('min_rows', 1)}"
            except Exception as exc:  # a failed real request is a result, recorded verbatim
                check.update(ok=False, rows=0, error=f"{type(exc).__name__}: {exc}"[:500])
            checks.append(check)
        return Verification(self.id, all(c["ok"] for c in checks), stamp, checks)


# ---- registry -------------------------------------------------------------------------------------------------
_ADAPTERS: dict[str, type[MarketAdapter]] = {}
_INSTANCES: dict[str, MarketAdapter] = {}
_IMPORT_ERRORS: dict[str, str] = {}
_loaded = False


def register(cls: type[MarketAdapter]) -> type[MarketAdapter]:
    if cls.id in _ADAPTERS and _ADAPTERS[cls.id] is not cls:
        raise ValueError(f"duplicate adapter id {cls.id!r}")
    _ADAPTERS[cls.id] = cls
    return cls


def load_all() -> dict[str, str]:
    """Import every module in `mqlab.adapters`. Returns {module: error} for modules that failed to import —
    an adapter whose optional dependency is missing is reported, not fatal."""
    global _loaded
    if not _loaded:
        package = importlib.import_module("mqlab.adapters")
        for info in pkgutil.iter_modules(package.__path__):
            if info.name.startswith("_") or info.name == "base":
                continue
            try:
                importlib.import_module(f"mqlab.adapters.{info.name}")
            except Exception:
                _IMPORT_ERRORS[info.name] = traceback.format_exc(limit=3)
        _loaded = True
    return dict(_IMPORT_ERRORS)


def adapter_ids() -> list[str]:
    load_all()
    return sorted(_ADAPTERS)


def get(adapter_id: str) -> MarketAdapter:
    load_all()
    if adapter_id not in _ADAPTERS:
        raise KeyError(f"no adapter {adapter_id!r}; available: {sorted(_ADAPTERS)}")
    if adapter_id not in _INSTANCES:
        _INSTANCES[adapter_id] = _ADAPTERS[adapter_id]()
    return _INSTANCES[adapter_id]


def split_id(instrument_id: str) -> tuple[str, str]:
    adapter_id, sep, symbol = instrument_id.partition(":")
    if not sep or not symbol:
        raise ValueError(f"instrument id must look like '<adapter>:<symbol>', got {instrument_id!r}")
    return adapter_id, symbol
