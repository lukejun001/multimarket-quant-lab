"""Massive (formerly Polygon.io) aggregates — US stocks and ETFs, daily and intraday bars. Needs a free key
(MASSIVE_API_KEY), sent as a Bearer header.

Source: https://api.massive.com/v2/aggs (the same API as api.polygon.io). Verified with a real key on 2026-12-03.

What the free plan really gives (the reason this adapter is "partial"): the most recent TWO YEARS only (an older
date answers "Your plan doesn't include this data timeframe"), 5 requests a minute, end-of-day delay. The verify
window below is therefore a fixed window inside those two years and will fall out of range around mid-2027.

Conventions (tested):
  * `adjusted=true`: prices are adjusted for SPLITS only, not dividends (unlike the tiingo and alpaca adapters, so
    long holding periods understate return by the dividend yield).
  * A daily bar is stamped 00:00 UTC of its New York trading date; an intraday bar at its start in UTC, regular
    session only.
"""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import pandas as pd

from mqlab.adapters._us_equity import KNOWN_ETFS, regular_hours, session_dates, session_is_final, us_stock_cost_model
from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.massive.com"
_SPAN = {"1d": (1, "day", 1440), "1h": (1, "hour", 60), "15m": (15, "minute", 15), "5m": (5, "minute", 5), "1m": (1, "minute", 1)}
_PLAN = "free plan: only the most recent two years, 5 requests a minute, end-of-day delay; prices adjusted for splits but not dividends"


@register
class Massive(MarketAdapter):
    id = "massive"
    name = "Massive / Polygon.io aggregates (US stocks and ETFs, two years of daily and intraday bars on the free plan)"
    market_types = (MarketType.EQUITY, MarketType.ETF)
    source_url = BASE + "/v2/aggs"
    access = "free_key"
    env_keys = ("MASSIVE_API_KEY",)
    kinds = (DataKind.BARS,)
    intervals = ("1d", "1h", "15m", "5m", "1m")
    fidelity = "bars"
    limitations = {MarketType.EQUITY: _PLAN, MarketType.ETF: _PLAN}
    verify_spec = (
        {"symbol": "SPY", "kind": "bars", "interval": "1d", "start": "2025-06-01", "end": "2025-09-01", "min_rows": 62},
        {"symbol": "AAPL", "kind": "bars", "interval": "1h", "start": "2025-06-02", "end": "2025-06-07", "min_rows": 35},
    )
    research_universes = {}        # two years of history is too short for the judge's walk-forward and holdout to mean much

    def __init__(self) -> None:
        self.http = Http(min_interval_s=13.0, timeout_s=60.0)      # 5 requests a minute
        self._meta: dict[str, dict[str, Any]] = {}

    def _get(self, url: str, **params: Any) -> Any:
        self.require()
        return self.http.get_json(url, params=params or None, headers={"Authorization": "Bearer " + os.environ["MASSIVE_API_KEY"]})

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._meta:
            self._meta[symbol] = self._get(f"{BASE}/v3/reference/tickers/{quote(symbol, safe='')}").get("results") or {}
        meta = self._meta[symbol]
        etf = str(meta.get("type") or "").upper() in ("ETF", "ETN", "ETV") or symbol.upper() in KNOWN_ETFS
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.ETF if etf else MarketType.EQUITY, name=str(meta.get("name") or symbol),
                          base=symbol, quote=str(meta.get("currency_name") or "usd").upper(), tick_size=0.01, lot_size=1.0, settlement="physical",
                          meta={"exchange": meta.get("primary_exchange"), "type": meta.get("type"), "listed": meta.get("list_date"),
                                "adjusted": "splits only (dividends are NOT included)"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """SPY and AAPL, the verified symbols (each lookup costs one of five requests a minute). Any US ticker can be requested directly."""
        return [self.instrument(s) for s in ("SPY", "AAPL")]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval not in _SPAN:
            raise ValueError(f"massive adapter serves bars at {self.intervals}")
        multiplier, span, minutes = _SPAN[interval]
        now = pd.Timestamp.now(tz="UTC")
        start = start if start is not None else now - pd.Timedelta(days=720)
        end = min(end, now) if end is not None else now
        last = end - pd.Timedelta(milliseconds=1)
        url = f"{BASE}/v2/aggs/ticker/{quote(symbol, safe='')}/range/{multiplier}/{span}/{int(start.timestamp() * 1000)}/{int(last.timestamp() * 1000)}"
        rows, params = [], {"adjusted": "true", "sort": "asc", "limit": 50000}
        while url:
            page = self._get(url, **params)
            if page.get("status") not in ("OK", "DELAYED"):
                raise ValueError(f"massive: {page.get('status')}: {page.get('message') or page.get('error')}")
            rows.extend(page.get("results") or [])
            url, params = page.get("next_url"), {}             # the continuation URL carries its own query
        frame = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
        out = frame.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}).drop(columns="t").astype("float64")
        out.index = to_utc_index(frame["t"], unit="ms")
        if interval == "1d":
            out.index = session_dates(out.index)
            if len(out) and not session_is_final(out.index[-1], now):
                out = out.iloc[:-1]
            return out[(out.index >= start.normalize()) & (out.index < end)]
        out = out[regular_hours(out.index, minutes).to_numpy()]
        return out[(out.index >= start) & (out.index + pd.Timedelta(minutes=minutes) <= end)]

    def cost_model(self, instrument: Instrument) -> CostModel:
        return us_stock_cost_model(instrument.market_type is MarketType.ETF)
