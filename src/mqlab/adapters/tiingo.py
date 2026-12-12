"""Tiingo end-of-day prices — US stocks and ETFs, daily bars back to the 1960s for old listings, with explicit
split and dividend fields. Needs a free key (TIINGO_API_KEY), sent in the Authorization header, never in the URL.

Source: https://api.tiingo.com/tiingo/daily (documented at https://www.tiingo.com/documentation/end-of-day).
Verified with a real key on 2026-12-03.

Price conventions (tested):
  * open/high/low/close are Tiingo's ADJUSTED prices (splits and dividends): total-return, so holding earns the dividend.
  * `close_raw` is the price as traded that day; `div_cash` and `split_factor` are the day's corporate actions.
  * `volume` is split-adjusted shares. A bar is stamped 00:00 UTC of its trading date.

Free plan limits (the reason this adapter is "partial"): 500 distinct symbols a month, 50 requests an hour, 1,000 a
day, end-of-day data only. The research universe is kept to ten symbols for that reason.
"""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import pandas as pd

from mqlab.adapters._us_equity import KNOWN_ETFS, session_is_final, us_stock_cost_model
from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.tiingo.com/tiingo/daily"
_PLAN = "free plan: end-of-day bars only, 500 distinct symbols a month and 50 requests an hour"


@register
class Tiingo(MarketAdapter):
    id = "tiingo"
    name = "Tiingo end-of-day prices (US stocks and ETFs, long history, explicit dividends and splits)"
    market_types = (MarketType.EQUITY, MarketType.ETF)
    source_url = BASE
    access = "free_key"
    env_keys = ("TIINGO_API_KEY",)
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    fidelity = "bars"
    limitations = {MarketType.EQUITY: _PLAN, MarketType.ETF: _PLAN}
    verify_spec = (
        {"symbol": "SPY", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 250},
        {"symbol": "AAPL", "kind": "bars", "interval": "1d", "start": "2020-08-01", "end": "2020-10-01", "min_rows": 40},
        {"symbol": "KO", "kind": "bars", "interval": "1d", "start": "1987-10-01", "end": "1987-11-01", "min_rows": 20},
    )
    research_universes = {
        "long_history": {"symbols": ["SPY", "KO", "PG", "JNJ", "XOM", "IBM", "GE", "MMM", "CAT", "WMT"], "interval": "1d",
                         "start": "1993-02-01", "end": "2026-11-01", "market_type": "equity",
                         "note": "names that existed in 1993 and still trade: survivorship bias flatters long-only results"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.5)
        self._meta: dict[str, dict[str, Any]] = {}

    def _get(self, path: str, **params: Any) -> Any:
        self.require()
        return self.http.get_json(f"{BASE}/{path}", params=params, headers={"Authorization": "Token " + os.environ["TIINGO_API_KEY"]})

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._meta:
            self._meta[symbol] = self._get(quote(symbol, safe=""))
        meta = self._meta[symbol]
        etf = symbol.upper() in KNOWN_ETFS
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.ETF if etf else MarketType.EQUITY, name=str(meta.get("name") or symbol),
                          base=symbol, quote="USD", tick_size=0.01, lot_size=1.0, settlement="physical",
                          meta={"exchange": meta.get("exchangeCode"), "first_date": meta.get("startDate"), "last_date": meta.get("endDate"),
                                "adjusted": "total return (splits and dividends); close_raw is as traded"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """The research universe only (each distinct symbol counts against the plan's monthly allowance). Any ticker
        Tiingo covers, delisted ones included, can still be requested by symbol."""
        return [self.instrument(s) for s in self.research_universes["long_history"]["symbols"]]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval != "1d":
            raise ValueError("tiingo adapter serves daily bars only")
        now = pd.Timestamp.now(tz="UTC")
        start = start if start is not None else pd.Timestamp("1962-01-01", tz="UTC")
        last = (min(end, now) if end is not None else now) - pd.Timedelta(seconds=1)      # `end` is exclusive, Tiingo's endDate inclusive
        rows = self._get(f"{quote(symbol, safe='')}/prices", startDate=start.strftime("%Y-%m-%d"), endDate=last.strftime("%Y-%m-%d"), format="json")
        if not isinstance(rows, list):
            raise ValueError(f"tiingo returned no price list for {symbol!r}: {str(rows)[:200]}")
        frame = pd.DataFrame(rows, columns=["date", "close", "adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume", "divCash", "splitFactor"])
        out = pd.DataFrame({"open": frame["adjOpen"], "high": frame["adjHigh"], "low": frame["adjLow"], "close": frame["adjClose"],
                            "volume": frame["adjVolume"].fillna(0.0), "close_raw": frame["close"], "div_cash": frame["divCash"],
                            "split_factor": frame["splitFactor"]}).astype("float64")
        out.index = to_utc_index(frame["date"]).normalize()
        out = out.dropna(subset=["open", "high", "low", "close"])
        out["high"] = out[["open", "high", "close"]].max(axis=1)        # adjustment rounding must not leave high/low inside open/close
        out["low"] = out[["open", "low", "close"]].min(axis=1)
        if len(out) and not session_is_final(out.index[-1], now):
            out = out.iloc[:-1]                                         # today's bar before the close is not final
        return out

    def cost_model(self, instrument: Instrument) -> CostModel:
        return us_stock_cost_model(instrument.market_type is MarketType.ETF)
