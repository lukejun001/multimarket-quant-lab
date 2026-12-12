"""Yahoo Finance chart data — stocks, ETFs, indices, spot FX and continuous futures. Daily bars, no key.

Source: the public chart endpoint (`query1.finance.yahoo.com/v8/finance/chart`), the same one the `yfinance`
library calls. Verified reachable on 2026-11-20. It is an unofficial endpoint with no service guarantee and
personal-use terms: fine for private research, and the registry records that it can change without notice.

Price conventions (important, and tested):
  * Yahoo's `close` is adjusted for SPLITS only; its `adjclose` is adjusted for splits AND dividends.
  * This adapter returns TOTAL-RETURN prices for research: open/high/low/close are all scaled by adjclose/close,
    so returns include dividends. The split-adjusted, dividend-unadjusted close is kept in `close_raw`.
  * `volume` is in shares or contracts (split-adjusted). Spot FX has no volume (0.0).
  * A daily bar is stamped at 00:00 UTC of its LOCAL trading date (Yahoo stamps the session open, which is
    13:30 or 14:30 UTC for New York depending on daylight saving).

Coverage is partial for some market types — see `limitations`.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

from mqlab.adapters._us_equity import us_stock_cost_model
from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType

BASE = "https://query1.finance.yahoo.com/v8/finance/chart"
_TYPES = {"EQUITY": MarketType.EQUITY, "ETF": MarketType.ETF, "INDEX": MarketType.INDEX, "CURRENCY": MarketType.FX, "FUTURE": MarketType.FUTURE,
          "MUTUALFUND": MarketType.ETF}
#: Contract multipliers (currency per 1.0 of quoted price) for the continuous futures Yahoo serves. Source: CME contract specifications.
FUTURES_MULTIPLIER = {"ES": 50.0, "NQ": 20.0, "YM": 5.0, "RTY": 50.0, "CL": 1000.0, "NG": 10000.0, "GC": 100.0, "SI": 5000.0, "HG": 25000.0,
                      "ZN": 1000.0, "ZB": 1000.0, "ZF": 1000.0, "ZT": 2000.0, "ZC": 50.0, "ZS": 50.0, "ZW": 50.0}
_FINANCIAL_FUTURES = {"ES", "NQ", "YM", "RTY", "ZN", "ZB", "ZF", "ZT"}
_HINDSIGHT = "chosen with hindsight (today's large, surviving names): survivorship bias flatters long-only results"


@register
class Yahoo(MarketAdapter):
    id = "yahoo"
    name = "Yahoo Finance daily bars (stocks, ETFs, indices, FX, continuous futures)"
    market_types = (MarketType.EQUITY, MarketType.ETF, MarketType.INDEX, MarketType.FX, MarketType.FUTURE)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    trading_days = 252.0
    session_hours = 6.5
    fidelity = "bars"
    limitations = {
        MarketType.INDEX: "index levels are reference series, not tradable instruments (trade them through an ETF or a future)",
        MarketType.FX: "indicative composite daily quotes with no volume or bid/ask; no liquidity constraint or rollover (swap) cost can be applied",
        MarketType.FUTURE: "continuous front-month series only, stitched by Yahoo WITHOUT roll adjustment: no individual contracts, no roll cost; "
                           "returns across roll dates include the calendar spread",
    }
    verify_spec = (
        {"symbol": "SPY", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 250},
        {"symbol": "AAPL", "kind": "bars", "interval": "1d", "start": "2020-08-01", "end": "2020-10-01", "min_rows": 40},
        {"symbol": "^GSPC", "kind": "bars", "interval": "1d", "start": "2020-03-01", "end": "2020-04-01", "min_rows": 22},
        {"symbol": "EURUSD=X", "kind": "bars", "interval": "1d", "start": "2022-09-01", "end": "2022-10-01", "min_rows": 20},
        {"symbol": "ES=F", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-03-01", "min_rows": 38},
    )
    research_universes = {
        "multi_asset_etfs": {"symbols": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ"], "interval": "1d",
                             "start": "2007-01-01", "end": "2026-11-01", "market_type": "etf"},
        "us_sector_etfs": {"symbols": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"], "interval": "1d",
                           "start": "2000-01-01", "end": "2026-11-01", "market_type": "etf"},
        "us_mega_caps": {"symbols": ["AAPL", "MSFT", "AMZN", "JPM", "XOM", "JNJ", "PG", "KO", "WMT", "UNH"], "interval": "1d",
                         "start": "2005-01-01", "end": "2026-11-01", "market_type": "equity", "note": _HINDSIGHT},
        "fx_majors": {"symbols": ["EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "JPY=X", "CAD=X", "CHF=X"], "interval": "1d",
                      "start": "2005-01-01", "end": "2026-11-01", "market_type": "fx"},
        "futures_majors": {"symbols": ["ES=F", "NQ=F", "ZN=F", "GC=F", "CL=F", "SI=F", "HG=F", "ZC=F"], "interval": "1d",
                           "start": "2002-01-01", "end": "2026-11-01", "market_type": "future"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.4)
        self._meta: dict[str, dict[str, Any]] = {}

    def _chart(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
        data = self.http.get_json(f"{BASE}/{quote(symbol, safe='')}", params={
            "period1": int(start.timestamp()), "period2": int(end.timestamp()), "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true"})
        result = (data.get("chart") or {}).get("result")
        if not result:
            raise ValueError(f"yahoo returned no data for {symbol!r}: {(data.get('chart') or {}).get('error')}")
        self._meta[symbol] = result[0]["meta"]
        return result[0]

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """Yahoo publishes no bid and ask. For a US stock or ETF the live top of book is Alpaca's when its keys are set
        ("source": "book"); otherwise, and whenever that market is closed, the last bar's close ("source": "last_bar")."""
        inst = self.instrument(symbol)
        if inst.market_type in (MarketType.EQUITY, MarketType.ETF) and inst.quote == "USD" and "." not in symbol:
            try:
                from mqlab import adapters
                quote = adapters.get("alpaca").live_quote(symbol)
                if quote.get("source") == "book":
                    return {**quote, "quoted_by": "alpaca"}
            except Exception:             # no Alpaca keys, or no answer: fall back to the last bar, and say so in the source
                pass
        return super().live_quote(symbol)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._meta:
            now = pd.Timestamp.now(tz="UTC")
            self._chart(symbol, now - pd.Timedelta(days=10), now)
        meta = self._meta[symbol]
        market_type = _TYPES.get(str(meta.get("instrumentType")), MarketType.OTHER)
        root = symbol.split("=")[0] if market_type is MarketType.FUTURE else ""
        is_index = market_type is MarketType.INDEX
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=market_type, name=str(meta.get("longName") or meta.get("shortName") or symbol),
            base=root or symbol, quote=str(meta.get("currency") or "USD"), multiplier=FUTURES_MULTIPLIER.get(root, 1.0),
            tick_size=0.01 if market_type in (MarketType.EQUITY, MarketType.ETF) else None,
            lot_size=1.0 if market_type in (MarketType.EQUITY, MarketType.ETF, MarketType.FUTURE) else None,
            settlement="none" if is_index else "cash" if market_type is MarketType.FUTURE else "physical", tradable=not is_index,
            meta={"exchange": meta.get("exchangeName"), "timezone": meta.get("exchangeTimezoneName"), "adjusted": "total return (splits and dividends)",
                  "yahoo_type": meta.get("instrumentType"), "continuous_contract": market_type is MarketType.FUTURE})

    def list_instruments(self, universe: str | None = None, **_: Any) -> list[Instrument]:
        """The symbols of the named research universe (all universes by default). Yahoo has no listing endpoint here;
        any valid Yahoo symbol can still be requested directly."""
        names = [universe] if universe else list(self.research_universes)
        return [self.instrument(s) for n in names for s in self.research_universes[n]["symbols"]]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("yahoo adapter serves daily bars only")
        now = pd.Timestamp.now(tz="UTC")
        start = start if start is not None else pd.Timestamp("1990-01-01", tz="UTC")
        end = min(end, now) if end is not None else now
        # Ask one day wider on each side: Yahoo stamps sessions in exchange-local time, and the bar's DATE decides membership.
        result = self._chart(symbol, start - pd.Timedelta(days=1), end + pd.Timedelta(days=1))
        stamps = result.get("timestamp") or []
        q = result["indicators"]["quote"][0]
        frame = pd.DataFrame({k: pd.array(q.get(k) or [None] * len(stamps), dtype="float64") for k in ("open", "high", "low", "close", "volume")})
        adj = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        frame["adjclose"] = pd.array(adj, dtype="float64") if adj else frame["close"]
        tz = result["meta"].get("exchangeTimezoneName") or "UTC"
        local = pd.to_datetime(stamps, unit="s", utc=True).tz_convert(tz)
        frame.index = pd.DatetimeIndex(local.tz_localize(None).normalize()).tz_localize("UTC").rename("ts")
        frame = frame.dropna(subset=["open", "high", "low", "close"])
        frame = frame[~frame.index.duplicated(keep="last")]
        session_end = ((result["meta"].get("currentTradingPeriod") or {}).get("regular") or {}).get("end")
        today = now.tz_convert(tz).tz_localize(None).normalize().tz_localize("UTC")
        if len(frame) and frame.index[-1] == today and (session_end is None or now.timestamp() < float(session_end)):
            frame = frame.iloc[:-1]                      # today's session is still open: that bar is not final
        frame = frame[(frame.index >= start.normalize()) & (frame.index < end.normalize() + (pd.Timedelta(0) if end == end.normalize() else pd.Timedelta(days=1)))]
        factor = (frame["adjclose"] / frame["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        out = pd.DataFrame({
            "open": frame["open"] * factor, "high": frame["high"] * factor, "low": frame["low"] * factor, "close": frame["adjclose"],
            "volume": frame["volume"].fillna(0.0), "close_raw": frame["close"]}, index=frame.index)
        # Guard against float noise after scaling so high/low still bound open/close.
        out["high"] = out[["open", "high", "close"]].max(axis=1)
        out["low"] = out[["open", "low", "close"]].min(axis=1)
        if result["meta"].get("instrumentType") == "FUTURE":
            out.attrs["allow_nonpositive"] = True        # real: front-month WTI settled at -$37.63 on 2020-04-20
        return out

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        mt = instrument.market_type
        if mt is MarketType.FUTURE:
            root = instrument.symbol.split("=")[0]
            per_contract = 2.25                          # broker commission plus exchange and regulatory fees, one side, typical CME contract
            return CostModel(
                fee_per_unit=per_contract / instrument.multiplier,   # the engine counts units of quoted price; one contract is `multiplier` units
                half_spread_bps=0.3 if root in _FINANCIAL_FUTURES else 1.5, slippage_bps=0.5, impact_coeff=0.006, max_participation=0.02,
                settlement="daily mark-to-market",
                notes="Fee: about $0.85 broker commission plus roughly $1.40 exchange/regulatory per contract (assumption, varies by contract). "
                      "Half-spread is about half a tick for liquid contracts (assumption). Margin and roll costs are NOT modelled: the series is a "
                      "continuous front month without roll adjustment.",
                sources=("https://www.interactivebrokers.com/en/pricing/commissions-futures.php", "https://www.cmegroup.com/company/clearing-fees.html"))
        if mt is MarketType.FX:
            return CostModel(
                fee_bps=0.2, min_fee=2.0, half_spread_bps=0.5, slippage_bps=0.2, settlement="T+2",
                notes="Fee: 0.2 bp of trade value with a $2 minimum (published broker tier). Half-spread 0.5 bp is an assumption for majors. "
                      "Overnight rollover (the interest-rate differential) is NOT charged, so carry is missing from FX results.",
                sources=("https://www.interactivebrokers.com/en/pricing/commissions-spot-currencies.php",))
        if mt is MarketType.INDEX:
            return CostModel(notes="Reference series: not tradable, so no costs apply. Trade the matching ETF or future instead.")
        model = us_stock_cost_model(mt is MarketType.ETF)        # the broker named in lab.toml, as for every other US stock source
        return model.with_(notes=model.notes + " Prices are total-return, so dividends are received in full (no withholding tax).")
