"""Hyperliquid perpetual swaps — public info API, no key. Bars AND the venue's real hourly funding payments.

Source: POST https://api.hyperliquid.xyz/info (`candleSnapshot`, `fundingHistory`, `meta`, `l2Book`).
Verified reachable from the US on 2026-11-20 (data only; this project never trades).

Things the API does that the adapter handles:
  * Daily candles go back to 2020, but bars before the venue listed the contract have zero volume and zero trades
    (index-derived prints). Those are dropped: only bars with real trades are returned.
  * Only the most recent ~5000 candles exist per interval, so intraday history is short (1h: about 7 months).
  * `fundingHistory` returns 500 rows per call (hourly payments, from 2023-05-12); the adapter pages through it.
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

URL = "https://api.hyperliquid.xyz/info"
_MAJORS = ("BTC", "ETH", "SOL", "DOGE", "XRP", "AVAX", "LINK", "BNB")
_INTERVALS = ("1d", "1h", "4h", "15m")


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


@register
class Hyperliquid(MarketAdapter):
    id = "hyperliquid"
    name = "Hyperliquid perpetuals"
    market_types = (MarketType.CRYPTO_PERP,)
    source_url = URL
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.FUNDING)
    intervals = _INTERVALS
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    verify_spec = (
        {"symbol": "BTC", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2025-01-01", "min_rows": 366},
        {"symbol": "ETH", "kind": "funding", "interval": "native", "start": "2024-06-01", "end": "2024-06-15", "min_rows": 330},
    )
    research_universes = {
        "majors": {"symbols": ["BTC", "ETH", "SOL", "DOGE", "XRP", "AVAX"], "interval": "1d", "start": "2023-07-01", "end": "2026-11-01"},
        "btc_eth": {"symbols": ["BTC", "ETH"], "interval": "1d", "start": "2023-07-01", "end": "2026-11-01"},
        "btc_eth_1h": {"symbols": ["BTC", "ETH"], "interval": "1h", "start": "2025-06-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.1)   # info requests weigh ~20 against a 1200/minute budget
        self._meta: dict[str, dict[str, Any]] = {}

    def _post(self, payload: dict[str, Any]) -> Any:
        return self.http.post_json(URL, payload)

    # ---- instruments --------------------------------------------------------------------------------------
    def _universe(self) -> dict[str, dict[str, Any]]:
        if not self._meta:
            self._meta = {u["name"]: u for u in self._post({"type": "meta"})["universe"]}
        return self._meta

    def instrument(self, symbol: str) -> Instrument:
        info = self._universe().get(symbol)
        if info is None:
            raise KeyError(f"hyperliquid has no perpetual named {symbol!r}")
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.CRYPTO_PERP, name=f"{symbol}-USD perpetual", base=symbol, quote="USDC",
                          multiplier=1.0, lot_size=10.0 ** -int(info["szDecimals"]), min_notional=10.0, settlement="cash",
                          meta={"max_leverage": info.get("maxLeverage"), "funding_interval_hours": 1, "delisted": bool(info.get("isDelisted"))})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """A curated set of majors by default; `all=True` lists every live perpetual."""
        names = [n for n, u in self._universe().items() if not u.get("isDelisted")] if all else list(_MAJORS)
        return [self.instrument(n) for n in names]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        if kind is DataKind.FUNDING:
            return self._funding(symbol, start if start is not None else end - pd.Timedelta(days=30), end)
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {list(_INTERVALS)}")
        start = start if start is not None else pd.Timestamp("2020-01-01", tz="UTC")
        rows = self._post({"type": "candleSnapshot", "req": {"coin": symbol, "interval": interval, "startTime": _ms(start), "endTime": _ms(end) - 1}})
        now_ms = int(time.time() * 1000)
        rows = [r for r in rows if int(r["T"]) < now_ms and int(r["n"]) > 0]     # completed bars with real trades only
        return pd.DataFrame({
            "open": [float(r["o"]) for r in rows], "high": [float(r["h"]) for r in rows], "low": [float(r["l"]) for r in rows],
            "close": [float(r["c"]) for r in rows], "volume": [float(r["v"]) for r in rows], "trades": [int(r["n"]) for r in rows],
        }, index=to_utc_index([int(r["t"]) for r in rows], unit="ms"))

    def _funding(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly funding payments in [start, end): `rate` is the fraction of notional longs paid for that hour."""
        cursor, end_ms, rows = _ms(start), _ms(end), []
        while cursor < end_ms:
            batch = self._post({"type": "fundingHistory", "coin": symbol, "startTime": cursor, "endTime": end_ms - 1})
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1]["time"]) + 1
            if len(batch) < 500:
                break
        frame = pd.DataFrame({"rate": [float(r["fundingRate"]) for r in rows], "premium": [float(r["premium"]) for r in rows]},
                             index=to_utc_index([int(r["time"]) for r in rows], unit="ms"))
        frame.attrs["allow_nonpositive"] = True
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        bids, asks = self._post({"type": "l2Book", "coin": symbol})["levels"]
        return {"bid": float(bids[0]["px"]), "ask": float(asks[0]["px"]), "bid_size": float(bids[0]["sz"]), "ask_size": float(asks[0]["sz"]),
                "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        tight = instrument.symbol in ("BTC", "ETH")
        return CostModel(
            fee_bps=4.5,                                # base-tier perp taker 0.045 %
            half_spread_bps=0.5 if tight else 2.5,      # assumption; BTC/ETH books are usually one tick wide
            slippage_bps=1.0,
            impact_coeff=0.015,                         # sqrt law, Y = 0.5, ~3 % daily volatility
            max_participation=0.05,
            has_funding=True,                           # engine charges the venue's real hourly funding series
            settlement="continuous (USDC-margined)",
            notes="Taker fills assumed. Funding is the venue's real hourly series. Margin, leverage limits and liquidation are NOT simulated by the "
                  "bar engine: a position is only ever closed by the strategy or by the account reaching zero.",
            sources=("https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees", "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding"))
