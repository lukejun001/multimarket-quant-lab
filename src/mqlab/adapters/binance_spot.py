"""Binance spot (crypto) — public market data, no key.

Source: `data-api.binance.vision`, Binance's public market-data mirror. Verified reachable from the US on
2026-11-20, where `api.binance.com` itself answers HTTP 451 (geo-blocked). Data only: this is the global
Binance order book, which US residents cannot trade on, so results are research on that venue's prices.

Where the trades would be placed is `costs.crypto_spot` in lab.toml. "binance" charges this venue's own schedule.
"binance_us" keeps these prices (the two venues are arbitraged to within a few basis points) and charges what
Binance.US, which US residents in most states can use, would: its published fee and the cost of its much thinner
order book, measured on that book.

This module is also the REFERENCE ADAPTER: new adapters copy its shape (curated instrument list + live metadata,
paginated `fetch`, a sourced `cost_model`, a `verify_spec` of real requests, and `research_universes`).
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

from mqlab import settings
from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://data-api.binance.vision/api/v3"
_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "8h": 28_800_000,
       "1d": 86_400_000, "1w": 604_800_000}
_MAJORS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT")
_TIGHT = {"BTCUSDT", "ETHUSDT"}

US = "https://api.binance.us/api/v3"
VENUES = ("binance_us", "binance")
#: Binance.US fee page, read 2026-12-03: every spot pair except BNB/USD is 0 % maker and 0.019 % taker for an account
#: with no trading history (the taker rate only falls at $500M traded in 30 days).
BINANCE_US_TAKER_BPS = 1.9
#: MEASURED on Binance.US's own order book: what a marketable order costs beyond the fee, in basis points from the
#: mid-price (a buy and a sell averaged), by order size in dollars. Each figure is the 90th percentile of 30 samples
#: taken 42 seconds apart on 2026-12-03 20:44-21:07 UTC. That is ONE session: the book is thinner at other
#: hours and in fast markets, so `pipeline.cost_check` keeps comparing these with what the paper fills really saw.
#: A size is missing where the visible book could not always fill it. About 0.6 % of Binance's volume trades here.
BINANCE_US_BOOK_COST_BPS: dict[str, dict[int, float]] = {
    "BTCUSDT": {1_000: 4.49, 2_500: 6.2, 5_000: 6.68, 10_000: 7.9, 25_000: 12.25, 50_000: 18.05, 100_000: 23.5},
    "ETHUSDT": {1_000: 2.81, 2_500: 2.87, 5_000: 4.41, 10_000: 5.68, 25_000: 7.13, 50_000: 8.77, 100_000: 16.25},
    "SOLUSDT": {1_000: 5.49, 2_500: 6.05, 5_000: 6.7, 10_000: 7.83, 25_000: 9.49, 50_000: 11.29, 100_000: 14.43},
    "BNBUSDT": {1_000: 8.19, 2_500: 11.26, 5_000: 14.25, 10_000: 24.71, 25_000: 52.28},
    "XRPUSDT": {1_000: 4.62, 2_500: 5.09, 5_000: 5.79, 10_000: 6.3, 25_000: 7.85, 50_000: 10.21, 100_000: 13.63},
    "ADAUSDT": {1_000: 24.27, 2_500: 25.68, 5_000: 27.48, 10_000: 31.45},
    "DOGEUSDT": {1_000: 8.21, 2_500: 10.68, 5_000: 14.19, 10_000: 18.91, 25_000: 52.32, 50_000: 590.55},
    "LTCUSDT": {1_000: 8.76, 2_500: 10.81, 5_000: 13.74, 10_000: 18.89},
    "LINKUSDT": {1_000: 13.36, 2_500: 15.52, 5_000: 18.27, 10_000: 23.03, 25_000: 910.61, 50_000: 2407.77},
    "AVAXUSDT": {1_000: 11.91, 2_500: 14.92, 5_000: 19.9, 10_000: 133.38},
}
#: A symbol that was not measured is charged the worst measured figure at each size every symbol could fill.
_BINANCE_US_UNMEASURED = {size: max(row[size] for row in BINANCE_US_BOOK_COST_BPS.values())
                          for size in set.intersection(*(set(row) for row in BINANCE_US_BOOK_COST_BPS.values()))}


def binance_us_book_cost(symbol: str, dollars: float) -> float:
    """Measured cost beyond the fee, in bp, of a marketable order of `dollars` on Binance.US: the figure for the
    smallest measured size that covers it."""
    table = BINANCE_US_BOOK_COST_BPS.get(symbol, _BINANCE_US_UNMEASURED)
    for size in sorted(table):
        if dollars <= size:
            return table[size]
    raise ValueError(f"Binance.US: the {symbol} book was only deep enough to measure orders up to ${max(table):,}; a ${dollars:,.0f} order "
                     "is not modelled. Lower costs.account_size in lab.toml or set costs.crypto_spot to another venue.")


def _walk(levels: list[list[str]], dollars: float) -> float | None:
    """Average price paid taking `dollars` from one side of a book ([[price, size], ...], best first); None if too thin."""
    spent = bought = 0.0
    for price, size in levels:
        price, size = float(price), float(size)
        take = min(size, (dollars - spent) / price)
        spent, bought = spent + take * price, bought + take
        if spent >= dollars - 1e-9:
            return spent / bought
    return None


@register
class BinanceSpot(MarketAdapter):
    id = "binance_spot"
    name = "Binance spot (public data mirror)"
    market_types = (MarketType.CRYPTO_SPOT,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = tuple(_MS)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    verify_spec = (
        {"symbol": "BTCUSDT", "kind": "bars", "interval": "1d", "start": "2021-01-01", "end": "2024-01-01", "min_rows": 1090},
        {"symbol": "ETHUSDT", "kind": "bars", "interval": "1h", "start": "2024-03-01", "end": "2024-03-08", "min_rows": 160},
    )
    research_universes = {
        "majors": {"symbols": list(_MAJORS[:8]), "interval": "1d", "start": "2020-01-01", "end": "2026-11-01"},
        "btc_eth": {"symbols": ["BTCUSDT", "ETHUSDT"], "interval": "1d", "start": "2019-01-01", "end": "2026-11-01"},
        # Intraday: about 12,000 hourly bars each. More independent bets per month, so a forward test says something sooner.
        "btc_eth_1h": {"symbols": ["BTCUSDT", "ETHUSDT"], "interval": "1h", "start": "2025-06-01", "end": "2026-11-01"},
        "majors_1h": {"symbols": list(_MAJORS[:5]), "interval": "1h", "start": "2025-06-01", "end": "2026-11-01"},
        "btc_eth_15m": {"symbols": ["BTCUSDT", "ETHUSDT"], "interval": "15m", "start": "2026-05-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.15)
        self._info: dict[str, dict[str, Any]] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    def _exchange_info(self, symbol: str) -> dict[str, Any]:
        if symbol not in self._info:
            data = self.http.get_json(f"{BASE}/exchangeInfo", params={"symbol": symbol})
            self._info[symbol] = data["symbols"][0]
        return self._info[symbol]

    def instrument(self, symbol: str) -> Instrument:
        info = self._exchange_info(symbol)
        filters = {f["filterType"]: f for f in info.get("filters", [])}
        notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.CRYPTO_SPOT, name=f"{info['baseAsset']}/{info['quoteAsset']}",
            base=info["baseAsset"], quote=info["quoteAsset"],
            tick_size=float(filters["PRICE_FILTER"]["tickSize"]) if "PRICE_FILTER" in filters else None,
            lot_size=float(filters["LOT_SIZE"]["stepSize"]) if "LOT_SIZE" in filters else None,
            min_notional=float(notional["minNotional"]) if "minNotional" in notional else None,
            settlement="physical", meta={"status": info.get("status")})

    def list_instruments(self, all: bool = False, quote: str | None = None, **_: Any) -> list[Instrument]:
        """A curated set of liquid USDT pairs by default; `all=True` lists every trading pair from exchangeInfo."""
        if not all:
            return [self.instrument(s) for s in _MAJORS]
        out = []
        for info in self.http.get_json(f"{BASE}/exchangeInfo")["symbols"]:
            if info.get("status") == "TRADING" and (quote is None or info["quoteAsset"] == quote):
                self._info[info["symbol"]] = info
                out.append(self.instrument(info["symbol"]))
        return out

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Klines with open time in [start, end). Only completed bars are returned."""
        if interval not in _MS:
            raise ValueError(f"interval must be one of {list(_MS)}")
        step, now_ms = _MS[interval], int(time.time() * 1000)
        end_ms = min(int(end.timestamp() * 1000) if end is not None else now_ms, now_ms)
        cursor = int(start.timestamp() * 1000) if start is not None else end_ms - 1000 * step
        rows: list[list[Any]] = []
        while cursor < end_ms:
            batch = self.http.get_json(f"{BASE}/klines", params={"symbol": symbol, "interval": interval, "startTime": cursor, "endTime": end_ms - 1, "limit": 1000})
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) + step
            if len(batch) < 1000:
                break
        rows = [r for r in rows if int(r[6]) < now_ms and int(r[0]) < end_ms]   # close time in the past: the bar is final
        frame = pd.DataFrame({
            "open": [float(r[1]) for r in rows], "high": [float(r[2]) for r in rows], "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows], "volume": [float(r[5]) for r in rows],
            "quote_volume": [float(r[7]) for r in rows], "trades": [int(r[8]) for r in rows],
        }, index=to_utc_index([int(r[0]) for r in rows], unit="ms"))
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        book = self.http.get_json(f"{BASE}/ticker/bookTicker", params={"symbol": symbol})
        return {"bid": float(book["bidPrice"]), "ask": float(book["askPrice"]), "bid_size": float(book["bidQty"]), "ask_size": float(book["askQty"]),
                "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "book"}

    def fill_quote(self, symbol: str, quantity: float) -> dict[str, Any]:
        """On Binance.US an order moves the price: quote this venue's mid, widened by what an order of this size costs on
        the Binance.US book right now (its own book walked, relative to its own mid)."""
        quote = self.live_quote(symbol)
        if settings.get("costs", "crypto_spot") != "binance_us":
            return quote
        mid = (quote["bid"] + quote["ask"]) / 2.0
        dollars = abs(quantity) * mid
        try:
            book = self.http.get_json(f"{US}/depth", params={"symbol": symbol, "limit": 1000})
            us_mid = (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2.0
            buy, sell = _walk(book["asks"], dollars), _walk(book["bids"], dollars)
        except Exception:                 # Binance.US did not answer: charge the measured table instead, and say so
            book = None
        if book is None:
            cost, source = binance_us_book_cost(symbol, dollars) / 1e4, "measured_table"
        elif buy is None or sell is None:
            raise ValueError(f"Binance.US: the visible {symbol} book cannot fill a ${dollars:,.0f} order")
        else:
            cost, source = max((buy - sell) / (2.0 * us_mid), 0.0), "book"
        return {**quote, "bid": mid * (1 - cost), "ask": mid * (1 + cost), "source": source, "venue": "binance_us", "order_usd": dollars}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        venue = settings.get("costs", "crypto_spot")
        if venue == "binance_us":
            size = float(settings.get("costs", "account_size"))
            return CostModel(
                fee_bps=BINANCE_US_TAKER_BPS,
                half_spread_bps=binance_us_book_cost(instrument.symbol, size),    # spread AND depth, for an order of the whole account
                slippage_bps=1.0,
                impact_coeff=0.0,                           # the measured book cost above is the impact, so the formula is not added on top
                max_participation=0.05,
                settlement="T+0",
                notes=f"Venue: Binance.US. Fee is its published taker rate for a new account (0.019 %; resting orders are free but are not "
                      f"modelled, since a backtest cannot know whether they would fill). The half-spread is MEASURED on the Binance.US book "
                      f"for one marketable order of ${size:,.0f} (costs.account_size), spread and depth together, from one session: see "
                      f"BINANCE_US_BOOK_COST_BPS. Slippage of 1 bp for the price moving between decision and fill is an assumption. Prices and "
                      f"bar volumes are Binance's, which trades about 160 times as much, so the liquidity cap here is far too loose for this "
                      f"venue: do not read a result as valid above the account size it was run at. Binance.US is closed to residents of some "
                      f"states (New York and Texas among them when this was written).",
                sources=("https://www.binance.us/fees", f"{US}/depth"))
        if venue != "binance":
            raise ValueError(f"lab.toml: costs.crypto_spot must be one of {VENUES}, not {venue!r}")
        tight = instrument.symbol in _TIGHT
        return CostModel(
            fee_bps=10.0,                               # base-tier taker 0.10 % (no BNB discount, no VIP tier)
            half_spread_bps=0.5 if tight else 2.0,      # majors quote ~1 tick wide; assumption, not measured per bar
            slippage_bps=1.0,
            impact_coeff=0.015,                         # sqrt law with Y = 0.5 and ~3 % daily volatility
            max_participation=0.05,                     # never assume more than 5 % of a bar's traded volume
            settlement="T+0",
            notes="Taker fills assumed. Spread and impact are stated assumptions; the fee is the published base tier.",
            sources=("https://www.binance.com/en/fee/schedule",))
