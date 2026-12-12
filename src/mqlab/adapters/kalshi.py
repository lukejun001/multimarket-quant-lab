"""Kalshi event contracts — public market-data API, no key. Bars, real bid/ask quotes, trades and settled events.

Source: `https://api.elections.kalshi.com/trade-api/v2` (keyless GETs; verified reachable from the US on 2026-11-20).
Kalshi is a CFTC-regulated exchange open to US individuals. This adapter reads data only; it never trades.

A market (contract) is binary: one YES contract pays $1.00 if the outcome happens, else $0.00. Prices are dollars
per contract in (0, 1). Buying NO at `1 - yes_bid` is the same trade as selling YES at the bid.

What the API does, and how the adapter handles it:
  * Two tiers. Markets settled before a rolling cutoff (`/historical/cutoff`, about two months back) live only under
    `/historical/*`; newer ones under `/markets/*`. Field names differ (`close_dollars` / `volume_fp` versus `close` /
    `volume`; older payloads used integer cents). Both tiers and all three spellings are parsed.
  * Candles (1 minute / 1 hour / 1 day) carry trade-price OHLC, volume in contracts, open interest AND the YES
    bid/ask. A candle exists when something happened in the period; a period with quote changes but no trade has
    quotes and no trade prices. BARS therefore contain only periods with trades; QUOTES contain every candle.
    A missing candle means nothing changed (the next candle opens at the previous close; a test checks this).
  * A YES bid of 0.00 means "no bid" and a YES ask of 1.00 means "no ask" (the book is emptied at close).
    QUOTES keep those values and flag them (`has_bid`, `has_ask`); EVENTS turn them into NaN = "no quote".
  * Daily candles end at midnight US Eastern (04:00 or 05:00 UTC). A daily bar is stamped at 00:00 UTC of that
    Eastern calendar day. Intraday bars are stamped at their true start; QUOTES at the candle END (when the
    closing quote was observed).
  * TRADES: one taker order that sweeps several resting orders prints several fills with one timestamp. They are
    merged into one row per timestamp (size summed, price = VWAP, `fills` = how many), so volume is exact.
  * When a market has resolved and the requested window reaches its settlement, BARS end with one extra row at the
    settlement time whose OHLC is the settlement value (1.0 or 0.0), volume 0, `is_settlement=True`, so the bar
    engine settles positions at the real payoff. (A 0.0 settlement sets `attrs["allow_nonpositive"]`.)

EVENTS (`fetch(series_ticker, DataKind.EVENTS, start, end, interval=<horizon>)`): one row per settled market of the
series whose close time is in [start, end). `interval` is the horizon before close, e.g. "12h". The bet is placed
at `entry_ts` = (close_time - horizon) floored to the hour, at the closing quote of the last hourly candle that
ended at or before `entry_ts` (looked for up to 24 h back): `price` = the real YES ask, `yes_bid` the real bid
(`no_ask` = 1 - bid is the real cost of the NO side). Nothing later than `entry_ts` is used for the quote, the
volume or the open interest. `payoff` is the recorded settlement value.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.elections.kalshi.com/trade-api/v2"
_PERIOD_MIN = {"1m": 1, "1h": 60, "1d": 1440}
_MAX_CANDLES = 4000            # the API refuses more than 5000 candles per request
_QUOTE_LOOKBACK = pd.Timedelta(hours=24)
_SERIES = ("KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXINX", "KXFEDDECISION", "KXFED")   # liquid recurring series (curated)
_DEFAULT_SERIES = "KXHIGHNY"

#: Taker fee coefficient: fee = ceil(0.07 x contracts x P x (1 - P)). See `kalshi_fee`.
TAKER_RATE = 0.07
#: Maker fee as a share of the taker fee on series whose `fee_type` has maker fees (0.5 for "combo" maker fees).
MAKER_SHARE = {"quadratic_with_maker_fees": 0.25, "quadratic_with_combo_maker_fees": 0.5}
FEE_SOURCES = (
    "https://kalshi.com/docs/kalshi-fee-schedule.pdf",
    "https://docs.kalshi.com/getting_started/fee_rounding",
    "https://docs.kalshi.com/api-reference/market/get-series",
    "https://help.kalshi.com/trading/fees",
)


def kalshi_fee(price: float, quantity: float, *, multiplier: float = 1.0, maker_share: float | None = None, precision: float = 0.01) -> float:
    """Kalshi's trading fee in dollars for ONE order of `quantity` contracts at `price` dollars.

    Taker: 0.07 x multiplier x quantity x price x (1 - price), rounded UP to `precision` (a cent). Maker fills on
    series with maker fees pay `maker_share` (0.25, or 0.5 for combo maker fees) of that; elsewhere makers pay nothing.
    The product is rounded to 6 decimals before the ceil: in floating point 0.07 * 100 * 0.25 * 100 is
    175.00000000000003 cents and a bare ceil would charge 176.
    """
    if quantity == 0 or not 0.0 < price < 1.0:
        return 0.0
    raw = TAKER_RATE * multiplier * abs(quantity) * price * (1.0 - price) * (1.0 if maker_share is None else maker_share)
    return round(math.ceil(round(raw / precision, 6)) * precision, 6)


def _ts(value: Any) -> pd.Timestamp:
    if value in (None, ""):
        return pd.NaT
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _epoch(stamp: pd.Timestamp) -> int:
    return int(stamp.timestamp())


def _dollars(obj: dict[str, Any] | None, key: str) -> float:
    """A price in dollars from whichever spelling the payload uses: `<key>_dollars` ("0.4500"), `<key>` as a
    dollar string (historical tier), or `<key>` as integer cents (older API versions). Missing -> NaN."""
    if not obj:
        return float("nan")
    value = obj.get(f"{key}_dollars")
    if value is None:
        value = obj.get(key)
        if isinstance(value, bool) or value is None:
            return float("nan")
        if isinstance(value, int) or (isinstance(value, float) and value > 1.0):
            return float(value) / 100.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _count(obj: dict[str, Any], key: str) -> float:
    """A contract count from `<key>_fp` (fixed-point string) or `<key>`. Missing -> NaN."""
    value = obj.get(f"{key}_fp", obj.get(key))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _candle(raw: dict[str, Any]) -> dict[str, Any]:
    price, bid, ask = raw.get("price") or {}, raw.get("yes_bid") or {}, raw.get("yes_ask") or {}
    return {"end": int(raw["end_period_ts"]), "open": _dollars(price, "open"), "high": _dollars(price, "high"), "low": _dollars(price, "low"),
            "close": _dollars(price, "close"), "previous": _dollars(price, "previous"), "volume": _count(raw, "volume"),
            "open_interest": _count(raw, "open_interest"), "bid": _dollars(bid, "close"), "ask": _dollars(ask, "close"),
            "bid_open": _dollars(bid, "open"), "ask_open": _dollars(ask, "open"),
            "bid_low": _dollars(bid, "low"), "bid_high": _dollars(bid, "high"), "ask_low": _dollars(ask, "low"), "ask_high": _dollars(ask, "high")}


def _payoff(market: dict[str, Any]) -> float:
    """Settlement value of one YES contract in [0, 1]; NaN while unresolved."""
    result = str(market.get("result") or "").lower()
    if not result:
        return float("nan")
    value = _dollars(market, "settlement_value")
    return value if value == value else {"yes": 1.0, "no": 0.0}.get(result, float("nan"))


@register
class Kalshi(MarketAdapter):
    id = "kalshi"
    name = "Kalshi event contracts (public market data)"
    market_types = (MarketType.PREDICTION,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.QUOTES, DataKind.TRADES, DataKind.EVENTS)
    intervals = tuple(_PERIOD_MIN)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "quotes"
    limitations = {MarketType.PREDICTION: (
        "Bid/ask is top-of-book at each candle close only: no depth and no size at the quote, so how much could be filled at the ask is "
        "unknown and is capped by a volume proxy (a share of the contracts traded in the 24 h before entry). EVENTS enter at an hourly "
        "candle close measured back from the recorded close time, which for markets that closed early was not known in advance. BARS are "
        "last-trade prices (add a spread if you trade them). No historical order book; maker fills and early exits are not simulated.")}
    verify_spec = (
        {"symbol": "KXHIGHNY", "kind": "events", "interval": "12h", "start": "2026-03-01", "end": "2026-03-05", "min_rows": 24},
        {"symbol": "KXFEDDECISION-25SEP-C25", "kind": "bars", "interval": "1d", "start": "2025-08-01", "end": "2025-09-19", "min_rows": 40},
        {"symbol": "KXHIGHNY-26MAR02-B32.5", "kind": "quotes", "interval": "1h", "start": "2026-03-01", "end": "2026-03-04", "min_rows": 30},
    )
    research_universes = {
        "fed_decision_sep2025": {"symbols": ["KXFEDDECISION-25SEP-C25", "KXFEDDECISION-25SEP-H0", "KXFEDDECISION-25SEP-C26"],
                                 "interval": "1d", "start": "2025-06-01", "end": "2025-09-19"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.25)      # unauthenticated limits are unpublished: stay well under a few requests a second
        self._markets: dict[str, dict[str, Any]] = {}
        self._series_info: dict[str, dict[str, Any]] = {}
        self._cutoff: pd.Timestamp | None = None

    # ---- raw access ---------------------------------------------------------------------------------------
    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        return self.http.get_json(f"{BASE}{path}", params={k: v for k, v in params.items() if v is not None})

    def _historical_cutoff(self) -> pd.Timestamp:
        """Markets settled before this time are served only by the `/historical/*` endpoints."""
        if self._cutoff is None:
            self._cutoff = _ts(self._get("/historical/cutoff")["market_settled_ts"])
        return self._cutoff

    def _market(self, ticker: str) -> dict[str, Any]:
        if ticker not in self._markets:
            for prefix in ("/markets/", "/historical/markets/"):
                try:
                    self._markets[ticker] = self._get(prefix + ticker)["market"]
                    break
                except HttpError as exc:
                    if exc.status != 404:
                        raise
            else:
                raise KeyError(f"kalshi has no market with ticker {ticker!r} (live or historical tier)")
        return self._markets[ticker]

    def _series_ticker(self, market: dict[str, Any]) -> str:
        if market.get("series_ticker"):
            return market["series_ticker"]
        event = market.get("event_ticker") or market["ticker"]
        guess = event.split("-")[0]
        if guess not in self._series_info:
            try:
                self._series(guess)
            except HttpError as exc:
                if exc.status != 404:
                    raise
                guess = self._get(f"/events/{event}")["event"]["series_ticker"]
        market["series_ticker"] = guess
        return guess

    def _series(self, series_ticker: str) -> dict[str, Any]:
        if series_ticker not in self._series_info:
            self._series_info[series_ticker] = self._get(f"/series/{series_ticker}")["series"]
        return self._series_info[series_ticker]

    def _list_markets(self, *, series_ticker: str | None = None, event_ticker: str | None = None, status: str | None = None,
                      start: pd.Timestamp | None = None, end: pd.Timestamp | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Markets of a series or event, newest close first, with close time in [start, end). Both tiers, de-duplicated."""
        if not series_ticker and not event_ticker:
            raise ValueError("give a series_ticker or an event_ticker")
        scope = {"event_ticker": event_ticker} if event_ticker else {"series_ticker": series_ticker}
        found: dict[str, dict[str, Any]] = {}

        def keep(market: dict[str, Any]) -> None:
            close = _ts(market.get("close_time"))
            if (start is None or close >= start) and (end is None or close < end):
                if series_ticker:
                    market["series_ticker"] = series_ticker
                found.setdefault(market["ticker"], market)

        cursor = None
        for _ in range(60):                                             # live tier: filtered by the server
            page = self._get("/markets", **scope, status=status, limit=1000, cursor=cursor,
                             min_close_ts=None if start is None else _epoch(start), max_close_ts=None if end is None else _epoch(end))
            for market in page.get("markets", []):
                keep(market)
            cursor = page.get("cursor")
            if not cursor or not page.get("markets") or (limit and len(found) >= limit):
                break
        wants_settled = status in (None, "settled")
        if wants_settled and not (limit and len(found) >= limit) and (start is None or start < self._historical_cutoff()):
            cursor = None
            for _ in range(60):                                         # historical tier: no date filter, newest first
                page = self._get("/historical/markets", **scope, limit=1000, cursor=cursor)
                batch = page.get("markets", [])
                for market in batch:
                    keep(market)
                cursor = page.get("cursor")
                closes = [_ts(m.get("close_time")) for m in batch]
                if not cursor or not batch or (limit and len(found) >= limit) or (start is not None and max(closes) < start):
                    break
        out = sorted(found.values(), key=lambda m: (m.get("close_time") or "", m["ticker"]), reverse=True)
        for market in out:
            self._markets.setdefault(market["ticker"], market)
        return out[:limit] if limit else out

    def _candles(self, ticker: str, lo: pd.Timestamp, hi: pd.Timestamp, period_min: int) -> list[dict[str, Any]]:
        """Candles whose period ends in [lo, hi], oldest first, from whichever tier holds the market."""
        tiers = ("historical", "live") if hi <= self._historical_cutoff() else ("live", "historical")
        step = _MAX_CANDLES * period_min * 60
        for tier in tiers:
            rows: list[dict[str, Any]] = []
            cursor, stop, found = _epoch(lo), _epoch(hi), True
            while cursor <= stop and found:
                upto = min(cursor + step, stop)
                params = {"start_ts": cursor, "end_ts": upto, "period_interval": period_min}
                try:
                    if tier == "historical":
                        rows.extend(self._get(f"/historical/markets/{ticker}/candlesticks", **params).get("candlesticks") or [])
                    else:
                        groups = self._get("/markets/candlesticks", market_tickers=ticker, **params).get("markets") or []
                        found = bool(groups)                           # the live tier answers with an empty list for a market it no longer holds
                        for group in groups:
                            rows.extend(group.get("candlesticks") or [])
                except HttpError as exc:
                    if exc.status != 404:
                        raise
                    found = False
                cursor = upto + 1
            if found:
                seen = {int(r["end_period_ts"]): r for r in rows}
                return [_candle(seen[k]) for k in sorted(seen) if _epoch(lo) <= k <= _epoch(hi)]
        return []

    # ---- instruments --------------------------------------------------------------------------------------
    def _instrument(self, market: dict[str, Any]) -> Instrument:
        series_ticker = self._series_ticker(market)
        series = self._series(series_ticker)
        ranges = market.get("price_ranges") or []
        tick = float(ranges[0]["step"]) if ranges and ranges[0].get("step") else (float(market["tick_size"]) / 100.0 if market.get("tick_size") else None)
        floor, cap = market.get("floor_strike"), market.get("cap_strike")
        strike = floor if floor is not None else cap
        payoff = _payoff(market)
        return Instrument(
            adapter=self.id, symbol=market["ticker"], market_type=MarketType.PREDICTION, name=market.get("title") or market["ticker"],
            base=market["ticker"], quote="USD", multiplier=_dollars(market, "notional_value") if market.get("notional_value_dollars") else 1.0,
            tick_size=tick, lot_size=0.01,                               # contract counts are fixed-point with two decimals (`count_fp`)
            expiry=market.get("close_time"), strike=None if strike is None else float(strike), underlying=series_ticker, settlement="binary",
            meta={"event_ticker": market.get("event_ticker"), "series_ticker": series_ticker, "series_title": series.get("title"),
                  "title": market.get("title"), "subtitle": market.get("yes_sub_title") or market.get("subtitle"),
                  "strike_type": market.get("strike_type"), "floor_strike": floor, "cap_strike": cap,
                  "open_time": market.get("open_time"), "close_time": market.get("close_time"),
                  "expected_expiration_time": market.get("expected_expiration_time"), "latest_expiration_time": market.get("latest_expiration_time"),
                  "can_close_early": market.get("can_close_early"), "status": market.get("status"), "result": market.get("result") or None,
                  "settlement_value": None if payoff != payoff else payoff, "settlement_ts": market.get("settlement_ts"),
                  "expiration_value": market.get("expiration_value"), "price_level_structure": market.get("price_level_structure"),
                  "tick_size": tick, "fee_type": series.get("fee_type"), "fee_multiplier": series.get("fee_multiplier"),
                  "volume": _count(market, "volume"), "open_interest": _count(market, "open_interest"),
                  "rules_primary": market.get("rules_primary"), "settlement_sources": [s.get("name") for s in series.get("settlement_sources") or []]})

    def instrument(self, symbol: str) -> Instrument:
        return self._instrument(self._market(symbol))

    def list_instruments(self, series_ticker: str | None = None, status: str | None = "open", event_ticker: str | None = None,
                         start: Any = None, end: Any = None, limit: int | None = 200, **_: Any) -> list[Instrument]:
        """Markets (contracts) of ONE series or event; the ticker is the symbol.

        Default: the open markets of a curated liquid series (`KXHIGHNY`, the daily New York high temperature; other
        curated series are in `kalshi._SERIES`). `status` is "open", "settled" or None (any); `start`/`end` bound the
        close time; `limit` keeps the most recently closing markets (None = all, which pages the whole series)."""
        if not series_ticker and not event_ticker:
            series_ticker = _DEFAULT_SERIES
        markets = self._list_markets(series_ticker=series_ticker, event_ticker=event_ticker, status=status,
                                     start=None if start is None else _ts(start), end=None if end is None else _ts(end), limit=limit)
        return [self._instrument(m) for m in markets]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """BARS / QUOTES / TRADES for a market ticker; EVENTS for a series ticker (`interval` = horizon before close)."""
        if kind is DataKind.EVENTS:
            return self._events(symbol, start, end, interval)
        if kind is DataKind.TRADES:
            return self._trades(symbol, start, end)
        if interval not in _PERIOD_MIN:
            raise ValueError(f"interval must be one of {list(_PERIOD_MIN)}")
        period = pd.Timedelta(minutes=_PERIOD_MIN[interval])
        now = pd.Timestamp.now(tz="UTC")
        market = self._market(symbol) if (kind is DataKind.BARS or start is None or end is None) else None
        settled = _ts(market.get("settlement_ts")) if market else pd.NaT
        lo = start if start is not None else _ts(market["open_time"])
        hi = min(end if end is not None else now, now)
        if market is not None and settled is not pd.NaT:
            hi = min(hi, settled + period)
        pad = pd.Timedelta(days=1) if interval == "1d" else period          # candles are keyed by their END; daily ones end at Eastern midnight
        if (hi + pad - lo) / period > 40 * _MAX_CANDLES:
            raise ValueError(f"{symbol} {interval}: the window needs more than {40 * _MAX_CANDLES} candles; narrow start/end")
        candles = [c for c in self._candles(symbol, lo, hi + pad, _PERIOD_MIN[interval]) if c["end"] <= _epoch(now)]   # completed periods only
        ends = to_utc_index([c["end"] for c in candles], unit="s")
        if kind is DataKind.QUOTES:
            frame = pd.DataFrame({
                "bid": [c["bid"] for c in candles], "ask": [c["ask"] for c in candles],
                "has_bid": [c["bid"] > 0.0 for c in candles], "has_ask": [c["ask"] < 1.0 for c in candles],
                "bid_open": [c["bid_open"] for c in candles], "ask_open": [c["ask_open"] for c in candles],
                "bid_low": [c["bid_low"] for c in candles], "bid_high": [c["bid_high"] for c in candles],
                "ask_low": [c["ask_low"] for c in candles], "ask_high": [c["ask_high"] for c in candles],
                "volume": [c["volume"] for c in candles], "open_interest": [c["open_interest"] for c in candles]}, index=ends)
            return frame[(frame.index >= lo) & (frame.index < hi)] if end is not None else frame[frame.index >= lo]
        starts = (ends - pd.Timedelta(days=1)).floor("D") if interval == "1d" else ends - period
        frame = pd.DataFrame({
            "open": [c["open"] for c in candles], "high": [c["high"] for c in candles], "low": [c["low"] for c in candles],
            "close": [c["close"] for c in candles], "volume": [c["volume"] for c in candles],
            "open_interest": [c["open_interest"] for c in candles], "bid": [c["bid"] for c in candles], "ask": [c["ask"] for c in candles]}, index=starts)
        frame = frame[frame["close"].notna() & (frame["volume"] > 0)]        # periods with real trades only
        frame = frame[(frame.index >= lo) & (frame.index < hi)] if end is not None else frame[frame.index >= lo]
        frame["is_settlement"] = False
        payoff = _payoff(market)
        if settled is not pd.NaT and payoff == payoff and settled >= lo and (end is None or settled < end) and (frame.empty or settled > frame.index[-1]):
            last = pd.DataFrame({"open": payoff, "high": payoff, "low": payoff, "close": payoff, "volume": 0.0, "open_interest": float("nan"),
                                 "bid": float("nan"), "ask": float("nan"), "is_settlement": True}, index=to_utc_index([settled]))
            frame = pd.concat([frame, last])
            frame.index = frame.index.rename("ts")
            if payoff <= 0.0:
                frame.attrs["allow_nonpositive"] = True                      # a contract that resolved NO is worth exactly 0.0
        return frame

    def _trades(self, ticker: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        """Public trades in [start, end): `price` is the YES price, `size` contracts, `side` the taker's side ("yes"/"no")."""
        now = pd.Timestamp.now(tz="UTC")
        market = self._market(ticker) if start is None or end is None else None
        lo = start if start is not None else _ts(market["open_time"])
        hi = min(end if end is not None else now, now)
        tiers = ("/historical/trades", "/markets/trades") if hi <= self._historical_cutoff() else ("/markets/trades", "/historical/trades")
        rows: list[dict[str, Any]] = []
        for path in tiers:
            cursor = None
            for page_no in range(51):
                if page_no == 50:
                    raise ValueError(f"{ticker}: more than 50,000 trades in the window; narrow start/end")
                page = self._get(path, ticker=ticker, min_ts=_epoch(lo), max_ts=_epoch(hi), limit=1000, cursor=cursor)
                rows.extend(page.get("trades") or [])
                cursor = page.get("cursor")
                if not cursor or not page.get("trades"):
                    break
            if rows:
                break
        rows = list({r["trade_id"]: r for r in rows}.values())
        raw = pd.DataFrame({"ts": to_utc_index([_ts(r["created_time"]) for r in rows]), "price": [_dollars(r, "yes_price") for r in rows],
                            "size": [_count(r, "count") for r in rows], "side": [r.get("taker_side") for r in rows]})
        raw = raw[(raw["ts"] >= lo) & (raw["ts"] < hi)].sort_values("ts", kind="stable")
        raw["notional"] = raw["price"] * raw["size"]
        # One taker order that sweeps several resting orders prints several fills with the SAME timestamp. The canonical
        # frame allows one row per timestamp, so those fills are merged: size summed (volume is exact), price = their VWAP.
        grouped = raw.groupby("ts", sort=True)
        frame = pd.DataFrame({"price": grouped["notional"].sum() / grouped["size"].sum(), "size": grouped["size"].sum(), "side": grouped["side"].first(),
                              "fills": grouped["size"].count(), "price_min": grouped["price"].min(), "price_max": grouped["price"].max()})
        frame.index = to_utc_index(frame.index)
        return frame

    def _events(self, series_ticker: str, start: pd.Timestamp | None, end: pd.Timestamp | None, horizon: str) -> pd.DataFrame:
        """One row per settled market of the series with close time in [start, end); see the module docstring."""
        lead = pd.Timedelta(horizon)
        if lead < pd.Timedelta(0):
            raise ValueError("the horizon (interval) must not be negative")
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        start = start if start is not None else end - pd.Timedelta(days=30)
        series = self._series(series_ticker)
        markets = [m for m in self._list_markets(series_ticker=series_ticker, status="settled", start=start, end=end) if _payoff(m) == _payoff(m)]
        rows: list[dict[str, Any]] = []
        for m in sorted(markets, key=lambda m: (m["close_time"], m["ticker"])):
            opened, close = _ts(m.get("open_time")), _ts(m["close_time"])
            entry = (close - lead).floor("h")
            # Look-ahead guard: only candles that had ENDED by entry_ts are read, so the quote, volume and open interest were all observable then.
            first_end = entry - _QUOTE_LOOKBACK + pd.Timedelta(hours=1)      # 24 hourly candles = exactly the 24 h up to entry_ts
            candles = [c for c in self._candles(m["ticker"], first_end, entry, 60) if c["end"] <= _epoch(entry)] if entry > opened else []
            last = candles[-1] if candles else None
            bid = last["bid"] if last and last["bid"] > 0.0 else float("nan")          # 0.00 = no bid resting
            ask = last["ask"] if last and last["ask"] < 1.0 else float("nan")          # 1.00 = no ask resting
            floor, cap = m.get("floor_strike"), m.get("cap_strike")
            strike = floor if floor is not None else cap
            traded = last["close"] if last and last["close"] == last["close"] else (last["previous"] if last else float("nan"))
            rows.append({
                "event_id": m["ticker"], "event_ticker": m.get("event_ticker"), "series_ticker": series_ticker,
                "title": m.get("title"), "subtitle": m.get("yes_sub_title") or m.get("subtitle"), "strike_type": m.get("strike_type"),
                "floor_strike": float("nan") if floor is None else float(floor), "cap_strike": float("nan") if cap is None else float(cap),
                "strike": float("nan") if strike is None else float(strike),
                "open_ts": opened, "close_ts": close, "entry_ts": entry,
                "quote_ts": pd.Timestamp(last["end"], unit="s", tz="UTC") if last else pd.NaT, "settle_ts": _ts(m.get("settlement_ts")),
                "price": ask, "yes_ask": ask, "yes_bid": bid, "no_ask": 1.0 - bid, "last_price": traded,
                "volume_24h": float(sum(c["volume"] for c in candles if c["volume"] == c["volume"])) if candles else float("nan"),
                "open_interest": last["open_interest"] if last else float("nan"),
                "result": m.get("result") or None, "payoff": _payoff(m), "expiration_value": str(m.get("expiration_value") or ""),
                "final_volume": _count(m, "volume"),                       # known only after the close: context, never an input to sizing
                "can_close_early": bool(m.get("can_close_early")), "fee_type": series.get("fee_type"),
                "fee_multiplier": float(series.get("fee_multiplier") or 1.0), "horizon": str(horizon)})
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        for column in ("open_ts", "close_ts", "entry_ts", "quote_ts", "settle_ts"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame.sort_values(["entry_ts", "event_id"], kind="stable").reset_index(drop=True)

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The current top of book for an open market (YES side), straight from the market record."""
        self._markets.pop(symbol, None)
        market = self._market(symbol)
        return {"bid": _dollars(market, "yes_bid"), "ask": _dollars(market, "yes_ask"), "bid_size": _count(market, "yes_bid_size"),
                "ask_size": _count(market, "yes_ask_size"), "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def series_cost_model(self, series_ticker: str) -> CostModel:
        """The cost of TAKING liquidity in a series: Kalshi's fee formula with the series' own fee multiplier."""
        series = self._series(series_ticker)
        fee_type, multiplier = str(series.get("fee_type") or "quadratic"), float(series.get("fee_multiplier") if series.get("fee_multiplier") is not None else 1.0)
        maker = MAKER_SHARE.get(fee_type)
        return CostModel(
            fee_fn=lambda price, quantity: kalshi_fee(price, quantity, multiplier=multiplier),
            half_spread_bps=0.0,          # EVENTS already enter at the real ask (YES) or at 1 - real bid (NO): no half-spread is added on top
            slippage_bps=0.0,
            max_participation=0.05,       # assumption: stake at most 5 % of the contracts traded in the 24 h before entry (size at the quote is unknown)
            settlement="cash at determination (USD); no settlement fee",
            notes=(f"Taker fills assumed. Fee per order = ceil-to-cent(0.07 x {multiplier:g} x contracts x P x (1-P)); series fee_type={fee_type!r}, "
                   f"fee_multiplier={multiplier:g} are read from the API. The 0.07 coefficient is confirmed by the worked example on Kalshi's official "
                   "fee-rounding page (model fee $0.00363825 for 1 contract at $0.055 = 0.07 x 0.055 x 0.945); the API reference says maker fees, where a "
                   f"series has them, use a 0.25 multiplier (0.5 for combos) of the same table, i.e. 0.0175 (this series: maker share {maker if maker else 0:g}; "
                   "makers are not simulated). The fee-schedule PDF itself answered HTTP 429 from this machine and was NOT read. Cent rounding is the "
                   "conservative case: accounts that are direct exchange members are now rounded to $0.0001, and rounding overpayment is rebated across "
                   "an order's fills. No half-spread or slippage is added because EVENTS prices are the real ask / real bid; trading BARS (last-trade "
                   "prices) through the bar engine needs a spread added, e.g. cost.with_(half_spread_bps=...). max_participation is an assumption. "
                   "A 'flat' fee_type (none seen) would not be modelled by this formula."),
            sources=FEE_SOURCES)

    def cost_model(self, instrument: Instrument) -> CostModel:
        return self.series_cost_model(instrument.meta.get("series_ticker") or instrument.underlying or instrument.symbol.split("-")[0])
