"""Polymarket (international CLOB) — binary outcome tokens from the public, keyless APIs. Research on public data only.

Sources (all re-verified from a US IP on 2026-11-21; read-only GET/POST, no key):
  * Gamma API  `https://gamma-api.polymarket.com/markets` (+ `/markets/keyset`) — market metadata and resolution.
  * CLOB       `https://clob.polymarket.com/prices-history` and `/batch-prices-history` — sampled token prices.
  * CLOB       `/book` — the live top of book (used by `live_quote` only; there is no historical book).
`https://polymarket.com/api/geoblock` answers `{"blocked": true, "country": "US"}` here: the venue is closed to US
persons, so nothing in this module can or should be traded on from this machine. It never places orders.

Instruments. One instrument per OUTCOME TOKEN of a binary market (two outcomes; "Yes"/"No" or two team names).
The symbol is the CLOB token id (a ~77-digit decimal string, stable for the life of the token). The readable facts
are in `Instrument.meta`: question, outcome, slug, condition id, end date, resolved, payoff, neg-risk flag, fees.

Price history, as the API serves it today (measured 2026-11-21; "fidelity" is the sample spacing in minutes):
  * `startTs`+`endTs`: any fidelity from 1 minute, at most 15 days per request (a longer window is HTTP 400),
    and it still works for markets that closed years ago (2024 election: 1-minute rows for October 2024).
  * `startTs` alone: the whole remaining life in one answer at fidelity >= 10 (hourly: 7,357 rows for the
    10-month 2024 election market).
  * `interval=max`: whole life only at fidelity >= 720; finer fidelity returns the last ~31 days at 10 minutes
    for a live or recently closed market and NOTHING for an old one. `interval=1h|6h|1d|1w|1m` are windows that
    end now (minimum fidelity 1, 1, 1, 5, 10), so they are empty for closed markets. This adapter therefore only
    uses explicit `startTs`/`endTs` windows.
  * Depth: markets from about late February 2023 onwards have history; 2022 and earlier (AMM era) return 0 rows.
  * The route is at risk: the changelog (2026-09-04) says the data-host `/v2/prices-history` replaces it, and that
    route keeps only 12-hour buckets for old markets. If it is switched off, `verify()` will fail and say so.

Bars are BUILT, not served: the source is a price trace (the displayed price: book midpoint, or last trade when
the book is wide), with no trades, volume, bid or ask. For each bar the samples whose timestamps fall inside
[bar start, bar start + interval) are aggregated: open = first sample, high/low = max/min sample, close = last
sample; `samples` is how many there were and `volume` is 0.0 (unknown). Sample spacing per bar interval:
1d <- 60 min, 4h <- 10 min, 1h <- 5 min, 15m/5m/1m <- 1 min (a 1m bar is a single sample: open=high=low=close).
Bars with no sample are absent, never filled. Samples stamped after the market closed are dropped. For a resolved
market one extra bar is appended at the first bar boundary after the close time with open=high=low=close=payoff
(1.0 or 0.0; 0.5 for the rare 50/50 resolution), `settlement=True`; a losing token therefore ends on a 0.0 bar and
the frame sets `attrs["allow_nonpositive"]`.

Settled events (`DataKind.EVENTS`). `symbol` selects the set: a Gamma tag slug ("politics", "sports", "crypto", ...)
or "all", optionally followed by "@v<USD>" (minimum lifetime volume, default 100000) and/or "@close", e.g.
"politics@v1000000". `start`/`end` bound the market's SCHEDULED end date (Gamma `endDate`), and `interval` is the
entry horizon: "1d" (default; 24 hours), "1h", "4h" or "1w". One row per outcome token of each resolved binary market:

    event_id (condition id, shared by the two tokens)  symbol (token id)  outcome  question  slug  group_id
    entry_ts  settle_ts  price  payoff  scheduled_ts  volume  max_stake  neg_risk  fee_rate  tick_size

Look-ahead. The entry is anchored on a time that was known in advance: `scheduled_ts` = Gamma's `gameStartTime`
when there is one no more than 7 days before `endDate` (sports fixtures: their `endDate` is a placeholder up to a
week after the game, and they close about 3-5 hours after the start), otherwise the scheduled `endDate`. `price` is the last 1-minute sample at or before
`scheduled_ts - horizon` (and no older than 60 minutes before it), and `entry_ts` is that sample's own timestamp,
so the price was observable at `entry_ts`. Markets that had already closed by then, or had no sample in that
hour, are left out (counts in `attrs["selection"]`). `settle_ts` is the recorded close time. Anchoring on the
actual close time instead ("@close": the price `horizon` before the market really closed) conditions on something
nobody knew at entry — markets that resolve early because the event happened are caught just before the jump —
so "@close" is offered for calibration studies only and must not be read as a tradable rule.
Two hindsight items remain in every row and are stated here: the minimum-volume filter and `max_stake` use the
market's LIFETIME volume, part of which traded after `entry_ts`; and the scheduled dates are Gamma's values as of
the fetch (a later edit by the venue cannot be detected).
"""
from __future__ import annotations

import json
import math
from typing import Any, Callable

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
FEE_SOURCES = ("https://docs.polymarket.com/programs/fee-and-rebate-changes-november-2026",
               "https://docs.polymarket.com/trading/fees",
               "https://gamma-api.polymarket.com/markets (per-market feesEnabled / feeSchedule.rate)")
#: Taker fee coefficients in force since 2026-11-20 23:59 UTC (published table; the same numbers come back in each
#: live market's `feeSchedule.rate`). fee = shares x coefficient x price x (1 - price), rounded to 5 decimals.
FEE_COEFFICIENTS = {
    "crypto_btc_5m_15m": 0.05, "crypto": 0.01, "sports": 0.05, "finance": 0.05, "tech": 0.05, "politics_elections": 0.05,
    "politics": 0.01, "economics": 0.01, "culture": 0.01, "weather": 0.01, "mentions": 0.01, "geopolitics": 0.0,
    "combos": 0.05, "general": 0.05,
}
#: Used when a market carries no fee schedule of its own (everything resolved before fees existed): today's
#: highest coefficient, so that history replayed under today's rules is not flattered.
DEFAULT_FEE_RATE = 0.05
HALF_SPREAD_ABS = 0.005          # ASSUMPTION: the book is one cent wide, so crossing costs half a cent whatever the price
SLIPPAGE_BPS = 50.0              # ASSUMPTION: a further 0.5 % for trading on a stale sampled price
MAX_STAKE_FRAC_OF_VOLUME = 0.001  # ASSUMPTION: one bet takes at most 0.1 % of a market's lifetime matched volume ...
MAX_STAKE_USD = 1_000.0           # ... and never more than 1,000 USD
DEFAULT_MIN_VOLUME = 100_000.0

_BAR = {"1d": ("1D", 60), "4h": ("4h", 10), "1h": ("1h", 5), "15m": ("15min", 1), "5m": ("5min", 1), "1m": ("1min", 1)}   # bar -> (step, sample minutes)
_HORIZON = {"1h": "1h", "4h": "4h", "1d": "1D", "1w": "7D"}
_MAX_SPAN = pd.Timedelta(days=15)        # longest startTs..endTs window the route accepts
_LOOKBACK = pd.Timedelta(minutes=60)     # an entry price may be at most this stale
_BATCH_TOKENS, _BATCH_SPAN = 20, pd.Timedelta(hours=6)
_FIXTURE_GAP = pd.Timedelta(days=7)       # gameStartTime is used as the schedule only this close to endDate
_TRUMP_YES = "21742633143463906290569050155826241533067272736897614950488156847949938836455"
_HARRIS_YES = "69236923620077691027083946871148646972011131466059644796654161903044970987404"
_EVENT_COLUMNS = ("event_id", "symbol", "outcome", "question", "slug", "group_id", "entry_ts", "settle_ts", "price", "payoff",
                  "scheduled_ts", "volume", "max_stake", "neg_risk", "fee_rate", "tick_size")


def taker_fee(rate: float) -> Callable[[float, float], float]:
    """Polymarket's published taker fee: shares x rate x p x (1 - p), in USD, rounded to 5 decimal places."""
    def fee(price: float, quantity: float) -> float:
        return round(abs(quantity) * rate * price * (1.0 - price), 5)
    return fee


def fee_model(rate: float = DEFAULT_FEE_RATE) -> CostModel:
    """The cost model for a market whose taker coefficient is `rate` (see `FEE_COEFFICIENTS`)."""
    return CostModel(
        fee_fn=taker_fee(rate), half_spread_abs=HALF_SPREAD_ABS, slippage_bps=SLIPPAGE_BPS,
        max_participation=0.01,                 # only bites if a caller supplies volume; the bars carry none
        settlement="binary: 1.00 or 0.00 per share after UMA resolution; stake locked until then",
        notes=f"PUBLISHED: taker fee = shares x {rate:g} x p x (1-p), rounded to 5 dp; makers pay nothing; coefficients by category since "
              "2026-11-20 23:59 UTC are in FEE_COEFFICIENTS (geopolitics 0); a live market's own feeSchedule.rate is used when present, "
              f"otherwise {DEFAULT_FEE_RATE:g} (today's highest) — markets resolved before 2026 were fee-free when they traded. Taker rebates "
              "(10-60 % of fees) need >= 200k USD of 30-day weighted volume and maker rebates (3-15 %) need maker fills: neither is credited; "
              "every fill is a taker fill. ASSUMPTIONS: half-spread of half a cent in absolute terms (a one-cent-wide book: 1 % of a 50c price "
              "but 10 % of a 5c longshot) and slippage 0.5 % of price - no historical book exists to measure either; liquidity is "
              "capped per bet through the events' max_stake column (0.1 % of lifetime volume, at most 1,000 USD) because no per-bar "
              "volume or depth history exists. No gas is charged (trading is relayed) and no deposit/bridge costs are modelled.",
        sources=FEE_SOURCES)


def _ts(value: Any) -> pd.Timestamp | None:
    if not value:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _parse_market(m: dict[str, Any]) -> dict[str, Any] | None:
    """Normalise one Gamma market; None unless it is a binary market with two CLOB tokens."""
    try:
        tokens, outcomes = json.loads(m.get("clobTokenIds") or "[]"), json.loads(m.get("outcomes") or "[]")
        prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
    except (ValueError, TypeError):
        return None
    if len(tokens) != 2 or len(outcomes) != 2:
        return None
    closed = bool(m.get("closed"))
    # outcomePrices of a closed market is the settlement vector; anything other than 0/1 (or 0.5/0.5) is not a clean resolution.
    resolved = closed and len(prices) == 2 and abs(sum(prices) - 1.0) < 1e-9 and all(p in (0.0, 0.5, 1.0) for p in prices)
    schedule = m.get("feeSchedule") or {}
    events = m.get("events") or [{}]
    return {
        "id": str(m.get("id")), "condition_id": m.get("conditionId"), "slug": m.get("slug"), "question": m.get("question"),
        "tokens": [str(t) for t in tokens], "outcomes": [str(o) for o in outcomes], "payoffs": prices if resolved else [None, None],
        "closed": closed, "resolved": resolved, "start": _ts(m.get("startDate") or m.get("createdAt")), "end": _ts(m.get("endDate")),
        "game_start": _ts(m.get("gameStartTime")), "closed_ts": _ts(m.get("closedTime")), "volume": float(m.get("volumeNum") or 0.0),
        "neg_risk": bool(m.get("negRisk")), "group_id": m.get("negRiskMarketID") or events[0].get("slug") or m.get("conditionId"),
        "tick_size": m.get("orderPriceMinTickSize"), "min_order_size": m.get("orderMinSize"),
        "fees_enabled": bool(m.get("feesEnabled")), "fee_type": m.get("feeType"),
        "fee_rate": float(schedule["rate"]) if m.get("feesEnabled") and schedule.get("rate") is not None else None,
        "fee_exponent": schedule.get("exponent"), "maker_rebate_rate": schedule.get("rebateRate"),
    }


def _parse_events_symbol(symbol: str) -> tuple[str, str, float]:
    tag, *options = symbol.strip().lower().split("@")
    anchor, min_volume = "scheduled", DEFAULT_MIN_VOLUME
    for option in options:
        if option == "close":
            anchor = "close"
        elif option.startswith("v") and option[1:].replace(".", "", 1).isdigit():
            min_volume = float(option[1:])
        else:
            raise ValueError(f"unknown events option {option!r}; use '<tag>|all[@v<min volume USD>][@close]'")
    if not tag:
        raise ValueError("events symbol must start with a Gamma tag slug or 'all'")
    return tag, anchor, min_volume


@register
class Polymarket(MarketAdapter):
    id = "polymarket"
    name = "Polymarket (international CLOB, public data)"
    market_types = (MarketType.PREDICTION,)
    source_url = CLOB
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.EVENTS)
    intervals = tuple(_BAR)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.PREDICTION: (
        "Price trace only: no historical order book, bid/ask, trades or per-bar volume (volume is 0.0), so fills are assumed at the last "
        "sampled price plus an ASSUMED spread and liquidity limits are a rule of thumb, not measured depth. Bars are aggregated from "
        "sampled prices, not from trades. History exists only from about February 2023 and its minute-level route is slated for "
        "replacement. Binary markets only. The exchange is closed to US persons (polymarket.com/api/geoblock reports blocked for this "
        "machine): this is research on public data and nothing here can be traded from the US.")}
    verify_spec = (
        {"symbol": _TRUMP_YES, "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-11-10", "min_rows": 300},
        {"symbol": _TRUMP_YES, "kind": "bars", "interval": "1h", "start": "2024-11-01", "end": "2024-11-08", "min_rows": 130},
        {"symbol": "politics@v20000000", "kind": "events", "interval": "1d", "start": "2024-11-04", "end": "2024-11-06", "min_rows": 4},
    )
    research_universes = {
        "us_election_2024": {"symbols": [_TRUMP_YES, _HARRIS_YES], "interval": "1d", "start": "2024-01-05", "end": "2024-11-10"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.25)
        self._tokens: dict[str, tuple[dict[str, Any], int]] = {}
        self._tags: dict[str, str] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    def _remember(self, market: dict[str, Any]) -> dict[str, Any]:
        for i, token in enumerate(market["tokens"]):
            self._tokens[token] = (market, i)
        return market

    def _token(self, symbol: str) -> tuple[dict[str, Any], int]:
        if symbol not in self._tokens:
            if not symbol.isdigit():
                raise KeyError(f"polymarket symbols are CLOB token ids (decimal digits), got {symbol!r}")
            for extra in ({}, {"closed": "true"}):         # Gamma hides closed markets unless asked (default since 2026-04)
                for raw in self.http.get_json(f"{GAMMA}/markets", params={"clob_token_ids": symbol, **extra}):
                    market = _parse_market(raw)
                    if market:
                        self._remember(market)
                if symbol in self._tokens:
                    break
            else:
                raise KeyError(f"polymarket has no binary market with token {symbol!r}")
        return self._tokens[symbol]

    def _instrument(self, market: dict[str, Any], i: int) -> Instrument:
        iso = lambda t: t.isoformat() if t is not None else None   # noqa: E731
        return Instrument(
            adapter=self.id, symbol=market["tokens"][i], market_type=MarketType.PREDICTION, name=f"{market['question']} [{market['outcomes'][i]}]",
            base=market["outcomes"][i], quote="USD", multiplier=1.0, tick_size=float(market["tick_size"]) if market["tick_size"] else None,
            expiry=iso(market["end"]), settlement="binary",
            meta={"question": market["question"], "outcome": market["outcomes"][i], "slug": market["slug"], "condition_id": market["condition_id"],
                  "market_id": market["id"], "group_id": market["group_id"], "other_token": market["tokens"][1 - i],
                  "start_date": iso(market["start"]), "end_date": iso(market["end"]), "game_start": iso(market["game_start"]),
                  "closed": market["closed"], "closed_time": iso(market["closed_ts"]), "resolved": market["resolved"], "payoff": market["payoffs"][i],
                  "neg_risk": market["neg_risk"], "min_order_size": market["min_order_size"], "volume_usd": market["volume"],
                  "fees_enabled": market["fees_enabled"], "fee_type": market["fee_type"], "fee_rate": market["fee_rate"],
                  "fee_exponent": market["fee_exponent"], "maker_rebate_rate": market["maker_rebate_rate"], "collateral": "pUSD (1:1 USDC) on Polygon"})

    def instrument(self, symbol: str) -> Instrument:
        return self._instrument(*self._token(symbol))

    def _tag_id(self, tag: str) -> str:
        if tag not in self._tags:
            self._tags[tag] = str(self.http.get_json(f"{GAMMA}/tags/slug/{tag}")["id"])
        return self._tags[tag]

    def _resolved_markets(self, start: pd.Timestamp, end: pd.Timestamp, min_volume: float, tag: str = "all") -> list[dict[str, Any]]:
        """Resolved binary markets with scheduled end date in [start, end) and lifetime volume >= min_volume (keyset-paged)."""
        params: dict[str, Any] = {"closed": "true", "limit": 100, "volume_num_min": min_volume,
                                  "end_date_min": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_date_max": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
        if tag != "all":
            params["tag_id"] = self._tag_id(tag)
        found: dict[str, dict[str, Any]] = {}
        cursor = None
        while True:
            page = self.http.get_json(f"{GAMMA}/markets/keyset", params={**params, **({"after_cursor": cursor} if cursor else {})})
            for raw in page.get("markets", []):
                market = _parse_market(raw)
                if market and market["resolved"] and market["end"] is not None and market["closed_ts"] is not None \
                        and start <= market["end"] < end and market["volume"] >= min_volume:
                    found[market["id"]] = self._remember(market)
            cursor = page.get("next_cursor")
            if not cursor or not page.get("markets"):
                break
        return sorted(found.values(), key=lambda mk: (mk["end"], int(mk["id"]) if mk["id"].isdigit() else 0))

    def list_instruments(self, closed: bool = False, min_volume: float | None = None, start: Any = None, end: Any = None,
                         tag: str = "all", limit: int | None = 20, **_: Any) -> list[Instrument]:
        """Both outcome tokens of binary markets. Default: a curated liquid set — the `limit` (20) live markets with the most
        24-hour volume. `closed=True` lists RESOLVED markets whose scheduled end date is in [start, end) (default: the last
        30 days) with lifetime volume >= `min_volume` (default 100,000 USD), optionally one Gamma `tag`; `limit=None` for all."""
        if closed:
            hi = _ts(end) or pd.Timestamp.now(tz="UTC")
            lo = _ts(start) or hi - pd.Timedelta(days=30)
            markets = self._resolved_markets(lo, hi, DEFAULT_MIN_VOLUME if min_volume is None else float(min_volume), tag)
        else:
            params: dict[str, Any] = {"closed": "false", "active": "true", "order": "volume24hr", "ascending": "false", "limit": min(limit or 100, 100)}
            if min_volume is not None:
                params["volume_num_min"] = float(min_volume)
            if start is not None:
                params["end_date_min"] = _ts(start).strftime("%Y-%m-%dT%H:%M:%SZ")
            if end is not None:
                params["end_date_max"] = _ts(end).strftime("%Y-%m-%dT%H:%M:%SZ")
            if tag != "all":
                params["tag_id"] = self._tag_id(tag)
            markets = [self._remember(mk) for mk in map(_parse_market, self.http.get_json(f"{GAMMA}/markets", params=params)) if mk]
        if limit is not None:
            markets = markets[:limit]
        return [self._instrument(mk, i) for mk in markets for i in (0, 1)]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        if kind is DataKind.EVENTS:
            if interval not in _HORIZON:
                raise ValueError(f"for events, interval is the entry horizon and must be one of {list(_HORIZON)}")
            return self._events(symbol, start if start is not None else end - pd.Timedelta(days=30), end, pd.Timedelta(_HORIZON[interval]))
        if interval not in _BAR:
            raise ValueError(f"interval must be one of {list(_BAR)}")
        return self._bars(symbol, start, end, interval, now)

    def _samples(self, token: str, lo: pd.Timestamp, hi: pd.Timestamp, minutes: int) -> pd.Series:
        """Sampled prices with lo <= t < hi at `minutes` spacing, exactly as the route returns them."""
        points: list[dict[str, Any]] = []
        if hi > lo:
            if minutes >= 60 and hi - lo > _MAX_SPAN:      # open-ended request: the rest of the token's life in one answer
                points = self.http.get_json(f"{CLOB}/prices-history", params={"market": token, "startTs": int(lo.timestamp()), "fidelity": minutes}).get("history") or []
            else:
                cursor = lo
                while cursor < hi:
                    stop = min(cursor + _MAX_SPAN, hi)
                    points += self.http.get_json(f"{CLOB}/prices-history", params={"market": token, "startTs": int(cursor.timestamp()),
                                                                                    "endTs": int(stop.timestamp()), "fidelity": minutes}).get("history") or []
                    cursor = stop
        unique = {int(p["t"]): float(p["p"]) for p in points}
        series = pd.Series(list(unique.values()), index=to_utc_index(list(unique), unit="s"), dtype=float).sort_index()
        return series[(series.index >= lo) & (series.index < hi)]

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp, interval: str, now: pd.Timestamp) -> pd.DataFrame:
        market, i = self._token(symbol)
        step, minutes = pd.Timedelta(_BAR[interval][0]), _BAR[interval][1]
        closed_ts = market["closed_ts"] if market["closed"] else None
        first = market["start"] if market["start"] is not None else pd.Timestamp("2023-01-01", tz="UTC")
        lo = start if start is not None else (first if minutes >= 60 else end - _MAX_SPAN)     # intraday default: the last 15 days asked for
        lo = max(lo, first.floor("1D"))
        hi = min(end, closed_ts + pd.Timedelta(seconds=1)) if closed_ts is not None else end   # samples after the close are not prices
        samples = self._samples(symbol, lo, hi, minutes)
        grouped = samples.groupby(samples.index.floor(step))
        bars = pd.DataFrame({"open": grouped.first(), "high": grouped.max(), "low": grouped.min(), "close": grouped.last()})
        bars["volume"] = 0.0
        bars["samples"] = grouped.size().astype("int64")
        bars["settlement"] = False
        if closed_ts is None:
            bars = bars[bars.index + step <= now]                                              # completed bars only
        payoff = market["payoffs"][i]
        if closed_ts is not None and market["resolved"] and payoff is not None:
            stamp = closed_ts.floor(step) + step
            if (start is None or stamp >= start) and stamp < end and stamp <= now:
                row = pd.DataFrame({"open": payoff, "high": payoff, "low": payoff, "close": payoff, "volume": 0.0, "samples": 0, "settlement": True},
                                   index=to_utc_index([stamp]))
                bars = pd.concat([bars, row]) if len(bars) else row
        bars.index = to_utc_index(bars.index)
        bars = bars.astype({"open": float, "high": float, "low": float, "close": float, "volume": float, "samples": "int64", "settlement": bool})
        if len(bars) and float(bars["low"].min()) <= 0.0:
            bars.attrs["allow_nonpositive"] = True      # a losing token settles at exactly 0.0
        return bars

    def _events(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, horizon: pd.Timedelta) -> pd.DataFrame:
        tag, anchor, min_volume = _parse_events_symbol(symbol)
        markets = self._resolved_markets(start, end, min_volume, tag)
        counts = {"anchor": anchor, "horizon": str(horizon), "min_volume": min_volume, "resolved_binary_markets": len(markets),
                  "closed_before_entry": 0, "tokens_without_price": 0, "tokens_priced_at_0_or_1": 0}
        wanted: list[tuple[pd.Timestamp, dict[str, Any]]] = []
        for market in markets:
            fixture = market["game_start"] is not None and pd.Timedelta(0) <= market["end"] - market["game_start"] <= _FIXTURE_GAP
            scheduled = market["game_start"] if fixture else market["end"]
            target = (market["closed_ts"] if anchor == "close" else scheduled) - horizon
            if target >= market["closed_ts"]:
                counts["closed_before_entry"] += 1       # nothing could be bought: the market was already over
                continue
            wanted.append((target, {**market, "scheduled": scheduled}))
        wanted.sort(key=lambda pair: pair[0])
        rows: list[dict[str, Any]] = []
        position = 0
        while position < len(wanted):                    # pack markets with nearby entry times into one batch request
            group = [wanted[position]]
            while position + len(group) < len(wanted) and 2 * (len(group) + 1) <= _BATCH_TOKENS \
                    and wanted[position + len(group)][0] - group[0][0] <= _BATCH_SPAN:
                group.append(wanted[position + len(group)])
            position += len(group)
            payload = {"markets": [t for _, mk in group for t in mk["tokens"]], "fidelity": 1,
                       "start_ts": int((group[0][0] - _LOOKBACK).timestamp()), "end_ts": int(group[-1][0].timestamp()) + 1}
            history = self.http.post_json(f"{CLOB}/batch-prices-history", payload).get("history") or {}
            for target, market in group:
                lo_s, hi_s = (target - _LOOKBACK).timestamp(), target.timestamp()
                for i, token in enumerate(market["tokens"]):
                    seen = [(int(p["t"]), float(p["p"])) for p in history.get(token) or [] if lo_s <= int(p["t"]) <= hi_s]
                    if not seen:
                        counts["tokens_without_price"] += 1
                        continue
                    when, price = max(seen)
                    if not 0.0 < price < 1.0:
                        counts["tokens_priced_at_0_or_1"] += 1
                        continue
                    rows.append({
                        "event_id": market["condition_id"], "symbol": token, "outcome": market["outcomes"][i], "question": market["question"],
                        "slug": market["slug"], "group_id": market["group_id"], "entry_ts": pd.Timestamp(when, unit="s", tz="UTC"),
                        "settle_ts": market["closed_ts"], "price": price, "payoff": float(market["payoffs"][i]), "scheduled_ts": market["scheduled"],
                        "volume": market["volume"], "max_stake": min(MAX_STAKE_FRAC_OF_VOLUME * market["volume"], MAX_STAKE_USD),
                        "neg_risk": market["neg_risk"], "fee_rate": market["fee_rate"] if market["fee_rate"] is not None else math.nan,
                        "tick_size": float(market["tick_size"]) if market["tick_size"] else math.nan})
        frame = pd.DataFrame(rows, columns=list(_EVENT_COLUMNS))
        for column in ("entry_ts", "settle_ts", "scheduled_ts"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        frame = frame.sort_values(["entry_ts", "symbol"], kind="stable")
        frame.index = to_utc_index(frame["entry_ts"])      # the index repeats entry_ts so manifests carry first/last timestamps
        counts["rows"] = int(len(frame))
        frame.attrs["selection"] = counts
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The CLOB's current best bid and ask for a live token (read-only; closed markets have no book)."""
        book = self.http.get_json(f"{CLOB}/book", params={"token_id": symbol})
        bid, ask = max(book["bids"], key=lambda x: float(x["price"])), min(book["asks"], key=lambda x: float(x["price"]))
        return {"bid": float(bid["price"]), "ask": float(ask["price"]), "bid_size": float(bid["size"]), "ask_size": float(ask["size"]),
                "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        """Today's taker fee formula with the market's own coefficient when Gamma publishes one, else `DEFAULT_FEE_RATE`."""
        rate = instrument.meta.get("fee_rate")
        return fee_model(DEFAULT_FEE_RATE if rate is None else float(rate))
