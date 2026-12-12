"""Manifold Markets — binary (YES/NO) prediction markets traded in MANA, a play-money currency. Public API, no key.

Source: https://api.manifold.markets/v0 (`/market/<id>`, `/bets`, `/search-markets`). Verified from the US on 2026-11-20.
THE CENTRAL LIMITATION: mana is play money, not a real-money market. Prices are still real forecasts made by
real traders with something (reputation, leaderboards) at stake, and every market resolves against the real world, so
calibration and forecasting research is meaningful; execution economics are not transferable to a cash venue.

Mechanics: each binary market is an automated market maker (`mechanism: cpmm-1`, "Maniswap": YES^p * NO^(1-p) = k,
probability = p*NO / ((1-p)*YES + p*NO)) plus user limit orders. Every bet moves the probability; the API's bet
record carries `probBefore` and `probAfter`, so the complete price path is the bet tape.

Canonical shapes served (symbol = the market id):
  * `DataKind.BARS` ("1d" or "1h"): built from the real bet tape. Only bets that took liquidity when placed count
    (fills stamped at the bet's own creation time; resting limit orders and share redemptions are bookkeeping, not
    prices). open = probability before the bar's first bet, close = probability after its last bet, high/low =
    extremes of those probabilities, volume = shares bought or sold, `mana` = mana staked, `bets`, `bettors`,
    `fees_mana` = fees the venue actually charged on those bets. Bars exist only where bets happened (a quiet period is a
    gap). If the market resolved inside the window a final bar carries the settlement value as its close: 1.0 for YES,
    0.0001 standing for 0.0 on NO (a canonical bar must be positive; `settlement_price` holds the true value), the
    resolution probability for a partial (`MKT`) resolution. A `CANCEL` resolution is a void — all trades are refunded —
    so no settlement bar is added.
  * `DataKind.EVENTS` (symbol `resolved`, or `resolved@<hours>+<min bettors>`, default `resolved@24+10`): resolved binary
    markets CREATED in [start, end) (the API's only deep pagination is by creation time) with at least that many
    unique bettors. `price` = probability after the last bet placed at or before `horizon` hours ahead of the
    market's close (the earlier of close time and resolution time); `payoff` = 1.0 / 0.0 for YES / NO, the resolution
    probability for `MKT`, and `price` itself for `CANCEL` (a void: stake returned). `max_stake` = 5 % of the
    market's subsidised liquidity, the size the slippage assumption below is calibrated to.

Caveats stated once: the horizon is measured back from the ACTUAL close, and creators often resolve early (moving the
close), which a live trader could not know in advance; `totalLiquidity`, volume and bettor counts are the market's
final values, not the values at entry; markets with no bet before the entry time are omitted; the listing is a live
query, so a market created in the window that resolves later joins the set.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

API = "https://api.manifold.markets/v0"
SETTLED_ZERO = 1e-4                    # a bar's stand-in for a 0.0 settlement (bars must be positive)
DEFAULT_HORIZON_HOURS = 24
DEFAULT_MIN_BETTORS = 10
STAKE_SHARE_OF_LIQUIDITY = 0.05
_FREQ = {"1d": "1D", "1h": "1h"}
_PAGE = 1000


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _when(ms: Any) -> pd.Timestamp | None:
    return None if ms is None or ms != ms else pd.Timestamp(int(ms), unit="ms", tz="UTC")


def settlement_value(resolution: str | None, resolution_probability: float | None) -> float | None:
    """Value of one YES share at resolution: 1 / 0, the resolution probability for MKT, None for CANCEL or unresolved."""
    if resolution == "YES":
        return 1.0
    if resolution == "NO":
        return 0.0
    if resolution == "MKT" and resolution_probability is not None:
        return float(resolution_probability)
    return None


@register
class Manifold(MarketAdapter):
    id = "manifold"
    name = "Manifold Markets (play money)"
    market_types = (MarketType.PREDICTION,)
    source_url = API
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.EVENTS)
    intervals = ("1d", "1h")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "trades"
    limitations = {MarketType.PREDICTION: (
        "PLAY MONEY: markets trade in mana, which is not real money, so results are forecasting/calibration research, not "
        "real-money returns. Binary cpmm-1 markets only; price impact is an assumption (the pool state at each past bet is not "
        "published); event horizons are measured from the actual close, which early resolution moves; settled sets are "
        "enumerated by creation date")}
    verify_spec = (
        {"symbol": "jLe53Wo2iIAgqUcSVtkY", "kind": "bars", "interval": "1d", "start": "2023-06-01", "end": "2024-07-01", "min_rows": 30},
        {"symbol": "resolved@24+50", "kind": "events", "interval": "1d", "start": "2023-06-01", "end": "2023-06-08", "min_rows": 30},
    )
    research_universes = {
        "resolved_2023_06": {"symbols": ["resolved@24+20"], "interval": "1d", "start": "2023-06-01", "end": "2023-06-11"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.15)          # documented limit: 500 requests per minute per IP
        self._markets: dict[str, dict[str, Any]] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    def _market(self, market_id: str) -> dict[str, Any]:
        if market_id not in self._markets:
            self._markets[market_id] = self.http.get_json(f"{API}/market/{market_id}")
        return self._markets[market_id]

    def _build(self, m: dict[str, Any]) -> Instrument:
        if m.get("outcomeType") != "BINARY":
            raise ValueError(f"manifold: market {m.get('id')!r} is {m.get('outcomeType')}, only BINARY markets are supported")
        resolution = m.get("resolution")
        payoff = settlement_value(resolution, m.get("resolutionProbability"))
        close = _when(m.get("closeTime"))
        return Instrument(
            adapter=self.id, symbol=m["id"], market_type=MarketType.PREDICTION, name=str(m.get("question", ""))[:200], base="YES share",
            quote=str(m.get("token", "MANA")), multiplier=1.0, tick_size=None, lot_size=None, min_notional=1.0,
            expiry=close.isoformat() if close is not None else None, settlement="binary",
            meta={"question": m.get("question"), "url": m.get("url"), "mechanism": m.get("mechanism"), "play_money": True,
                  "created_time": str(_when(m.get("createdTime"))), "close_time": str(close) if close is not None else None,
                  "is_resolved": bool(m.get("isResolved")), "resolution": resolution, "resolution_time": str(_when(m.get("resolutionTime"))) if m.get("resolutionTime") else None,
                  "resolution_probability": m.get("resolutionProbability"), "payoff": payoff, "void": resolution == "CANCEL",
                  "probability": m.get("probability"), "volume": m.get("volume"), "unique_bettors": m.get("uniqueBettorCount"),
                  "total_liquidity": m.get("totalLiquidity")})

    def instrument(self, symbol: str) -> Instrument:
        return self._build(self._market(symbol))

    def list_instruments(self, filter: str | None = None, limit: int = 15, sort: str = "most-popular", **_: Any) -> list[Instrument]:
        """A curated set by default: the 15 most popular OPEN and the 15 most popular RESOLVED binary markets.
        `filter="open"|"resolved"|"closed"|"all"` with `limit` (max 1000) and `sort` passes through to the venue's search."""
        out: list[Instrument] = []
        for state in ([filter] if filter else ["open", "resolved"]):
            for m in self.http.get_json(f"{API}/search-markets", params={"term": "", "filter": state, "contractType": "BINARY", "sort": sort, "limit": limit}):
                if m.get("outcomeType") == "BINARY" and m.get("mechanism") == "cpmm-1":
                    self._markets.setdefault(m["id"], m)
                    out.append(self._build(m))
        return out

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if DataKind(kind) is DataKind.EVENTS:
            return self._events(symbol, start, end)
        if interval not in _FREQ:
            raise ValueError(f"interval must be one of {list(_FREQ)}")
        return self._bars(symbol, start, end, interval)

    def _taking_bets(self, market_id: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        """The market's bet tape in [start, end), oldest first, reduced to bets that took liquidity when placed."""
        params: dict[str, Any] = {"contractId": market_id, "limit": _PAGE, "order": "asc"}
        if end is not None:
            params["beforeTime"] = _ms(end)
        cursor = _ms(start) - 1 if start is not None else None
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        for _ in range(200):                                       # hard stop: 200,000 bets
            page = self.http.get_json(f"{API}/bets", params={**params, **({"afterTime": cursor} if cursor is not None else {})})
            fresh = [b for b in page if b["id"] not in seen]
            for b in fresh:
                seen.add(b["id"])
                if b.get("isRedemption") or b.get("isAnte") or b.get("probBefore") is None or b.get("probAfter") is None:
                    continue
                created = int(b["createdTime"])
                fills = b.get("fills")
                if fills:                                          # only what was matched as the bet arrived (later fills belong to the takers)
                    taken = [f for f in fills if int(f.get("timestamp", created)) <= created + 1000]
                    amount, shares = sum(abs(float(f.get("amount", 0.0))) for f in taken), sum(abs(float(f.get("shares", 0.0))) for f in taken)
                else:
                    amount, shares = abs(float(b.get("amount", 0.0))), abs(float(b.get("shares", 0.0)))
                if amount <= 0 or not 0.0 < float(b["probAfter"]) < 1.0 or not 0.0 < float(b["probBefore"]) < 1.0:
                    continue
                fees = b.get("fees") or {}
                rows.append({"ts": created, "id": b["id"], "before": float(b["probBefore"]), "after": float(b["probAfter"]), "mana": amount,
                             "shares": shares, "user": b.get("userId"), "fees": sum(float(v or 0.0) for v in fees.values())})
            if len(page) < _PAGE or not fresh:
                break
            cursor = max(int(b["createdTime"]) for b in page) - 1  # overlap by a millisecond; duplicates are dropped by id
        frame = pd.DataFrame(rows, columns=["ts", "id", "before", "after", "mana", "shares", "user", "fees"])
        return frame.sort_values(["ts", "id"], kind="stable").reset_index(drop=True)

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        market = self._market(symbol)
        if market.get("outcomeType") != "BINARY":
            raise ValueError(f"manifold: market {symbol!r} is {market.get('outcomeType')}, only BINARY markets are supported")
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        bets = self._taking_bets(symbol, start, end)
        freq = _FREQ[interval]
        columns = ["open", "high", "low", "close", "volume", "mana", "bets", "bettors", "fees_mana", "settlement_price", "settled"]
        if len(bets):
            stamp = pd.to_datetime(bets["ts"], unit="ms", utc=True).dt.floor(freq)
            grouped = bets.groupby(stamp)
            frame = pd.DataFrame({
                "open": grouped["before"].first(), "close": grouped["after"].last(),
                "high": pd.concat([grouped["after"].max(), grouped["before"].first()], axis=1).max(axis=1),
                "low": pd.concat([grouped["after"].min(), grouped["before"].first()], axis=1).min(axis=1),
                "volume": grouped["shares"].sum(), "mana": grouped["mana"].sum(), "bets": grouped["id"].count().astype(float),
                "bettors": grouped["user"].nunique().astype(float), "fees_mana": grouped["fees"].sum()})
            frame["settlement_price"], frame["settled"] = float("nan"), False
            frame = frame[frame.index + pd.Timedelta(freq) <= now]         # completed bars only
        else:
            frame = pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC"))
        resolved_at = _when(market.get("resolutionTime")) if market.get("isResolved") else None
        value = settlement_value(market.get("resolution"), market.get("resolutionProbability"))
        if resolved_at is not None and value is not None and (start is None or resolved_at >= start) and resolved_at < end:
            close = min(max(value, SETTLED_ZERO), 1.0)
            bar = resolved_at.floor(freq)
            if bar in frame.index:
                frame.loc[bar, "close"] = close
                frame.loc[bar, "high"], frame.loc[bar, "low"] = max(frame.loc[bar, "high"], close), min(frame.loc[bar, "low"], close)
                frame.loc[bar, "settlement_price"], frame.loc[bar, "settled"] = value, True
            else:
                frame.loc[bar] = {"open": close, "high": close, "low": close, "close": close, "volume": 0.0, "mana": 0.0, "bets": 0.0, "bettors": 0.0,
                                  "fees_mana": 0.0, "settlement_price": value, "settled": True}
            frame = frame[frame.index <= bar]                      # nothing after resolution is a price
        frame = frame[columns].astype({c: float for c in columns if c != "settled"}).astype({"settled": bool})
        frame.index = to_utc_index(frame.index)
        return frame.sort_index()

    def _resolved_created_between(self, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
        """Resolved binary markets created in [start, end), newest first (the search API's deep-pagination order)."""
        out: list[dict[str, Any]] = []
        cursor, floor = _ms(end), _ms(start)
        for _ in range(40):                                        # hard stop: 40,000 markets
            page = self.http.get_json(f"{API}/search-markets", params={"term": "", "filter": "resolved", "contractType": "BINARY", "sort": "newest",
                                                                       "beforeTime": cursor, "limit": _PAGE})
            out.extend(m for m in page if floor <= int(m["createdTime"]) < _ms(end))
            if len(page) < _PAGE or min(int(m["createdTime"]) for m in page) < floor:
                break
            cursor = min(int(m["createdTime"]) for m in page)
        unique = {m["id"]: m for m in out}
        return sorted(unique.values(), key=lambda m: (int(m["createdTime"]), m["id"]))

    def _events(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        name, _, options = symbol.partition("@")
        if name != "resolved":
            raise ValueError("manifold events symbol must look like 'resolved' or 'resolved@<hours>+<min bettors>'")
        hours_text, _, bettors_text = options.partition("+")
        horizon = pd.Timedelta(hours=float(hours_text) if hours_text else DEFAULT_HORIZON_HOURS)
        min_bettors = int(bettors_text) if bettors_text else DEFAULT_MIN_BETTORS
        if horizon <= pd.Timedelta(0):
            raise ValueError("the entry horizon must be positive")
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        start = start if start is not None else end - pd.Timedelta(days=7)
        if end - start > pd.Timedelta(days=62):
            raise ValueError("manifold events: the creation window is capped at 62 days (one request per market)")
        rows: list[dict[str, Any]] = []
        for m in self._resolved_created_between(start, end):
            if m.get("mechanism") != "cpmm-1" or m.get("outcomeType") != "BINARY" or not m.get("isResolved") or m.get("closeTime") is None:
                continue
            if m.get("resolutionTime") is None or int(m.get("uniqueBettorCount") or 0) < min_bettors:
                continue
            resolution = m.get("resolution")
            value = settlement_value(resolution, m.get("resolutionProbability"))
            if value is None and resolution != "CANCEL":
                continue
            created, resolved = _when(m["createdTime"]), _when(m["resolutionTime"])
            closed = min(_when(m["closeTime"]), resolved)
            entry = closed - horizon
            if entry <= created:
                continue                                           # the market did not exist yet at the horizon
            recent = self.http.get_json(f"{API}/bets", params={"contractId": m["id"], "limit": 5, "beforeTime": _ms(entry) + 1})
            last = [b for b in recent if not b.get("isRedemption") and b.get("probAfter") is not None and 0.0 < float(b["probAfter"]) < 1.0][:1]
            if not last:
                continue                                           # no bet yet at the horizon: no observed price
            price = float(last[0]["probAfter"])
            liquidity = float(m.get("totalLiquidity") or 0.0)
            rows.append({
                "event_id": m["id"], "question": str(m.get("question", ""))[:200], "entry_ts": entry, "settle_ts": resolved, "close_ts": closed,
                "created_ts": created, "price": price, "payoff": price if resolution == "CANCEL" else value, "resolution": resolution,
                "void": resolution == "CANCEL", "resolution_probability": m.get("resolutionProbability"),
                "price_bet_ts": _when(last[0]["createdTime"]), "unique_bettors": int(m.get("uniqueBettorCount") or 0),
                "volume": float(m.get("volume") or 0.0), "total_liquidity": liquidity, "max_stake": STAKE_SHARE_OF_LIQUIDITY * liquidity,
                "horizon_hours": horizon.total_seconds() / 3600.0})
        columns = ["event_id", "question", "entry_ts", "settle_ts", "close_ts", "created_ts", "price", "payoff", "resolution", "void",
                   "resolution_probability", "price_bet_ts", "unique_bettors", "volume", "total_liquidity", "max_stake", "horizon_hours"]
        frame = pd.DataFrame(rows, columns=columns)
        return frame.sort_values(["entry_ts", "event_id"], kind="stable").reset_index(drop=True) if len(frame) else frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The AMM's current probability. An automated market maker has no spread: bid = ask = the marginal price,
        and the cost of size is price impact (see the cost model)."""
        prob = float(self.http.get_json(f"{API}/market/{symbol}/prob")["prob"])
        return {"bid": prob, "ask": prob, "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "amm"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_bps=0.0,                                # published in the venue's open-source fee table: TAKER_FEE_CONSTANT = 0, FLAT_TRADE_FEE = 0
            half_spread_bps=0.0,                        # an AMM quotes one marginal price, not a spread
            slippage_bps=250.0,                         # ASSUMPTION, conservative: see notes
            max_participation=0.05,
            settlement="at resolution, in mana (play money)",
            notes=("All amounts are MANA, a play-money currency: nothing here is a real-money cost or return. Published facts "
                   "(manifoldmarkets/manifold, common/src/fees.ts and calculate-cpmm.ts): trading fees are currently zero (a taker fee "
                   "applied from 2024-04-16 for a period; the fee actually charged on each historical bet is in the bars' `fees_mana` "
                   "column); binary markets are a constant-product AMM, YES^p * NO^(1-p) = k, so every purchase moves the price against "
                   "the buyer. Assumption: the pool state at past bets is not published, so impact is modelled as a flat 2.5 % worse "
                   "fill, which is what the AMM formula gives for a stake of 5 % of a market's subsidised liquidity at a 50 % price "
                   "(stake b into pools y = n = L: shares = L + b - L^2/(L + b); b = 0.05 L pays 0.512 per share instead of 0.500). "
                   "Event rows carry `max_stake` = 5 % of the market's liquidity so bets stay inside that regime; resting limit orders, "
                   "which add depth, are ignored. Not modelled: loans, daily bonuses, liquidity provision, selling before resolution."),
            sources=("https://github.com/manifoldmarkets/manifold/blob/main/common/src/fees.ts",
                     "https://github.com/manifoldmarkets/manifold/blob/main/common/src/calculate-cpmm.ts",
                     "https://docs.manifold.markets/api", "https://docs.manifold.markets/faq"))
