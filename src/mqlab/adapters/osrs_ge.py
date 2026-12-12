"""Old School RuneScape Grand Exchange — OSRS Wiki real-time prices API, no key.

Source: https://prices.runescape.wiki/api/v2/osrs (`/timeseries`, `/latest`, `/mapping`; documented at
https://oldschool.runescape.wiki/w/RuneScape:Real-time_Prices). Verified reachable on 2026-11-21. The API asks for a
descriptive User-Agent naming the tool; the shared client's generic `mqlab-research` agent is sent, with no contact details.

The Grand Exchange is a real, liquid, order-driven market: 4,000+ items, two-sided prices, real volumes, a real
transaction tax and real purchase limits. Prices are in gp (in-game coins). Converting gp to real money is against
the game's rules, so this is a research / sandbox market, not an investable one. That is context rather than a data
limitation: the market itself is genuinely tradable in-game and fully testable here.

What the source gives, and what this adapter does with it
  * Per bucket the API reports `avgHighPrice` (average price of instant-BUY trades: a buyer crossing to a resting sell
    offer, i.e. the ask side), `avgLowPrice` (average instant-SELL price, the bid side) and the units traded on each
    side. Bucket timestamps mark the bucket START, and only completed buckets are returned.
  * `DataKind.QUOTES`: `ask` = avgHighPrice, `bid` = avgLowPrice, `ask_volume` / `bid_volume` = units traded on each
    side in the bucket (traded volume, NOT resting size). A side with no trade in the bucket is NaN.
  * `DataKind.BARS`: THE SOURCE HAS NO OPEN OR CLOSE. Rule: `high` / `low` are the bucket's real high-side and low-side
    average prices, `open` = `close` = the bucket mid `(avgHighPrice + avgLowPrice) / 2`, `volume` = total units traded
    (both sides). The raw sides are kept in `avg_high_price`, `avg_low_price`, `high_volume`, `low_volume`. On the few
    buckets where the two averages are crossed (the instant-sell average above the instant-buy average, which happens
    when the price moves inside the bucket) `high` is the larger and `low` the smaller, so the bar stays valid.
    Buckets where either side did not trade are omitted from bars (no mid exists); nothing is filled.
  * History depth, measured 2026-11-21 — the time-series is a ROLLING window, not an archive:
        1d : v2 `lookback=1y`  -> 365 daily buckets (one year)
        6h : v1 `timestep=6h`  -> 365 buckets, about 91 days   (v2 `lookback=30d` gives only 120)
        1h : v1 `timestep=1h`  -> 365 buckets, about 15 days   (v2 `lookback=7d` gives only 168)
        5m : v1 `timestep=5m`  -> 365 buckets, about 30 hours  (v2 `lookback=24h` gives only 288)
    The wiki says v1 "is still available but may be removed"; for 5m/1h/6h the adapter asks v1 first because it is
    deeper and falls back to v2. v1 averages are whole gp, v2 averages carry up to two decimals.
    The all-item bucket endpoints (`/24h?timestamp=`, `/6h`, `/1h`, `/5m`) do reach back to 2021, but cost one request
    per bucket for every item at once; this adapter does not page them.
  * Volumes: the wiki states that data before 30 September 2026 "came from RuneLite only" (trades seen by that client)
    and that newer data "comes from Jagex, which includes all game clients". Earlier volumes are therefore a sample
    (a lower bound on true volume) and there is a level shift in volume at that date.

Frictions (see `cost_model`): the Grand Exchange tax (and the bond conversion fee), the 4-hour buy limit and the measured
bid/ask spread.
No short selling exists on the Grand Exchange; use long-only strategies.
"""
from __future__ import annotations

import math
import time
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://prices.runescape.wiki/api/v2/osrs"
BASE_V1 = "https://prices.runescape.wiki/api/v1/osrs"
WIKI_GE = "https://oldschool.runescape.wiki/w/Grand_Exchange"
_STEP_S = {"5m": 300, "1h": 3600, "6h": 21600, "1d": 86400}
_V2_LOOKBACK = {"5m": "24h", "1h": "7d", "6h": "30d", "1d": "1y"}
_V1_TIMESTEP = {"5m": "5m", "1h": "1h", "6h": "6h"}          # deeper than v2 for these steps (365 buckets)
_PER_DAY = {"5m": 288.0, "1h": 24.0, "6h": 4.0}

BARS_RULE = ("no true open/close in the source: high/low = the bucket's high-side (instant-buy) and low-side (instant-sell) average prices, "
             "open = close = their mid, volume = units traded on both sides")

#: Curated, very liquid items (id: name). Names are checked against the live `/mapping` when instruments are built.
_LIQUID = {
    "13190": "Old school bond", "4151": "Abyssal whip", "20997": "Twisted bow", "22486": "Scythe of Vitur (uncharged)",
    "27277": "Tumeken's shadow (uncharged)", "13652": "Dragon claws", "2363": "Runite bar", "561": "Nature rune", "560": "Death rune",
    "565": "Blood rune", "2": "Steel cannonball", "12934": "Zulrah's scales", "385": "Shark", "536": "Dragon bones", "453": "Coal",
    "1515": "Yew logs", "1513": "Magic logs", "451": "Runite ore",
}

# ---- the Grand Exchange tax ("convenience fee"), from the wiki page and the two update posts it cites ---------------
#: (effective from, rate). 9 Dec 2021: 1 % ("Grand Exchange Tax & Item Sink" update). 29 May 2025: 2 % ("Yama CAs & More!").
TAX_SCHEDULE = ((pd.Timestamp("2025-05-29", tz="UTC"), 0.02), (pd.Timestamp("2021-12-09", tz="UTC"), 0.01))
TAX_CAP_GP = 5_000_000          # per item, unchanged since 2021 (binds above 500m gp at 1 %, above 250m gp at 2 %)
MAX_VOLUME_SHARE = 0.10         # assumption: never take more than 10 % of a bucket's reported volume
#: Bonds are tax-exempt but a bond becomes untradeable once bought; making it tradeable again costs 10 % of its Grand Exchange value.
BOND_ID, BOND_CONVERSION_FEE = "13190", 0.10
#: Exempt since the tax began (9 Dec 2021): bonds and new-player tools.
_EXEMPT_2021 = ("Old school bond", "Chisel", "Gardening trowel", "Glassblowing pipe", "Hammer", "Needle", "Pestle and mortar", "Rake",
                "Saw", "Secateurs", "Seed dibber", "Shears", "Spade", "Watering can")
#: Added on 29 May 2025: low-level food, energy potions, teleports, early ammunition and mind runes.
_EXEMPT_2025 = ("Energy potion(1)", "Energy potion(2)", "Energy potion(3)", "Energy potion(4)", "Bronze arrow", "Bronze dart", "Iron arrow",
                "Iron dart", "Mind rune", "Steel arrow", "Steel dart", "Bass", "Bread", "Cake", "Cooked chicken", "Cooked meat", "Herring",
                "Lobster", "Mackerel", "Meat pie", "Pike", "Salmon", "Shrimps", "Tuna", "Ardougne teleport (tablet)", "Camelot teleport (tablet)",
                "Civitas illa fortis teleport", "Falador teleport (tablet)", "Games necklace(8)", "Kourend castle teleport (tablet)",
                "Lumbridge teleport (tablet)", "Ring of dueling(8)", "Teleport to house (tablet)", "Varrock teleport (tablet)")
_EXEMPT = {n.lower() for n in _EXEMPT_2021 + _EXEMPT_2025}


def ge_tax_rate(when: Any = None) -> float:
    """The tax rate in force at `when` (default: now). 0 before 9 Dec 2021, 1 % until 28 May 2025, 2 % since."""
    ts = pd.Timestamp.now(tz="UTC") if when is None else pd.Timestamp(when)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return next((rate for start, rate in TAX_SCHEDULE if ts >= start), 0.0)


def ge_tax(price: float, when: Any = None, exempt: bool = False) -> float:
    """Tax in gp the SELLER pays per item sold at `price`: rate x price rounded DOWN to a whole coin, capped at 5m gp.

    Rounding down makes cheap items free: below 50 gp at 2 % (below 100 gp at 1 %). Buyers pay nothing."""
    if exempt or price <= 0:
        return 0.0
    return float(min(math.floor(round(price * ge_tax_rate(when), 6)), TAX_CAP_GP))


@register
class OsrsGrandExchange(MarketAdapter):
    id = "osrs_ge"
    name = "Old School RuneScape Grand Exchange (OSRS Wiki prices)"
    market_types = (MarketType.VIRTUAL_ECONOMY,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.QUOTES)
    intervals = ("1d", "6h", "1h", "5m")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "quotes"
    limitations = {MarketType.VIRTUAL_ECONOMY: (
        "Bars have " + BARS_RULE + ". History is a rolling window of the last 365 buckets per step (1d: one year; 6h: about 91 days; "
        "1h: about 15 days; 5m: about 30 hours), so fixed historical windows age out of the source. Volumes before 2026-09-30 are trades seen by "
        "the RuneLite client only (a sample); later volumes cover all clients. The sell-only tax is charged half on each side of a trade and the "
        "4-hour buy limit is approximated by a share-of-volume cap, because the bar engine's fee and liquidity hooks know neither trade direction "
        "nor absolute unit limits.")}
    # The source keeps one rolling year of daily buckets: these fixed windows must be moved forward about once a year.
    verify_spec = (
        {"symbol": "4151", "kind": "bars", "interval": "1d", "start": "2026-06-01", "end": "2026-11-01", "min_rows": 153},
        {"symbol": "561", "kind": "quotes", "interval": "1d", "start": "2026-08-01", "end": "2026-11-01", "min_rows": 92},
    )
    research_universes = {
        "liquid_mixed": {"symbols": ["13190", "4151", "2363", "561", "560", "2", "12934", "536"], "interval": "1d", "start": "2025-12-01", "end": "2026-11-01"},
        "high_value": {"symbols": ["20997", "22486", "27277", "13652"], "interval": "1d", "start": "2025-12-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0)
        self._mapping: dict[str, dict[str, Any]] = {}
        self._stats: dict[str, dict[str, float] | None] = {}

    def annualization(self, interval: str = "1d") -> float:
        return self.trading_days * _PER_DAY[interval] if interval in _PER_DAY else super().annualization(interval)

    # ---- instruments --------------------------------------------------------------------------------------
    def _items(self) -> dict[str, dict[str, Any]]:
        if not self._mapping:
            self._mapping = {str(item["id"]): item for item in self.http.get_json(f"{BASE}/mapping")}
        return self._mapping

    def instrument(self, symbol: str) -> Instrument:
        """`symbol` is the item id ("4151" = Abyssal whip). Metadata comes from the live `/mapping`."""
        item = self._items().get(str(symbol))
        if item is None:
            raise KeyError(f"osrs_ge has no tradeable item with id {symbol!r}")
        return Instrument(
            adapter=self.id, symbol=str(symbol), market_type=MarketType.VIRTUAL_ECONOMY, name=item["name"], base=item["name"], quote="GP",
            tick_size=1.0, lot_size=1.0, settlement="physical",
            meta={"buy_limit_4h": item.get("limit"), "members": bool(item.get("members")), "high_alch": item.get("highalch"),
                  "low_alch": item.get("lowalch"), "store_value": item.get("value"), "tax_exempt": item["name"].lower() in _EXEMPT,
                  "resale_fee_frac": BOND_CONVERSION_FEE if str(symbol) == BOND_ID else 0.0,
                  "bars": BARS_RULE, "short_selling": False,
                  "currency": "gp (in-game coins); real-money trading is against the game's rules - research/sandbox market"})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """A curated set of very liquid items by default; `all=True` lists every item in `/mapping` (one request, ~4,700 items)."""
        ids = list(self._items()) if all else [i for i in _LIQUID if i in self._items()]
        return [self.instrument(i) for i in ids]

    # ---- data ---------------------------------------------------------------------------------------------
    def _series(self, symbol: str, interval: str) -> list[dict[str, Any]]:
        step = _STEP_S[interval]
        if interval in _V1_TIMESTEP:
            try:
                return self.http.get_json(f"{BASE_V1}/timeseries", params={"timestep": _V1_TIMESTEP[interval], "id": symbol})["data"]
            except HttpError:
                pass        # v1 has been announced as removable: fall back to the shallower v2 window
        payload = self.http.get_json(f"{BASE}/timeseries", params={"lookback": _V2_LOOKBACK[interval], "id": symbol})
        if int(payload.get("timestep", step)) != step:      # the wiki warns the v2 timestep "is NOT guaranteed"
            raise ValueError(f"osrs_ge: lookback {_V2_LOOKBACK[interval]} now returns a {payload.get('timestep')}s step, not {step}s")
        return payload["data"]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Buckets with start time in [start, end). Only the rolling window the source keeps can be returned (see module docstring)."""
        if interval not in _STEP_S:
            raise ValueError(f"interval must be one of {list(_STEP_S)}")
        self.instrument(symbol)                                  # unknown ids fail here, not as an empty frame
        step, now_s = _STEP_S[interval], time.time()
        lo = start.timestamp() if start is not None else -math.inf
        hi = end.timestamp() if end is not None else math.inf
        rows = [r for r in self._series(str(symbol), interval) if lo <= r["timestamp"] < hi and r["timestamp"] + step <= now_s]
        frame = pd.DataFrame({
            "ask": [r.get("avgHighPrice") for r in rows], "bid": [r.get("avgLowPrice") for r in rows],
            "ask_volume": [r.get("highPriceVolume") or 0 for r in rows], "bid_volume": [r.get("lowPriceVolume") or 0 for r in rows],
        }, index=to_utc_index([r["timestamp"] for r in rows], unit="s"), dtype="float64")
        if kind is DataKind.QUOTES:
            return frame.dropna(subset=["bid", "ask"], how="all")[["bid", "ask", "bid_volume", "ask_volume"]]
        if kind is not DataKind.BARS:
            raise ValueError(f"osrs_ge serves bars and quotes, not {kind.value}")
        both = frame.dropna(subset=["bid", "ask"])               # a mid needs both sides; one-sided buckets stay a gap
        mid = (both["ask"] + both["bid"]) / 2.0
        return pd.DataFrame({
            "open": mid, "high": both[["ask", "bid"]].max(axis=1), "low": both[["ask", "bid"]].min(axis=1), "close": mid,
            "volume": both["ask_volume"] + both["bid_volume"], "avg_high_price": both["ask"], "avg_low_price": both["bid"],
            "high_volume": both["ask_volume"], "low_volume": both["bid_volume"]})

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """Latest instant-sell (`bid`) and instant-buy (`ask`) TRADE prices from `/latest` — last trades on each side, not a resting book."""
        last = self.http.get_json(f"{BASE}/latest", params={"id": symbol})["data"][str(symbol)]
        stamp = min(t for t in (last.get("highTime"), last.get("lowTime")) if t)
        return {"bid": float(last["low"]), "ask": float(last["high"]), "bid_ts": last.get("lowTime"), "ask_ts": last.get("highTime"),
                "ts": pd.Timestamp(stamp, unit="s", tz="UTC").isoformat(), "source": "last_trades"}

    # ---- frictions ----------------------------------------------------------------------------------------
    @staticmethod
    def sell_cost(instrument: Instrument, price: float, when: Any = None) -> float:
        """gp it costs to SELL one unit at `price`: the Grand Exchange tax, plus for bonds the 10 % fee to make a bought bond tradeable again."""
        return ge_tax(price, when, exempt=bool(instrument.meta.get("tax_exempt"))) + float(instrument.meta.get("resale_fee_frac") or 0.0) * price

    def daily_stats(self, symbol: str) -> dict[str, float] | None:
        """Median half-spread (bps of mid) and the busiest day's units traded, measured on the cached daily quotes (the source's
        whole rolling year, fetched once). None if the quotes cannot be fetched."""
        if symbol not in self._stats:
            try:
                q = self.history(symbol, DataKind.QUOTES, None, None, "1d").dropna(subset=["bid", "ask"])
                mid = (q["ask"] + q["bid"]) / 2.0
                self._stats[symbol] = {"half_spread_bps": float(((q["ask"] - q["bid"]).abs() / 2.0 / mid).median() * 1e4),
                                       "max_daily_volume": float((q["ask_volume"] + q["bid_volume"]).max()), "days": float(len(q))} if len(q) else None
            except Exception:       # no network and no cache: the cost model says so instead of pretending to have measured
                self._stats[symbol] = None
        return self._stats[symbol]

    def cost_model(self, instrument: Instrument) -> CostModel:
        """Tax from the game's rules, spread measured from the real quotes, buy limit mapped to a share-of-volume cap.

        Tax (published): the seller pays `floor(rate x price)` per item, capped at 5,000,000 gp per item; 2 % since 29 May 2025
        (1 % from 9 Dec 2021; none before); bonds and a list of low-level items are exempt. The bar engine's fee hook is not told
        whether a trade is a buy or a sell, so HALF the per-item tax is charged on each side: a round trip pays the full tax.
        Bonds pay no tax, but a bond bought on the exchange is untradeable until converted for 10 % of its value; that resale
        fee is charged the same way (5 % per side).
        Buy limit (published): at most `buy_limit_4h` units per account per 4 hours, i.e. 6 x limit per day. The engine caps
        trades as a share of a bar's volume, so `max_participation` = min(10 %, 6 x limit / units traded on the BUSIEST day of
        the measured year). The ratio is the same at every bar size (limit and volume both scale with time). On the busiest
        day the cap equals the buy limit; on every other measured day it is tighter than the game, so a backtest inside the
        measured year never buys more than the daily allowance. It is conservative twice over: the cap also binds sells
        (which the game does not limit), and volumes before 2026-09-30 are a RuneLite-only sample of true volume."""
        exempt = bool(instrument.meta.get("tax_exempt"))
        limit = instrument.meta.get("buy_limit_4h")
        stats = self.daily_stats(instrument.symbol)
        if stats:
            half_spread, measured = stats["half_spread_bps"], f"median of {int(stats['days'])} daily buckets"
            by_limit = 6.0 * float(limit) / stats["max_daily_volume"] if limit and stats["max_daily_volume"] > 0 else MAX_VOLUME_SHARE
        else:
            half_spread, measured, by_limit = 150.0, "NOT measured (quotes unavailable): 150 bps is an assumption", 0.01
        return CostModel(
            fee_fn=lambda price, quantity: 0.5 * quantity * self.sell_cost(instrument, price),
            half_spread_bps=round(half_spread, 2),               # instant buys pay the ask, instant sells receive the bid
            impact_coeff=0.02,                                   # assumption (sqrt law); small because participation is capped
            max_participation=max(min(MAX_VOLUME_SHARE, by_limit), 1e-5),
            settlement="T+0 (items and coins exchange instantly)",
            notes=("Published facts: Grand Exchange tax " + ("- this item is EXEMPT" + (", but a bought bond is untradeable until converted for 10 % of its "
                   "value, charged here as 5 % per side" if instrument.meta.get("resale_fee_frac") else "") if exempt else "2 % of the sale price per item, rounded down, capped "
                   "at 5,000,000 gp per item (2 % since 2025-05-29; 1 % from 2021-12-09; none before), paid by the seller - charged here as half per "
                   "side because the engine fee hook has no trade direction") + f"; buy limit {limit} units per 4 hours. Measured: half-spread = "
                   f"{measured} of (instant-buy avg - instant-sell avg) / 2. Assumptions: the 10 % cap on a bucket's volume, the impact coefficient, "
                   "taker fills on both sides, and mapping the buy limit to max_participation = min(10 %, 6 x limit / units traded on the busiest measured day), which also caps sells. "
                   "No short selling exists. Prices are gp; converting gp to real money breaks the game's rules, so results are research/sandbox "
                   "numbers for a market that is genuinely tradable in-game."),
            sources=(WIKI_GE, "https://oldschool.runescape.wiki/w/Update:Grand_Exchange_Tax_%26_Item_Sink",
                     "https://oldschool.runescape.wiki/w/Update:Yama_CAs_%26_More!", "https://oldschool.runescape.wiki/w/Grand_Exchange/Buying_limits",
                     "https://oldschool.runescape.wiki/w/RuneScape:Real-time_Prices", "https://oldschool.runescape.wiki/w/Old_school_bond"))
