"""EVE Online regional markets — the official ESI API, no key.

Source: https://esi.evetech.net/latest (`/markets/{region_id}/history/`, `/markets/{region_id}/orders/`,
`/markets/{region_id}/types/`, `/universe/names/`, `/universe/types/{type_id}/`). Verified reachable on 2026-11-21.

EVE's markets are real, liquid, order-driven books: every item is traded by players through station-bound limit
orders, with a public order book, public daily history, a sales tax and broker fees. Prices are in ISK (in-game
currency). Converting ISK to real money is against the game's rules, so this is a research / sandbox market, not an
investable one. That is context rather than a data limitation: the markets are genuinely tradable in-game and
fully testable here.

Instruments are (region, type) pairs, symbol `"<region_id>:<type_id>"`:
  * `10000002:34` = Tritanium in The Forge, the region of Jita, the main trade hub.
  * `19000001:44992` = PLEX. PLEX trades in its own game-wide market region (id 19000001, which ESI names "GPMR-01"),
    not in The Forge: ESI returns an empty history for `10000002:44992`.

What the source gives, and what this adapter does with it
  * `DataKind.BARS`, daily only. ESI publishes per day `average`, `highest`, `lowest`, `volume` (units) and
    `order_count`. THERE IS NO OPEN OR CLOSE. Rule: `high` = highest, `low` = lowest, `open` = `close` = the day's
    average price, `volume` = units traded. `average` and `order_count` are kept as extra columns.
  * History depth, measured 2026-11-21: 415 daily rows per liquid (region, type), 2025-10-01 to 2026-11-19 — about
    13.5 months, ROLLING (older days drop out; deeper history exists only in third-party daily dumps, not used here).
    A day appears after the daily refresh at about 11:05 UTC, so every returned day is complete. Liquid types have a
    row for every calendar day; illiquid types have gaps on days with no trade, and they stay gaps.
  * The daily statistics are the game's own and are passed through untouched, including the odd ones: Mexallon in
    The Forge on 2025-12-24 is published with lowest = average = highest = 32.35 between days averaging 40.51 and
    51.10. Because open = close = average, such a row shows up as a large one-day return.
  * The order book is a live snapshot only (ESI keeps no book history), so it is served through `live_quote()` and
    `order_book()` rather than as a historical data kind. For The Forge the quote is the best buy and best sell among
    orders located in Jita IV - Moon 4 - Caldari Navy Assembly Plant (station 60003760); elsewhere it is region-wide.

Frictions (see `cost_model`): broker fee and sales tax at the base, unskilled rates, and a cap on the share of each
day's real traded volume. There is no short selling in EVE; use long-only strategies.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

ESI = "https://esi.evetech.net/latest"
_DS = {"datasource": "tranquility"}
THE_FORGE, PLEX_REGION, JITA_4_4 = 10000002, 19000001, 60003760
PLEX = f"{PLEX_REGION}:44992"

BARS_RULE = "no true open/close in the source: high = highest, low = lowest, open = close = the day's average price, volume = units traded"

# ---- the game's market fees ------------------------------------------------------------------------------------------
#: Sales tax, paid by the SELLER on every sale. Base (no skills) rate: 7.5 % since the 2025-03-12 release (patch notes
#: "Version 22.02": "Sales Tax has been increased from 4% to 7.5%"). The Accounting skill cuts it by 11 % per level (3.375 % at V).
SALES_TAX_BASE = 0.075
SALES_TAX_BEFORE_2025_03_12 = 0.04
ACCOUNTING_CUT_PER_LEVEL = 0.11
#: Broker fee, paid when a buy or sell ORDER (anything but an immediate trade) is placed: 3 % of the order value at NPC stations
#: with no skills or standings, reduced by Broker Relations (0.3 points per level) and standings to a floor of 1 %; minimum 100 ISK.
BROKER_FEE_BASE = 0.03
BROKER_FEE_FLOOR = 0.01
BROKER_FEE_MIN_ISK = 100.0
_SOURCES = ("https://wiki.eveuniversity.org/Tax", "https://wiki.eveuniversity.org/Trading",
            "https://www.eveonline.com/news/view/patch-notes-version-22-02", "https://esi.evetech.net/ui/")

#: Curated liquid set (symbol: name). Names are resolved live through ESI when instruments are built.
_MINERALS = {"34": "Tritanium", "35": "Pyerite", "36": "Mexallon", "37": "Isogen", "38": "Nocxium", "39": "Zydrine", "40": "Megacyte", "11399": "Morphite"}
_OTHER = {"40520": "Large Skill Injector", "40519": "Skill Extractor", "16274": "Helium Isotopes", "17888": "Nitrogen Isotopes", "16273": "Liquid Ozone",
          "28668": "Nanite Repair Paste", "2048": "Damage Control II", "587": "Rifter", "621": "Caracal", "24698": "Drake", "638": "Raven",
          "12005": "Ishtar", "17715": "Gila", "29984": "Tengu"}
_CURATED = (PLEX,) + tuple(f"{THE_FORGE}:{t}" for t in (*_MINERALS, *_OTHER))


def _split(symbol: str) -> tuple[int, int]:
    region, sep, type_id = str(symbol).partition(":")
    if not sep or not region.isdigit() or not type_id.isdigit():
        raise KeyError(f"eve_online symbols look like '<region_id>:<type_id>' (e.g. '10000002:34'), got {symbol!r}")
    return int(region), int(type_id)


def sales_tax(accounting_level: int = 0) -> float:
    """Sales tax as a fraction of the sale for a character with the Accounting skill at `accounting_level` (0-5)."""
    if not 0 <= accounting_level <= 5:
        raise ValueError("accounting_level must be 0..5")
    return SALES_TAX_BASE * (1.0 - ACCOUNTING_CUT_PER_LEVEL * accounting_level)


@register
class EveOnline(MarketAdapter):
    id = "eve_online"
    name = "EVE Online regional markets (ESI)"
    market_types = (MarketType.VIRTUAL_ECONOMY,)
    source_url = ESI
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.VIRTUAL_ECONOMY: (
        "Daily bars only, with " + BARS_RULE + ". ESI keeps a rolling window of about 13.5 months of daily history (415 rows on 2026-11-21), so fixed "
        "historical windows age out of the source. The order book is a live snapshot with no history (live_quote / order_book only), so fills are "
        "modelled at the day's average price. The seller-only sales tax is charged half on each side of a trade because the bar engine's fee hook "
        "has no trade direction; relist fees, hauling between stations and order-book queueing are not modelled.")}
    # ESI keeps about 13.5 rolling months: these fixed windows must be moved forward about once a year.
    verify_spec = (
        {"symbol": f"{THE_FORGE}:34", "kind": "bars", "interval": "1d", "start": "2026-01-01", "end": "2026-11-01", "min_rows": 304},
        {"symbol": PLEX, "kind": "bars", "interval": "1d", "start": "2026-06-01", "end": "2026-11-01", "min_rows": 153},
    )
    research_universes = {
        "plex_and_minerals": {"symbols": [PLEX] + [f"{THE_FORGE}:{t}" for t in _MINERALS], "interval": "1d", "start": "2025-11-01", "end": "2026-11-01"},
        "jita_liquid": {"symbols": [f"{THE_FORGE}:{t}" for t in ("40520", "40519", "16274", "17888", "28668", "2048")], "interval": "1d",
                        "start": "2025-11-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.35)
        self._names: dict[int, str] = {}
        self._types: dict[int, dict[str, Any]] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    def _resolve(self, ids: list[int]) -> dict[int, str]:
        """Names for region / type / station ids through POST /universe/names/ (at most 1000 ids per call)."""
        todo = sorted({i for i in ids if i not in self._names})
        for at in range(0, len(todo), 1000):
            for row in self.http.post_json(f"{ESI}/universe/names/", todo[at:at + 1000], params=_DS):
                self._names[int(row["id"])] = row["name"]
        return {i: self._names[i] for i in ids}

    def _type(self, type_id: int) -> dict[str, Any]:
        if type_id not in self._types:
            self._types[type_id] = self.http.get_json(f"{ESI}/universe/types/{type_id}/", params=_DS)
        return self._types[type_id]

    def instrument(self, symbol: str, detail: bool = True) -> Instrument:
        """`symbol` is "<region_id>:<type_id>". Names (and, with `detail`, the type's packaged volume) come from ESI."""
        region, type_id = _split(symbol)
        try:
            names = self._resolve([region, type_id])
        except Exception as exc:
            raise KeyError(f"eve_online cannot resolve {symbol!r} through ESI: {exc}") from exc
        info = self._type(type_id) if detail else {}
        return Instrument(
            adapter=self.id, symbol=f"{region}:{type_id}", market_type=MarketType.VIRTUAL_ECONOMY, name=f"{names[type_id]} ({names[region]})",
            base=names[type_id], quote="ISK", lot_size=1.0, settlement="physical",
            meta={"region_id": region, "region": names[region], "type_id": type_id, "packaged_volume_m3": info.get("packaged_volume"),
                  "group_id": info.get("group_id"), "market_group_id": info.get("market_group_id"),
                  "hub_station_id": JITA_4_4 if region == THE_FORGE else None, "bars": BARS_RULE, "short_selling": False,
                  "currency": "ISK (in-game); real-money trading is against the game's rules - research/sandbox market"})

    def list_instruments(self, all: bool = False, region: int = THE_FORGE, **_: Any) -> list[Instrument]:
        """A curated liquid set by default: PLEX, the eight minerals, skill injectors, fuel, and major ships/modules in The Forge.
        `all=True` lists every type with an open order in `region` (about 16 pages of ids plus name lookups; no per-type details)."""
        if not all:
            return [self.instrument(s) for s in _CURATED]
        ids, page, pages = [], 1, 1
        while page <= pages:
            resp = self.http.request("GET", f"{ESI}/markets/{int(region)}/types/", params={**_DS, "page": page})
            ids.extend(int(i) for i in resp.json())
            pages, page = int(resp.headers.get("x-pages", 1)), page + 1
        self._resolve([int(region)] + ids)
        return [self.instrument(f"{int(region)}:{i}", detail=False) for i in sorted(set(ids))]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Daily history with date in [start, end). ESI returns its whole rolling window (about 13.5 months) in one call."""
        if kind is not DataKind.BARS or interval != "1d":
            raise ValueError("eve_online serves daily bars only (the order book is a live snapshot: see live_quote / order_book)")
        region, type_id = _split(symbol)
        rows = self.http.get_json(f"{ESI}/markets/{region}/history/", params={**_DS, "type_id": type_id})
        if not rows:
            raise ValueError(f"eve_online: ESI has no market history for {symbol} (PLEX trades in region {PLEX_REGION}, not in The Forge)")
        frame = pd.DataFrame(rows)
        frame.index = to_utc_index(frame["date"])
        avg = frame["average"].astype(float)
        out = pd.DataFrame({
            "open": avg, "high": pd.concat([frame["highest"].astype(float), avg], axis=1).max(axis=1),
            "low": pd.concat([frame["lowest"].astype(float), avg], axis=1).min(axis=1), "close": avg,
            "volume": frame["volume"].astype(float), "average": avg, "order_count": frame["order_count"].astype("int64")}).sort_index()
        today = pd.Timestamp.now(tz="UTC").normalize()                       # a day is only published once it is over; guard anyway
        lo = start if start is not None else out.index[0]
        hi = min(end, today) if end is not None else today
        return out[(out.index >= lo) & (out.index < hi)]

    def order_book(self, symbol: str) -> pd.DataFrame:
        """The live order book for one (region, type): one row per open order (price, volume_remain, is_buy_order, location_id,
        range, issued). A snapshot — ESI refreshes it about every five minutes and keeps no history."""
        region, type_id = _split(symbol)
        orders, page, pages = [], 1, 1
        while page <= pages:
            resp = self.http.request("GET", f"{ESI}/markets/{region}/orders/", params={**_DS, "order_type": "all", "type_id": type_id, "page": page})
            orders.extend(resp.json())
            pages, page = int(resp.headers.get("x-pages", 1)), page + 1
        return pd.DataFrame(orders)

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """Best buy (`bid`) and best sell (`ask`) from the live book: at Jita 4-4 for The Forge, region-wide elsewhere."""
        region, _ = _split(symbol)
        book = self.order_book(symbol)
        scope = "region"
        if region == THE_FORGE and len(book):
            book, scope = book[book["location_id"] == JITA_4_4], "Jita IV - Moon 4 - Caldari Navy Assembly Plant"
        buys, sells = book[book["is_buy_order"]] if len(book) else book, book[~book["is_buy_order"]] if len(book) else book
        if not len(buys) or not len(sells):
            raise ValueError(f"eve_online: the live book for {symbol} has no two-sided market ({scope})")
        bid, ask = float(buys["price"].max()), float(sells["price"].min())
        return {"bid": bid, "ask": ask, "bid_size": float(buys.loc[buys["price"] == bid, "volume_remain"].sum()),
                "ask_size": float(sells.loc[sells["price"] == ask, "volume_remain"].sum()), "scope": scope,
                "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument, accounting_level: int = 0, broker_fee: float = BROKER_FEE_BASE) -> CostModel:
        """Order-based trading at the base, unskilled rates (the conservative default).

        Each trade is a limit order assumed filled at the day's average price: a 3 % broker fee on placing it (buy or sell) and,
        on sells only, the 7.5 % sales tax. A round trip therefore costs 3 % + 3 % + 7.5 % = 13.5 % of notional. The bar engine's
        fee hook is not told the trade direction, so the sales tax is charged half on each side: 3 % + 3.75 % = 6.75 % per side.
        Pass `accounting_level` (0-5) and a `broker_fee` fraction (floor 1 %) for a trained character: at Accounting V and the
        1 % floor a round trip costs 1 % + 1 % + 3.375 % = 5.375 %."""
        if not BROKER_FEE_FLOOR <= broker_fee <= BROKER_FEE_BASE:
            raise ValueError(f"broker_fee must be between {BROKER_FEE_FLOOR} and {BROKER_FEE_BASE} (NPC station rates)")
        tax = sales_tax(accounting_level)
        base = accounting_level == 0 and broker_fee == BROKER_FEE_BASE
        return CostModel(
            fee_bps=round((broker_fee + tax / 2.0) * 1e4, 4),
            min_fee=BROKER_FEE_MIN_ISK,                       # the broker fee is at least 100 ISK per order
            half_spread_bps=0.0,                              # limit orders do not cross the spread; the broker fee is the price of that
            slippage_bps=0.0,
            impact_coeff=0.03,                                # assumption (sqrt law)
            max_participation=0.05,                           # assumption: at most 5 % of the day's real traded units
            settlement="T+0 (items delivered in the order's station; moving them elsewhere means hauling)",
            notes=(f"Published facts: sales tax {tax:.4%} of each sale ({'base rate, no skills' if accounting_level == 0 else f'Accounting {accounting_level}'}; "
                   "base 7.5 % since 2025-03-12, 4 % before; Accounting cuts it 11 % per level to 3.375 %), paid by the seller - charged here as half per "
                   f"side because the engine fee hook has no trade direction; broker fee {broker_fee:.2%} of every order placed "
                   f"({'base NPC-station rate, no skills or standings' if broker_fee == BROKER_FEE_BASE else 'reduced by skills/standings'}; base 3 %, "
                   "Broker Relations and standings reduce it to a floor of 1 %; minimum 100 ISK). "
                   + ("These are the base, unskilled rates: the conservative default. " if base else "")
                   + "Assumptions: every trade is a limit order filled at the day's average price (no spread crossed), at most 5 % of the day's real "
                   "volume, sqrt impact 0.03. Ignored: relist fees when an order is modified (half the broker fee again by default), the 0.5 % SCC "
                   "surcharge and owner fees in player structures, hauling and its risk. No short selling exists. Prices are ISK; converting ISK to real "
                   "money breaks the game's rules, so results are research/sandbox numbers for a market that is genuinely tradable in-game."),
            sources=_SOURCES)
