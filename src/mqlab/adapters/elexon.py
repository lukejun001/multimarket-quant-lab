"""Great Britain wholesale power — Elexon Insights (BMRS) public API, no key.

Two published prices per half-hour settlement period, both in GBP/MWh:
  * Market Index Price: the volume-weighted price of short-term (near gate closure) exchange trades, with its volume.
    Dataset MID, one row per Market Index Data Provider (APXMIDP = EPEX SPOT GB, N2EXMIDP = Nord Pool N2EX).
    `market_index` here is the volume-weighted price across providers, exactly how the BSC defines the Market Price;
    a period in which no provider reports volume has no market index (NaN, never 0 and never filled).
  * System Price: the single imbalance (cash-out) price, with the Net Imbalance Volume (positive = system short).
    System Buy Price and System Sell Price have been one number since BSC modification P305 (5 November 2015); the
    adapter serves that era only and refuses a response in which the two differ.

Endpoints (https://data.elexon.co.uk/bmrs/api/v1), verified from this machine on 2026-11-20:
  * /datasets/MID/stream?from&to                       a whole year per request; history from 2016-09-12T13:30Z
  * /balancing/settlement/system-prices/{yyyy-MM-dd}   ONE SETTLEMENT DAY per request; history served from 2016-01-01
Because system prices cost a request per day, a single fetch of `GB` or `GB-SYS` is capped at 370 days; `GB-MID`
(market index only) is cheap for any span.

Time: a settlement day is the UK local day, so it has 48 periods, 46 on the spring clock-change day and 50 on the
autumn one. Rows are stamped with the UTC start of the period (the API's own `startTime`).

Gaps: the source has whole settlement days with no Market Index Data at all (for example 16-18, 20 and 24-27 February
and 10-11 March 2021, on both MID endpoints) and the odd missing system price (period 21 of 7 January 2021). They
stay gaps: `market_index` or `system_price` is NaN for those periods and nothing is filled.

Revisions: system prices come from "the latest settlement run", so history is the reconciled value, which can differ
from the indicative price published about half an hour after the period.

Licence: BMRS data may be reused, commercially or not, with the attribution "Contains BMRS data © Elexon Limited
copyright and database right <year>" (Elexon's BMRS data licence).
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
LICENCE_URL = "https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/"
MARKET_TZ = "Europe/London"
PERIOD = pd.Timedelta(minutes=30)
MAX_SYSTEM_PRICE_DAYS = 370
_MID_FIRST = pd.Timestamp("2016-09-12T13:30Z")      # first Market Index row the API returns
_SYS_FIRST = pd.Timestamp("2016-01-01T00:00Z")      # single-price era; complete days verified from January 2016
_SERIES = {
    "GB": ("Market index price and system (imbalance) price", ("market_index", "market_index_volume", "system_price", "net_imbalance_volume")),
    "GB-MID": ("Market index price (short-term wholesale)", ("market_index", "market_index_volume")),
    "GB-SYS": ("System (imbalance) price", ("system_price", "net_imbalance_volume")),
}
_LIMITATION = ("Published prices only (research on public prices): wholesale trading needs exchange membership and imbalance settlement "
               "needs a BSC Party with an energy account (or a contract with a supplier or aggregator), so an individual cannot trade "
               "or be settled at these prices directly. The market index is a volume-weighted average, not an executable quote; "
               "system prices are the latest settlement run (revised after the day), not the indicative values known at the time; "
               "the source has whole days without market index data; "
               "no order book, no bid/offer stack, no credit or collateral rules.")


@register
class Elexon(MarketAdapter):
    id = "elexon"
    name = "GB power: market index and system (imbalance) prices (Elexon BMRS)"
    market_types = (MarketType.POWER,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("30m",)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {MarketType.POWER: _LIMITATION}
    verify_spec = (
        {"symbol": "GB", "kind": "curve", "interval": "30m", "start": "2021-01-07", "end": "2021-01-10", "min_rows": 144},
        {"symbol": "GB-MID", "kind": "curve", "interval": "30m", "start": "2023-10-01", "end": "2023-11-01", "min_rows": 1480},
    )
    research_universes = {
        "gb_spread": {"symbols": ["GB"], "interval": "30m", "start": "2025-11-01", "end": "2026-11-01"},
        "gb_market_index": {"symbols": ["GB-MID"], "interval": "30m", "start": "2017-01-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.25, timeout_s=60.0)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in _SERIES:
            raise KeyError(f"elexon serves {list(_SERIES)}; got {symbol!r}")
        name, columns = _SERIES[symbol]
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.POWER, name=f"GB {name}", base="MWh", quote="GBP", multiplier=1.0, tick_size=0.01,
            settlement="cash", tradable=False,
            meta={"columns": list(columns), "unit": "GBP/MWh (volumes in MWh)", "market_timezone": MARKET_TZ,
                  "settlement_periods_per_day": "48 (46 and 50 on clock-change days)", "gate_closure": "one hour before each settlement period",
                  "market_index_providers": {"APXMIDP": "EPEX SPOT GB (formerly APX)", "N2EXMIDP": "Nord Pool N2EX"},
                  "system_price": "single imbalance price since BSC modification P305 (2015-11-05); latest settlement run",
                  "net_imbalance_volume": "positive = the system was short",
                  "history_from": {"market_index": _MID_FIRST.isoformat(), "system_price": _SYS_FIRST.isoformat()},
                  "license": "Elexon BMRS data licence: reuse allowed with attribution", "license_url": LICENCE_URL,
                  "attribution": "Contains BMRS data © Elexon Limited copyright and database right",
                  "tradable_note": "requires exchange membership / a BSC Party; research series only"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """All three series: `GB` (both prices), `GB-MID` (market index only) and `GB-SYS` (system price only)."""
        return [self.instrument(s) for s in _SERIES]

    # ---- data ---------------------------------------------------------------------------------------------
    def _market_index(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Volume-weighted market index per period starting in [start, end). One request per 366 days."""
        rows: list[dict[str, Any]] = []
        cursor = start
        while cursor < end:
            stop = min(cursor + pd.Timedelta(days=366), end)
            rows.extend(self.http.get_json(f"{BASE}/datasets/MID/stream", params={"from": cursor.strftime("%Y-%m-%dT%H:%MZ"), "to": stop.strftime("%Y-%m-%dT%H:%MZ")}))
            cursor = stop
        if not rows:
            return pd.DataFrame({"market_index": pd.Series(dtype=float), "market_index_volume": pd.Series(dtype=float),
                                 "settlement_period": pd.Series(dtype="int64")}, index=to_utc_index([]))
        raw = pd.DataFrame({"ts": to_utc_index([r["startTime"] for r in rows]), "provider": [r["dataProvider"] for r in rows],
                            "period": [int(r["settlementPeriod"]) for r in rows],
                            "price": pd.to_numeric([r["price"] for r in rows], errors="coerce"), "volume": pd.to_numeric([r["volume"] for r in rows], errors="coerce")})
        raw = raw.drop_duplicates(["ts", "provider"], keep="last")           # chunk boundaries are inclusive at the source
        raw = raw[(raw["ts"] >= start) & (raw["ts"] < end)]
        raw["volume"] = raw["volume"].fillna(0.0).clip(lower=0.0)
        raw["value"] = raw["price"].fillna(0.0) * raw["volume"]
        grouped = raw.groupby("ts").agg(value=("value", "sum"), volume=("volume", "sum"), period=("period", "first"))
        traded = grouped["volume"] > 0
        frame = pd.DataFrame({"market_index": (grouped["value"] / grouped["volume"]).where(traded), "market_index_volume": grouped["volume"],
                              "settlement_period": grouped["period"].astype("int64")})
        frame.index = to_utc_index(frame.index)
        return frame

    def _system_prices(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Single imbalance price per period starting in [start, end). One request per UK settlement day."""
        first_day = start.tz_convert(MARKET_TZ).normalize().tz_localize(None)
        last_day = (end - pd.Timedelta(seconds=1)).tz_convert(MARKET_TZ).normalize().tz_localize(None)
        days = pd.date_range(first_day, last_day, freq="D")
        rows: list[dict[str, Any]] = []
        for day in days:
            rows.extend(self.http.get_json(f"{BASE}/balancing/settlement/system-prices/{day:%Y-%m-%d}", params={"format": "json"}).get("data") or [])
        sell = pd.to_numeric(pd.Series([r["systemSellPrice"] for r in rows], dtype="object"), errors="coerce")
        buy = pd.to_numeric(pd.Series([r["systemBuyPrice"] for r in rows], dtype="object"), errors="coerce")
        if len(rows) and not ((sell - buy).abs().fillna(0.0) < 1e-6).all():
            raise ValueError("elexon: System Buy and Sell Prices differ in this window (dual cash-out, before 2015-11-05); only the single-price era is served")
        frame = pd.DataFrame({"system_price": sell.to_numpy(dtype=float),
                              "net_imbalance_volume": pd.to_numeric(pd.Series([r.get("netImbalanceVolume") for r in rows], dtype="object"), errors="coerce").to_numpy(dtype=float),
                              "settlement_period": [int(r["settlementPeriod"]) for r in rows]},
                             index=to_utc_index([r["startTime"] for r in rows]))
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame[(frame.index >= start) & (frame.index < end) & frame["system_price"].notna()]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Half-hour settlement periods starting in [start, end), completed periods only. `start=None` means the last 30 days
        for `GB`/`GB-SYS` (a request per day) and the whole history for `GB-MID`."""
        if symbol not in _SERIES:
            raise KeyError(f"elexon serves {list(_SERIES)}; got {symbol!r}")
        if interval != "30m":
            raise ValueError("interval must be '30m' (the settlement period)")
        completed = pd.Timestamp.now(tz="UTC").floor("30min")                            # start of the period still running
        end = completed if end is None else min(end, completed)
        wants_mid, wants_sys = symbol in ("GB", "GB-MID"), symbol in ("GB", "GB-SYS")
        if start is None:
            start = _MID_FIRST if not wants_sys else end - pd.Timedelta(days=30)
        start = max(start, _SYS_FIRST if wants_sys else _MID_FIRST)
        if wants_sys and start < end and (end - start) > pd.Timedelta(days=MAX_SYSTEM_PRICE_DAYS):
            raise ValueError(f"elexon: system prices cost one request per settlement day; {(end - start).days} days asked, at most "
                             f"{MAX_SYSTEM_PRICE_DAYS} per fetch. Use a shorter window, or GB-MID for the market index alone.")
        parts = []
        if wants_mid and max(start, _MID_FIRST) < end:
            parts.append(self._market_index(max(start, _MID_FIRST), end))
        if wants_sys and start < end:
            parts.append(self._system_prices(start, end))
        if not parts:
            frame = pd.DataFrame({c: pd.Series(dtype=float) for c in _SERIES[symbol][1]}, index=to_utc_index([]))
        elif len(parts) == 1:
            frame = parts[0]
        else:
            mid, sys_ = parts
            frame = mid.drop(columns="settlement_period").join(sys_.drop(columns="settlement_period"), how="outer")
            period = sys_["settlement_period"].reindex(frame.index)
            frame["settlement_period"] = period.where(period.notna(), mid["settlement_period"].reindex(frame.index)).astype("int64")
        frame = frame.sort_index()
        local = frame.index.tz_convert(MARKET_TZ)
        frame["settlement_date"] = local.strftime("%Y-%m-%d")
        frame.index = frame.index.rename("ts")
        frame.attrs.update(allow_nonpositive=True, unit="GBP/MWh", attribution=f"Contains BMRS data © Elexon Limited copyright and database right {pd.Timestamp.now().year}")
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable("elexon: the market index is a published average and the system price is set after the period; there is no two-sided quote")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_per_unit=0.05,          # GBP per MWh: ESTIMATE of exchange trading + clearing on the traded (market index) leg
            slippage_bps=100.0,         # ASSUMPTION: 1 % of the index price for not trading at the volume-weighted average
            max_participation=0.05,     # ASSUMPTION: at most 5 % of the reported market index volume
            settlement="imbalance cash-out by Elexon under the BSC (initial settlement about a month after the day)",
            notes="Estimates and assumptions, labelled. (1) fee_per_unit GBP 0.05/MWh is an ESTIMATE of exchange trading plus clearing fees for "
                  "GB half-hourly power; it was not read from a current price list (the exchange fee page did not open from this machine on "
                  "2026-11-20) and excludes membership and BSC Party fixed charges. (2) Slippage of 1 % of price is an ASSUMPTION and probably "
                  "optimistic: the market index is an average of trades, not a quote, and GB half-hourly books are thin. (3) BSUoS is a PUBLISHED "
                  "fixed tariff (NESO: GBP 15.69/MWh Oct 2025-Mar 2026, 13.74 Apr-Sep 2026, 12.49 Oct 2026-Mar 2027) but since 1 April 2023 it is "
                  "charged on final demand only, so it is NOT applied to a trading or imbalance position here; a participant with physical "
                  "demand pays it on metered offtake. (4) No fee is charged on the imbalance leg itself: the System Price is the cash-out. "
                  "Credit cover, the non-delivery charge on accepted bids/offers and any supplier or aggregator margin are not modelled.",
            sources=("https://www.neso.energy/industry-information/charging/balancing-services-use-system-bsuos-charges",
                     "https://www.elexon.co.uk/bsc/settlement/imbalance-pricing/", "https://www.epexspot.com/en/fees", LICENCE_URL))
