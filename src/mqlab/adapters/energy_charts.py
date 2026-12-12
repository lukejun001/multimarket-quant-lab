"""European day-ahead power auction prices by bidding zone — Energy-Charts API (Fraunhofer ISE), no key.

Source: GET https://api.energy-charts.info/price?bzn=<zone>&start=<ISO>&end=<ISO> (EUR/MWh, unix seconds marking the
START of each delivery period). Verified from this machine on 2026-11-20; one request returns a zone's whole history.

Licence (checked, and enforced here). The API documentation and the `license_info` field of every response state:
  * 16 zones are "CC BY 4.0 from Bundesnetzagentur | SMARD.de", published without changes: AT, BE, CH, CZ, DE-LU,
    DE-AT-LU, DK1, DK2, FR, HU, IT-North, NL, NO2, PL, SE4, SI. Only these are served.
  * every other zone (ES, SE3, the other Italian/Nordic zones, ...) is "for private and internal use only ... external
    or commercial purposes expressly prohibited" (EPEX SPOT and others own the data). They are refused by name, and
    `fetch` also refuses any response whose `license_info` does not say CC BY 4.0.
Attribution required by CC BY 4.0: Bundesnetzagentur | SMARD.de, via Energy-Charts.info.

Things the source does that the adapter handles:
  * Resolution changes. Prices are hourly until the zone's market moved to 15-minute periods (delivery day
    2025-10-01 for the coupled zones, first quarter-hour stamp 2025-09-30T22:15Z; CH stayed hourly until
    2026-11-03T23:15Z). The resolution of every row is read from the source's own time grid, never assumed:
      interval "native"  every period as published, with `resolution_minutes` (60 or 15);
      interval "1h"      one row per hour over the whole history: the hourly price as published, or the plain mean
                         of the hour's four quarter-hour prices (only when all four exist) after the change;
      interval "15m"     the quarter-hour periods only (empty before the change).
  * Missing values are explicit nulls on the grid (PL has thousands before March 2017); they are dropped, not filled.
  * `end` is inclusive at the source; it is made exclusive here.
  * Rate limit: 2 requests a minute for /price (documented), so the client waits 31 s between calls.

A day-ahead price is final when the auction publishes it (about 12:45 CET the day before), so with `end=None` the
series runs to the last published delivery period, which can be the end of tomorrow.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.energy-charts.info"
LICENCE = "CC BY 4.0 (creativecommons.org/licenses/by/4.0) from Bundesnetzagentur | SMARD.de"
ATTRIBUTION = "Bundesnetzagentur | SMARD.de, via Energy-Charts.info (Fraunhofer ISE)"
MARKET_TZ = "Europe/Berlin"        # every zone served here runs on CET/CEST; the delivery day is the local calendar day
_INTERVALS = ("1h", "15m", "native")

#: zone -> (name, first non-null delivery period seen on 2026-11-20, last period for a zone that no longer exists).
#: Exactly the zones the API documents as CC BY 4.0.
_ZONES: dict[str, tuple[str, str, str | None]] = {
    "DE-LU": ("Germany, Luxembourg", "2018-09-30T22:00Z", None),
    "FR": ("France", "2015-01-04T23:00Z", None),
    "NL": ("Netherlands", "2015-01-04T23:00Z", None),
    "BE": ("Belgium", "2015-01-04T23:00Z", None),
    "AT": ("Austria", "2018-09-30T22:00Z", None),
    "CH": ("Switzerland", "2015-01-01T00:00Z", None),
    "CZ": ("Czech Republic", "2015-01-01T00:00Z", None),
    "DK1": ("Denmark 1 (west)", "2015-01-01T00:00Z", None),
    "DK2": ("Denmark 2 (east)", "2015-01-01T00:00Z", None),
    "HU": ("Hungary", "2015-01-01T00:00Z", None),
    "IT-North": ("Italy North", "2015-01-04T23:00Z", None),
    "NO2": ("Norway 2", "2015-01-01T00:00Z", None),
    "PL": ("Poland", "2015-01-04T10:00Z", None),
    "SE4": ("Sweden 4", "2015-01-01T00:00Z", None),
    "SI": ("Slovenia", "2015-01-01T00:00Z", None),
    "DE-AT-LU": ("Germany, Austria, Luxembourg (zone split on 2018-10-01)", "2015-01-01T00:00Z", "2018-09-30T21:00Z"),
}
_CORE = ("DE-LU", "FR", "NL", "BE", "AT")
_LIMITATION = ("Published day-ahead auction prices only (research on public prices): trading them needs exchange membership "
               "(EPEX SPOT / Nord Pool via a clearing member) and a balance-responsible party or an aggregator contract, so an "
               "individual cannot trade these prices directly. No bid curves, block orders, intraday or imbalance prices. "
               "Only the 16 bidding zones the API licenses as CC BY 4.0 are served; all other zones are refused.")


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%MZ")


def hourly_from_native(native: pd.DataFrame) -> pd.DataFrame:
    """One row per UTC hour: hourly rows as they are; quarter-hour rows averaged, only where all four exist."""
    hourly = native[native["resolution_minutes"] == 60]
    quarters = native[native["resolution_minutes"] == 15]
    if len(quarters):
        grouped = quarters["day_ahead"].groupby(quarters.index.floor("h"))
        mean, count = grouped.mean(), grouped.count()
        averaged = pd.DataFrame({"day_ahead": mean[count == 4], "resolution_minutes": 15})
        hourly = pd.concat([hourly, averaged]).sort_index()
    hourly.index = hourly.index.rename("ts")
    return hourly.astype({"day_ahead": float, "resolution_minutes": "int64"})


@register
class EnergyCharts(MarketAdapter):
    id = "energy_charts"
    name = "European day-ahead power by bidding zone (Energy-Charts / SMARD)"
    market_types = (MarketType.POWER,)
    source_url = f"{BASE}/price"
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = _INTERVALS
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {MarketType.POWER: _LIMITATION}
    verify_spec = (
        {"symbol": "DE-LU", "kind": "curve", "interval": "1h", "start": "2022-08-01", "end": "2022-09-01", "min_rows": 744},
        {"symbol": "FR", "kind": "curve", "interval": "native", "start": "2025-09-29", "end": "2025-10-03", "min_rows": 246},
    )
    research_universes = {
        "core": {"symbols": list(_CORE), "interval": "1h", "start": "2019-01-01", "end": "2026-11-01"},
        "de_fr": {"symbols": ["DE-LU", "FR"], "interval": "1h", "start": "2019-01-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=31.0, timeout_s=90.0)     # /price allows 2 requests a minute

    # ---- instruments --------------------------------------------------------------------------------------
    def _zone(self, symbol: str) -> tuple[str, str, str | None]:
        if symbol not in _ZONES:
            raise KeyError(f"energy_charts serves only the bidding zones licensed CC BY 4.0 ({', '.join(_ZONES)}); {symbol!r} is not one of "
                           "them. The API marks every other zone 'for private and internal use only'.")
        return _ZONES[symbol]

    def instrument(self, symbol: str) -> Instrument:
        """Static metadata (no request: the endpoint allows two calls a minute). Not tradable by an individual."""
        name, first, last = self._zone(symbol)
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.POWER, name=f"Day-ahead auction price, {name}", base="MWh", quote="EUR",
            multiplier=1.0, tick_size=0.01, settlement="physical", tradable=False,
            meta={"license": LICENCE, "license_scope": "this zone is listed as CC BY 4.0 in the API documentation; other zones are restricted and not served",
                  "attribution": ATTRIBUTION, "unit": "EUR/MWh", "market_timezone": MARKET_TZ, "history_from": first, "history_to": last,
                  "resolution": "hourly, then 15-minute from the zone's market change (2025-10-01 delivery day for coupled zones); see interval '1h'",
                  "tick_size_note": "0.01 EUR/MWh is the precision of the published price",
                  "tradable_note": "requires exchange membership and balance responsibility; research series only"})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """Five liquid core zones (DE-LU, FR, NL, BE, AT) by default; `all=True` lists all 16 CC BY 4.0 zones.
        Zones with restricted licence terms are never listed."""
        return [self.instrument(z) for z in (_ZONES if all else _CORE)]

    # ---- data ---------------------------------------------------------------------------------------------
    def _native(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
        try:
            payload = self.http.get_json(f"{BASE}/price", params={"bzn": symbol, "start": _iso(start), "end": _iso(end)})
        except HttpError as exc:
            if exc.status == 404:           # documented: "No price data available for that bidding zone/time range"
                payload = {"license_info": LICENCE, "unit": "EUR / MWh", "unix_seconds": [], "price": []}
            else:
                raise
        licence = str(payload.get("license_info", ""))
        if "CC BY 4.0" not in licence:
            raise AdapterUnavailable(f"energy_charts: the source does not license {symbol} for this use: {licence[:200]!r}")
        if payload.get("unit", "").replace(" ", "") != "EUR/MWh":
            raise ValueError(f"energy_charts: unexpected unit {payload.get('unit')!r}")
        index = to_utc_index(payload.get("unix_seconds") or [], unit="s")
        price = pd.to_numeric(pd.Series(payload.get("price") or [], index=index, dtype="object"), errors="coerce").astype(float)
        # The source grid is complete (missing prices are nulls), so each period's length is the gap to the next stamp.
        stamps = index.to_series()
        ahead = (stamps.shift(-1) - stamps).dt.total_seconds() / 60.0
        behind = (stamps - stamps.shift(1)).dt.total_seconds() / 60.0
        minutes = ahead.where(ahead.isin([15.0, 60.0]), behind)
        frame = pd.DataFrame({"day_ahead": price, "resolution_minutes": minutes})
        frame = frame[frame["resolution_minutes"].isin([15.0, 60.0]) & frame["day_ahead"].notna()]
        frame = frame[(frame.index >= start) & (frame.index < end)]
        return frame.astype({"resolution_minutes": "int64"}), licence

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Day-ahead prices for delivery periods starting in [start, end); column `day_ahead` in EUR/MWh."""
        _, first, last = self._zone(symbol)
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {list(_INTERVALS)}")
        first_ts = pd.Timestamp(first)
        start = first_ts if start is None else max(start, first_ts)
        horizon = pd.Timestamp(last) + pd.Timedelta(hours=1) if last else (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)).floor("h")
        end = horizon if end is None else min(end, horizon)
        if start >= end:
            native, licence = pd.DataFrame({"day_ahead": pd.Series(dtype=float), "resolution_minutes": pd.Series(dtype="int64")},
                                           index=to_utc_index([])), LICENCE
        else:
            native, licence = self._native(symbol, start.floor("h"), end)
            native = native[native.index >= start]
        if interval == "1h":
            frame = hourly_from_native(native)
        elif interval == "15m":
            frame = native[native["resolution_minutes"] == 15]
        else:
            frame = native
        frame = frame.copy()
        frame.attrs.update(allow_nonpositive=True, license=licence, attribution=ATTRIBUTION, unit="EUR/MWh")
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable("energy_charts: a day-ahead auction clears once a day at one price; there is no two-sided quote to paper trade against")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_per_unit=0.05,          # EUR per MWh traded, per leg: ESTIMATE of exchange trading fee (~0.04) + clearing fee (~0.01)
            half_spread_bps=0.0,        # uniform-price auction: every accepted order gets the clearing price
            slippage_bps=0.0,
            max_participation=1.0,
            settlement="physical delivery next day; cleared by ECC",
            notes="ESTIMATE, not read from a current price list: about EUR 0.04/MWh EPEX SPOT day-ahead auction trading fee plus about EUR 0.01/MWh "
                  "ECC spot clearing fee, per MWh bought or sold. The operator's fee page answered HTTP 403 to this machine on 2026-11-20, so the "
                  "figure is from memory of the published schedule and must be re-checked; annual membership, entrance and technical fees (tens of "
                  "thousands of EUR a year) are NOT included. Assumptions: the order is a price-taker and does not move the clearing price "
                  "(no bid-curve data here), and no grid fees, levies, taxes or balancing costs are charged. Storage efficiency and degradation "
                  "are assumptions made in the example, not in this model.",
            sources=("https://www.epexspot.com/en/fees", "https://www.ecc.de (ECC price list: spot clearing fee)",
                     "https://api.energy-charts.info/ (licence terms per bidding zone)"))
