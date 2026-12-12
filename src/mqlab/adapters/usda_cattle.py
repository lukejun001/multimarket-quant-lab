"""US cash (physical) fed cattle — USDA AMS Livestock Mandatory Reporting, 5-Area negotiated purchases. No key.

Source: the LMR Datamart API, report 2466 = LM_CT100 "5 Area Daily Weighted Average Direct Slaughter Cattle -
Negotiated", section `Detail`:

    GET https://mpr.datamart.ams.usda.gov/services/v1.1/reports/2466/Detail
        ?q=report_date=MM/DD/YYYY:MM/DD/YYYY;class_description=STEER;selling_basis_description=LIVE FOB;grade_description=Total all grades

Packers must report every negotiated purchase to USDA; the report gives, for the five major feeding areas
(TX-OK-NM, KS, NE, CO, IA-MN) combined, the head count, average weight, price range and head-weighted average
price per class and selling basis. The report starts 2001-04-02; priced rows for the steer series start 2002-11-18. Prices are USD per hundredweight (cwt = 100 lb):
live weight for LIVE bases, carcass weight for DRESSED bases.

These are REAL TRANSACTIONS WITH VOLUME, but in a physical market: only cattle feeders and packers can trade it.
The lab treats each series as a research index (`tradable=False`); individuals trade CME Live Cattle futures.

How a bar is built (documented because the source is a daily summary, not a tape):
  * stamped at the REPORT date. USDA publishes the report about 11:00 Central on that date and it summarises the
    purchases reported for the previous reporting day (Monday's report includes Friday afternoon and the weekend;
    the Summary section's field is literally `previous_day_head_count`). Stamping at publication keeps strategies
    free of look-ahead; when comparing with futures, the trades belong to the previous session.
  * open = close = the weighted average price; low / high = the reported price range (they always bound the
    average); there is no opening or closing trade.
  * `volume` is in the instrument's unit, hundredweight: head count x average weight / 100. The head count itself
    is kept in `head_count`, the average weight (lb) in `avg_weight_lb`.
  * a report day with no publishable trades for the series (thin trade, or USDA's confidentiality rule) has NO
    row: for live FOB steers that is about one report day in five. Nothing is filled in. (USDA published nothing
    at all during the federal shutdown of 1-16 October 2013: the longest hole in the series.)
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://mpr.datamart.ams.usda.gov/services/v1.1/reports"
REPORT = "2466"
FIRST_REPORT = pd.Timestamp("2001-04-02", tz="UTC")
_CLASS = {"STEER": "STEER", "HEIFER": "HEIFER", "MIXED": "MIXED STEER/HEIFER", "ALL": "ALL BEEF TYPE"}
_BASIS = {"LIVE_FOB": "LIVE FOB", "LIVE_DEL": "LIVE DELIVERED", "DRESSED_FOB": "DRESSED FOB", "DRESSED_DEL": "DRESSED DELIVERED"}
_CURATED = ("STEER_LIVE_FOB", "STEER_DRESSED_DEL", "HEIFER_LIVE_FOB", "HEIFER_DRESSED_DEL")
_COLUMNS = ["open", "high", "low", "close", "volume", "head_count", "avg_weight_lb"]
#: Typical animal weight used only to express the per-head checkoff per cwt (2012-2026 medians of this report: 1,450 lb live, 930 lb carcass).
_CWT_PER_HEAD = {"LIVE": 14.5, "DRESSED": 9.3}


def _split(symbol: str) -> tuple[str, str]:
    cls, _, basis = symbol.partition("_")
    if cls not in _CLASS or basis not in _BASIS:
        raise KeyError(f"unknown cattle symbol {symbol!r}; use <CLASS>_<BASIS> with CLASS in {list(_CLASS)} and BASIS in {list(_BASIS)}")
    return cls, basis


def _number(value: Any) -> float:
    return float(str(value).replace(",", "")) if value not in (None, "") else float("nan")


@register
class UsdaCattle(MarketAdapter):
    id = "usda_cattle"
    name = "USDA 5-Area negotiated cash cattle (LMR report LM_CT100)"
    market_types = (MarketType.COMMODITY,)
    source_url = f"{BASE}/{REPORT}/Detail"
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    trading_days = 200.0        # priced reports per year for live FOB steers, 2012-2026 (about 258 report days, 22 % of them empty)
    session_hours = 8.0
    fidelity = "bars"
    limitations = {MarketType.COMMODITY: (
        "physical cash market open only to cattle feeders and packers: a research index, not something the lab can trade; "
        "one summary row per report day (weighted average, range, head count), no individual transactions; each report covers the "
        "previous reporting day's purchases; about one report day in five has no publishable trades and is absent; a 5-area "
        "aggregate whose grade, weight and regional mix changes from day to day; negotiated trade only (formula, forward-contract "
        "and grid cattle, most of the volume, are in other reports)")}
    verify_spec = (
        {"symbol": "STEER_LIVE_FOB", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 190},
        {"symbol": "STEER_DRESSED_DEL", "kind": "bars", "interval": "1d", "start": "2014-01-01", "end": "2015-01-01", "min_rows": 150},
    )
    research_universes = {
        "fed_cattle_cash": {"symbols": ["STEER_LIVE_FOB", "STEER_DRESSED_DEL"], "interval": "1d", "start": "2005-01-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0, timeout_s=180.0)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        cls, basis = _split(symbol)
        live = basis.startswith("LIVE")
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.COMMODITY,
            name=f"5-Area negotiated cash cattle, {_CLASS[cls].lower()}, {_BASIS[basis].lower()}, all grades",
            base="cwt", quote="USD", multiplier=1.0, tick_size=0.01, settlement="physical", tradable=False,
            meta={"unit": "USD per cwt (100 lb), " + ("live weight" if live else "carcass (dressed) weight"),
                  "report": "LM_CT100 / AMS_2466", "class_description": _CLASS[cls], "selling_basis_description": _BASIS[basis],
                  "grade_description": "Total all grades", "region": "TX-OK-NM, KS, NE, CO, IA-MN combined",
                  "volume_unit": "cwt (head count x average weight / 100); head count in column head_count",
                  "delivery_terms": "FOB the feedyard (buyer pays freight)" if basis.endswith("FOB") else "delivered to the plant (seller pays freight)",
                  "bar_timing": "stamped at the report (publication) date; trades are from the previous reporting day",
                  "participants": "packers buying from feedlots; reported under the Livestock Mandatory Reporting Act",
                  "futures_proxy": "CME Live Cattle (yahoo:LE=F), physically delivered, 40,000 lb"})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """Steers and heifers, live FOB and dressed delivered (the bases the trade quotes) by default; `all=True`
        lists every class x selling-basis combination in the report (16 series, several of them very thin)."""
        symbols = [f"{c}_{b}" for c in _CLASS for b in _BASIS] if all else list(_CURATED)
        return [self.instrument(s) for s in symbols]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Report dates in [start, end). One request: the Datamart filters by class, selling basis and grade."""
        if interval != "1d":
            raise ValueError("usda_cattle serves daily report bars only")
        cls, basis = _split(symbol)
        today = pd.Timestamp.now(tz="UTC").normalize()
        first = max(start.normalize(), FIRST_REPORT) if start is not None else FIRST_REPORT
        last = (min(end, today + pd.Timedelta(days=1)) if end is not None else today + pd.Timedelta(days=1)) - pd.Timedelta(nanoseconds=1)
        if last < first:
            return pd.DataFrame(columns=_COLUMNS, index=to_utc_index([]))
        query = (f"report_date={first:%m/%d/%Y}:{last:%m/%d/%Y};class_description={_CLASS[cls]};"
                 f"selling_basis_description={_BASIS[basis]};grade_description=Total all grades")
        data = self.http.get_json(f"{BASE}/{REPORT}/Detail", params={"q": query})
        rows = data.get("results") or []
        stats = data.get("stats") or {}
        if stats and stats.get("returnedRows:") != stats.get("totalRows:"):
            raise RuntimeError(f"USDA Datamart truncated the reply: {stats}")
        wanted = (_CLASS[cls], _BASIS[basis], "Total all grades")
        records = []
        for r in rows:
            if (r.get("class_description"), r.get("selling_basis_description"), r.get("grade_description")) != wanted:
                continue
            price, head = _number(r.get("weighted_avg_price")), _number(r.get("head_count"))
            if not (price > 0 and head > 0):
                continue                                    # no publishable trades that day: the gap stays a gap
            low, high, weight = _number(r.get("price_range_low")), _number(r.get("price_range_high")), _number(r.get("weight_range_avg"))
            records.append({"ts": r["report_date"], "open": price, "high": max(high, price) if high == high else price,
                            "low": min(low, price) if low == low else price, "close": price,
                            "volume": head * weight / 100.0 if weight == weight else 0.0, "head_count": head, "avg_weight_lb": weight})
        if not records:
            return pd.DataFrame(columns=_COLUMNS, index=to_utc_index([]))
        frame = pd.DataFrame.from_records(records)
        frame.index = to_utc_index(pd.to_datetime(frame.pop("ts"), format="%m/%d/%Y"))
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame[(frame.index >= first) & (frame.index <= last)]
        return frame[_COLUMNS]

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        live = "LIVE" in instrument.symbol
        return CostModel(
            fee_per_unit=round(1.0 / _CWT_PER_HEAD["LIVE" if live else "DRESSED"], 4),    # the $1-per-head beef checkoff, per cwt
            half_spread_bps=50.0,            # a quarter of the typical same-day range of reported prices (see notes)
            slippage_bps=10.0,
            impact_coeff=0.02,
            max_participation=0.05,
            settlement="physical: cattle picked up or delivered within 7-30 days, paid on live or carcass weight",
            notes=("RESEARCH INDEX: nobody but a feeder or packer can deal at these prices. PUBLISHED FACT: the federal Beef Promotion "
                   "and Research Order assesses $1 per head on every sale of cattle (stated from general knowledge of the programme; "
                   "the AMS page was not re-read in this session); it is expressed per cwt with a typical "
                   f"{_CWT_PER_HEAD['LIVE' if live else 'DRESSED']:g} cwt animal. MEASURED: over 2012-2026 the report's own daily "
                   "(high - low) / average price has a median of 2.3 % for live FOB steers and 1.3 % for dressed delivered steers. ASSUMPTIONS: "
                   "a deal on a given day lands a quarter of that range (0.5 %) away from the average, charged as the half-spread; 0.1 % "
                   "slippage, square-root impact, at most 5 % of a report day's volume. NOT MODELLED: freight, shrink, yardage, feed and "
                   "interest, death loss, grade and weight premiums and discounts — the real economics of owning cattle."),
            sources=("https://mpr.datamart.ams.usda.gov/", "https://www.ams.usda.gov/rules-regulations/research-promotion/beef"))
