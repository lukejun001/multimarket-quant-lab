"""NYISO (New York) wholesale electricity — zonal LBMPs, day-ahead and real-time. No key.

Source: NYISO's public Market Information System, monthly zip archives of daily CSV files (verified from this
machine on 2026-11-20; a missing month answers 404):
  * `damlbmp/<YYYYMM01>damlbmp_zone_csv.zip`    Day-Ahead Market zonal LBMP, hourly;
  * `rtlbmp/<YYYYMM01>rtlbmp_zone_csv.zip`      "Time-Weighted/Integrated Real-Time LBMP", hourly, published by NYISO;
  * `realtime/<YYYYMM01>realtime_zone_csv.zip`  Real-Time Dispatch (RTD) zonal LBMP, nominally every 5 minutes.
The current month's archive exists and grows daily. An earlier research pass fetched the day-ahead archive for
2010-01; this adapter's own tests cover 2021-2023.

WHAT IS SERVED (`DataKind.CURVE`, total LBMP in USD/MWh, `allow_nonpositive` because prices do go negative):
  * interval "1h": columns `day_ahead` and `real_time`, one row per delivery hour, indexed by the UTC START of the
    hour. `real_time` IS NYISO'S OWN TIME-WEIGHTED / INTEGRATED HOURLY REAL-TIME LBMP (the `rtlbmp` file), not a
    simple mean of the 5-minute prints. The two differ whenever RTD runs off the 5-minute grid; the tests rebuild
    the hourly figure from the 5-minute file by time-weighting and match NYISO's number to the cent.
  * interval "5m": columns `real_time` and `minutes`, one row per RTD interval, indexed by the UTC START of the
    interval. Most intervals are 5 minutes, but RTD corrective runs add stamps such as 01:57:48 and the source now
    and then skips a stamp (leaving a 10-minute interval), so `minutes` is the real length of each interval: it
    runs from the previous stamp to its own. Never resampled or filled.

TIME. Files are in Eastern Prevailing Time. The hourly files stamp the BEGINNING of the hour ("01:00" is
01:00-02:00); the 5-minute file stamps the END of each interval ("00:05:00" is 00:00-00:05, and each day's file
ends with next-day "00:00:00"). Daylight saving, as the files really encode it:
  * spring-forward day (23 hours): the 02:00 hour is absent; the 5-minute stamps jump from 01:55:00 to 03:00:00;
  * fall-back day (25 hours): the files carry NO repeated-hour flag. Hour "01:00" is simply listed twice, and the
    5-minute stamps run ...01:55:00, then 01:00:00 again. The only thing that tells the first pass (daylight time)
    from the second (standard time) is row order, so that is what is used: within one day's file for one zone,
    rows before the clock steps back are EDT and rows after are EST. More than one backward step in a day, a stamp
    that does not exist on the local clock, or two hourly rows on the same UTC instant, raises. Nothing is dropped
    or de-duplicated silently (duplicate 5-minute stamps, never yet seen, would be counted in `df.attrs`).

LIMITATION, PLAINLY: nobody can "buy and hold" a zone, and an individual cannot trade these prices. Virtual
bidding at NYISO (virtual load / virtual supply at the 11 load zones) requires registration as a NYISO customer
and posted credit support. This adapter is research on published settlement prices: no bid curves, no clearing
uncertainty, no credit rules.
"""
from __future__ import annotations

import io
import zipfile
from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, Verification, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType

BASE = "http://mis.nyiso.com/public/csv"
TZ = "America/New_York"
_PRODUCTS = {"dam": "damlbmp/{month}damlbmp_zone_csv.zip", "rt_hourly": "rtlbmp/{month}rtlbmp_zone_csv.zip", "rt_5m": "realtime/{month}realtime_zone_csv.zip"}
_MAX_UNZIPPED = 300_000_000            # refuse absurd archives (a real 5-minute month is ~12 MB of CSV)

#: symbol (NYISO's own zone name) -> (node type, zone letter, PTID, description). PTIDs as printed in the files.
_ZONES: dict[str, tuple[str, str, int, str]] = {
    "WEST": ("load_zone", "A", 61752, "West"),
    "GENESE": ("load_zone", "B", 61753, "Genesee"),
    "CENTRL": ("load_zone", "C", 61754, "Central"),
    "NORTH": ("load_zone", "D", 61755, "North"),
    "MHK VL": ("load_zone", "E", 61756, "Mohawk Valley"),
    "CAPITL": ("load_zone", "F", 61757, "Capital"),
    "HUD VL": ("load_zone", "G", 61758, "Hudson Valley"),
    "MILLWD": ("load_zone", "H", 61759, "Millwood"),
    "DUNWOD": ("load_zone", "I", 61760, "Dunwoodie"),
    "N.Y.C.": ("load_zone", "J", 61761, "New York City"),
    "LONGIL": ("load_zone", "K", 61762, "Long Island"),
    "H Q": ("external_proxy", "", 61844, "Hydro-Quebec proxy bus"),
    "NPX": ("external_proxy", "", 61845, "ISO New England proxy bus"),
    "O H": ("external_proxy", "", 61846, "Ontario (IESO) proxy bus"),
    "PJM": ("external_proxy", "", 61847, "PJM proxy bus"),
}
_NOT_HOLDABLE = ("Electricity cannot be stored, so a zone cannot be bought and held: each delivery hour is a separate product that "
                 "settles once. The tradable object is the day-ahead vs real-time spread for an hour (a virtual bid), and only for "
                 "registered NYISO customers with credit support — not for an individual.")


def _parse_month(blob: bytes, hourly: bool) -> pd.DataFrame:
    """One monthly archive -> columns `ts` (UTC; hour START for hourly files, interval END for the 5-minute file),
    `zone`, `price`. The archive is untrusted: members are read in memory and only parsed as CSV."""
    archive = zipfile.ZipFile(io.BytesIO(blob))
    members = sorted((i for i in archive.infolist() if i.filename.lower().endswith(".csv")), key=lambda i: i.filename)
    if not members or sum(i.file_size for i in members) > _MAX_UNZIPPED:
        raise ValueError("nyiso: monthly archive is empty or implausibly large")
    parts = []
    for member in members:
        day = pd.read_csv(io.BytesIO(archive.read(member)), dtype=str)
        if list(day.columns[:2]) != ["Time Stamp", "Name"] or not str(day.columns[3]).startswith("LBMP"):
            raise ValueError(f"nyiso: {member.filename}: unexpected columns {list(day.columns)}")
        parts.append(pd.DataFrame({"stamp": day.iloc[:, 0], "zone": day.iloc[:, 1], "price": pd.to_numeric(day.iloc[:, 3]), "file": member.filename}))
    rows = pd.concat(parts, ignore_index=True)
    if rows[["stamp", "zone", "price"]].isna().any().any():
        raise ValueError("nyiso: archive has rows without a time stamp, zone or price")
    layout = "%m/%d/%Y %H:%M" if hourly else "%m/%d/%Y %H:%M:%S"
    naive = rows["stamp"].map({s: pd.to_datetime(s, format=layout) for s in rows["stamp"].unique()})
    # Fall-back day: no flag in the file, so row order decides. Within one day's file for one zone the local clock
    # only ever steps back once (at 02:00 EDT -> 01:00 EST); rows before that step are daylight time, rows after
    # it standard time. On every other day `ambiguous` is ignored because no stamp is ambiguous.
    keys = [rows["file"], rows["zone"]]
    stepped_back = naive.groupby(keys).diff() <= pd.Timedelta(0)
    if (stepped_back.groupby(keys).sum() > 1).any():
        raise ValueError("nyiso: a day's rows step back in time more than once; cannot resolve the repeated hour")
    second_pass = stepped_back.groupby(keys).cumsum() > 0
    local = pd.DatetimeIndex(naive).tz_localize(TZ, ambiguous=(~second_pass).to_numpy(), nonexistent="raise")
    return pd.DataFrame({"ts": local.tz_convert("UTC"), "zone": rows["zone"].astype("category"), "price": rows["price"].to_numpy(dtype=float)})


def _empty() -> pd.Series:
    return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))


@register
class Nyiso(MarketAdapter):
    id = "nyiso"
    name = "NYISO day-ahead and real-time zonal LBMP"
    market_types = (MarketType.POWER,)
    source_url = "http://mis.nyiso.com/public/"
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("1h", "5m")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {MarketType.POWER: (
        "Research on public settlement prices only. Virtual bidding and wholesale settlement at NYISO require registered "
        "market-participant status and posted collateral, which an individual does not have. Zonal prices only (11 load zones and 4 "
        "external proxy buses; no generator nodes); cleared prices only (no bid curves, no clearing risk, no credit rules); the "
        "per-MWh charge is the 2024 Rate Schedule 1 rate applied to every year.")}
    verify_spec = (
        {"symbol": "N.Y.C.", "kind": "curve", "interval": "1h", "start": "2022-11-01", "end": "2022-12-01", "min_rows": 720},
        {"symbol": "WEST", "kind": "curve", "interval": "5m", "start": "2022-03-12", "end": "2022-03-15", "min_rows": 860},
    )
    research_universes = {
        "downstate": {"symbols": ["N.Y.C.", "LONGIL", "HUD VL"], "interval": "1h", "start": "2019-01-01", "end": "2026-11-01"},
        "upstate": {"symbols": ["WEST", "CENTRL", "NORTH", "CAPITL"], "interval": "1h", "start": "2019-01-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.5, timeout_s=120.0)
        self._months: dict[tuple[str, str], pd.DataFrame | None] = {}      # parsed monthly archives, kept for this process only

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in _ZONES:
            raise KeyError(f"nyiso has no zone named {symbol!r}; known: {list(_ZONES)}")
        node_type, letter, ptid, text = _ZONES[symbol]
        zone = node_type == "load_zone"
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.POWER, name=f"NYISO Zone {letter} ({text})" if zone else f"NYISO {text}",
            base="MWh", quote="USD", multiplier=1.0, tick_size=0.01, settlement="cash" if zone else "none", tradable=zone,
            meta={"price_unit": "USD/MWh", "node_type": node_type, "zone_letter": letter or None, "ptid": ptid, "timezone": TZ,
                  "day_ahead_resolution": "1h", "real_time_resolution": "5m (RTD), settled hourly at the time-weighted price",
                  "virtual_trading": zone, "storable": False, "buy_and_hold": False, "tradable_by_individual": False, "note": _NOT_HOLDABLE})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """The 11 internal load zones (A-K), where virtual bids are allowed, by default; `all=True` adds the four
        external proxy buses (reference prices only) — 15 names, everything in the zonal files."""
        return [self.instrument(s) for s, spec in _ZONES.items() if all or spec[0] == "load_zone"]

    # ---- data ---------------------------------------------------------------------------------------------
    def _month(self, product: str, month: pd.Timestamp) -> pd.DataFrame | None:
        """One monthly archive, parsed; None when NYISO has no archive for that month (404). Downloaded once per process."""
        key = (product, month.strftime("%Y%m01"))
        if key not in self._months:
            try:
                blob = self.http.get_bytes(f"{BASE}/{_PRODUCTS[product].format(month=key[1])}")
            except HttpError as exc:
                if exc.status != 404:
                    raise
                frame = None
            else:
                frame = _parse_month(blob, hourly=product != "rt_5m")
            native = [k for k in self._months if k[0] == "rt_5m"]
            if product == "rt_5m" and len(native) >= 14:                   # bound memory: a 5-minute month is ~130k rows
                self._months.pop(native[0])
            self._months[key] = frame
        return self._months[key]

    def _series(self, product: str, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        """Prices for one zone from every monthly archive (months are local) that can hold a stamp in [start, end)."""
        first = start.tz_convert(TZ).tz_localize(None).to_period("M")
        last = (end - pd.Timedelta(seconds=1)).tz_convert(TZ).tz_localize(None).to_period("M")
        parts = []
        for period in pd.period_range(first, last, freq="M"):
            frame = self._month(product, period.to_timestamp())
            if frame is not None:
                rows = frame[frame["zone"] == symbol]
                parts.append(pd.Series(rows["price"].to_numpy(), index=pd.DatetimeIndex(rows["ts"])))
        return pd.concat(parts) if parts else _empty()

    def _hourly(self, product: str, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        series = self._series(product, symbol, start, end)
        if series.index.has_duplicates:
            raise ValueError(f"nyiso: {symbol}: two {product} prices for the same UTC hour")
        series = series.sort_index()
        return series[(series.index >= start) & (series.index < end)]

    def _native(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """RTD intervals whose START is in [start, end). The file stamps interval ENDS; an interval starts where the previous one ended."""
        ends = self._series("rt_5m", symbol, start - pd.Timedelta(hours=1), end + pd.Timedelta(hours=1))
        duplicates = int(ends.index.duplicated(keep="last").sum())
        ends = ends[~ends.index.duplicated(keep="last")].sort_index()
        begins = ends.index.to_series().shift(1)
        if len(ends):
            month_start = ends.index[0].tz_convert(TZ).normalize().replace(day=1).tz_convert("UTC")
            first_gap = ends.index[0] - month_start                          # an archive's first stamp is 00:05:00 on the 1st
            begins.iloc[0] = month_start if first_gap <= pd.Timedelta(minutes=10) else ends.index[0] - pd.Timedelta(minutes=5)
        frame = pd.DataFrame({"real_time": ends.to_numpy(), "minutes": ((ends.index - pd.DatetimeIndex(begins)).total_seconds() / 60.0)},
                             index=pd.DatetimeIndex(begins))
        frame = frame[(frame.index >= start) & (frame.index < end)]
        frame.attrs["duplicate_stamps_resolved_keep_last"] = duplicates
        return frame

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Zonal LBMP with delivery-period start in [start, end) (UTC). `start=None` means one year before `end` for the
        hourly curve and 31 days for the 5-minute series (one archive per product per month)."""
        if kind is not DataKind.CURVE:
            raise ValueError("nyiso serves DataKind.CURVE only")
        if interval not in self.intervals:
            raise ValueError(f"interval must be one of {list(self.intervals)}")
        self.instrument(symbol)                                            # unknown symbols fail here, before any download
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        start = start if start is not None else end - pd.Timedelta(days=365 if interval == "1h" else 31)
        if start >= end:
            frame = pd.DataFrame({"real_time": _empty()} if interval == "5m" else {"day_ahead": _empty(), "real_time": _empty()})
        elif interval == "5m":
            frame = self._native(symbol, start, end)
        else:
            frame = pd.concat([self._hourly("dam", symbol, start, end).rename("day_ahead"),
                               self._hourly("rt_hourly", symbol, start, end).rename("real_time")], axis=1).sort_index().dropna(how="all")
        frame.index = pd.DatetimeIndex(frame.index, name="ts").tz_convert("UTC")
        frame.attrs.update({"allow_nonpositive": True, "price_unit": "USD/MWh", "source_timezone": TZ, "stamp": "UTC start of the delivery period",
                            "real_time_definition": "NYISO time-weighted/integrated hourly LBMP" if interval == "1h" else "RTD interval LBMP"})
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable("nyiso: there is no quote to paper-trade against — only settlement prices published after the fact")

    def verify(self) -> Verification:
        self._months.clear()                                               # verification must hit the network, not this process's memory
        return super().verify()

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_per_unit=0.1333,   # USD per cleared MWh: NYISO Rate Schedule 1, virtual resources, 2024 posting
            settlement="cash, per delivery hour, on NYISO's weekly invoices (credit support posted in advance)",
            notes=(
                "PUBLISHED FACT: NYISO's 'Non-Physical Schedule 1 Rates for 2024' posting charges virtual resources $0.1333 per cleared "
                "MWh (read directly from the posting). ESTIMATE: that 2024 rate is applied to every year; NYISO's earlier postings show "
                "lower rates (about $0.085 per cleared MWh in the 2016-2022 postings, as reported by a web search and not re-read), so "
                "older years are slightly over-charged. ASSUMPTION: no other per-MWh charge is modelled — any uplift or residual "
                "allocation to virtual transactions is not included and was not verified. No spread or slippage is modelled because a "
                "cleared virtual bid settles at the published day-ahead price against the published time-weighted real-time price; the "
                "unmodelled risk is the bid not clearing. COLLATERAL (from NYISO stakeholder and FERC documents of 2005-2007 found by "
                "search; the current Services Tariff section 26.4 was not re-read): a customer must pass NYISO's credit qualification "
                "and post credit support before bidding; the virtual-transaction requirement is a dollar amount per MWh of bids, set "
                "per zone from the 97th percentile of the day-ahead vs real-time price difference and reviewed periodically, multiplied "
                "by the MWh the customer wants to be able to bid. The spread engine does not simulate collateral."),
            sources=("https://www.nyiso.com/documents/20142/39240890/2024-Sched-One-Posting-non-Physical-for-posting.pdf/e0e5b9a6-04b4-e0c3-bb08-ebf489192f83",
                     "https://www.nyiso.com/documents/20142/3035389/Virtual-Trading-Settlements.pdf/2e4e8a27-b4b1-a0e1-b376-0cab32b93180",
                     "https://www.nyiso.com/documents/20142/1394376/LECG_VT_Collateral_Policy_Report_1-31-06.pdf/600cb5c7-de6f-1684-20d7-c2ee34b695a0"))
