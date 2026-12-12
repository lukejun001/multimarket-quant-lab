"""ERCOT (Texas) wholesale electricity — hub and load-zone settlement point prices, day-ahead and real-time. No key.

Source: ERCOT's public Market Information System. Two yearly "historical" reports, each a zip holding one xlsx
with a sheet per month (read from this machine on 2026-11-20: DAM 2010/2021/2022/2026, RTM 2011/2021/2022):
  * report 13060  DAMLZHBSPP_<year>  Day-Ahead Market settlement point prices, hourly;
  * report 13061  RTMLZHBSPP_<year>  Real-Time Market settlement point prices, 15-minute settlement intervals.
`IceDocListJsonWS?reportTypeId=<n>` lists the documents; `mirDownload?doclookupId=<id>` returns one.
History starts 2010-12-01 (nodal go-live). The current year's file is republished about monthly, so the last
few weeks are missing; the adapter does not read ERCOT's short rolling reports.

WHAT IS SERVED (`DataKind.CURVE`, prices in USD/MWh, `allow_nonpositive` because prices do go negative):
  * interval "1h":  columns `day_ahead` and `real_time`, one row per delivery hour, indexed by the UTC START of
    the hour. `real_time` is the simple mean of the hour's four 15-minute Real-Time Settlement Point Prices —
    exactly what a flat 1 MW hourly position settles at, since ERCOT settles each interval at MW x 1/4 h x price.
    An hour without all four intervals has `real_time` = NaN (never a partial mean).
  * interval "15m": column `real_time` at native resolution, indexed by the UTC START of each interval.

TIME. The files are in Central Prevailing Time with period-ENDING labels: "Hour Ending 01:00" is 00:00-01:00
local, "Delivery Hour 1, Interval 2" is 00:15-00:30. Daylight saving, as the files really encode it:
  * spring-forward day (23 hours): Hour Ending 03:00 is simply absent (02:00-03:00 local does not exist);
  * fall-back day (25 hours): Hour Ending 02:00 appears twice; the second (01:00-02:00 CST) has "Repeated Hour
    Flag" = Y, the first (01:00-02:00 CDT) has N.
Each row is converted from (date, period, flag) to UTC explicitly. A label that does not exist on the local
clock, or two rows landing on the same UTC instant, raises: nothing is dropped or de-duplicated silently.

LOAD ZONES. From 2012 the real-time file carries two rows per load zone: type `LZ` and type `LZEW`
(energy-weighted, the price ERCOT applies to metered load). The plain `LZ` price is served — the one a purely
financial day-ahead position settles against (our reading of the real-time energy imbalance settlement, not
re-verified against the protocols; at LZ_NORTH in 2021 the two differ by about 2 cents on average).

LIMITATION, PLAINLY: nobody can "buy and hold" a hub, and an individual cannot trade these prices at all.
Settling at ERCOT requires registration as a Qualified Scheduling Entity / Counter-Party and posted collateral.
ERCOT has no virtual-bid product as such: the day-ahead vs real-time spread is taken with DAM energy-only bids
and offers (or point-to-point obligations) by those qualified entities. This adapter is research on published
settlement prices: no bid curves, no clearing uncertainty, no credit rules.
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, Verification, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType

DOC_LIST = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS"
DOWNLOAD = "https://www.ercot.com/misdownload/servlets/mirDownload"
TZ = "America/Chicago"
_REPORTS = {"dam": (13060, "DAMLZHBSPP"), "rtm": (13061, "RTMLZHBSPP")}
_FIRST_DAY = pd.Timestamp("2010-12-01 06:00", tz="UTC")            # 2010-12-01 00:00 CST: nodal market go-live
_MAX_UNZIPPED = 400_000_000                                        # refuse absurd archives (the largest real file is ~25 MB)
_SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_CELL = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(?:<v>([^<]*)</v>)?</c>)')

#: symbol -> (node type, ERCOT settlement point type code, description). Codes as printed in the real-time file.
_POINTS: dict[str, tuple[str, str, str]] = {
    "HB_NORTH": ("hub", "HU", "North 345 kV trading hub"),
    "HB_HOUSTON": ("hub", "HU", "Houston 345 kV trading hub"),
    "HB_SOUTH": ("hub", "HU", "South 345 kV trading hub"),
    "HB_WEST": ("hub", "HU", "West 345 kV trading hub"),
    "HB_HUBAVG": ("hub", "AH", "ERCOT Hub Average (simple average of the four 345 kV hubs)"),
    "LZ_NORTH": ("load_zone", "LZ", "North competitive load zone"),
    "LZ_HOUSTON": ("load_zone", "LZ", "Houston competitive load zone"),
    "LZ_SOUTH": ("load_zone", "LZ", "South competitive load zone"),
    "LZ_WEST": ("load_zone", "LZ", "West competitive load zone"),
    "HB_BUSAVG": ("hub", "SH", "ERCOT Bus Average 345 kV hub"),
    "HB_PAN": ("hub", "HU", "Panhandle 345 kV hub (not in the 2010-2011 files)"),
    "LZ_AEN": ("load_zone", "LZ", "Austin Energy load zone"),
    "LZ_CPS": ("load_zone", "LZ", "CPS Energy (San Antonio) load zone"),
    "LZ_LCRA": ("load_zone", "LZ", "LCRA load zone"),
    "LZ_RAYBN": ("load_zone", "LZ", "Rayburn Electric Cooperative load zone"),
}
_CURATED = ("HB_NORTH", "HB_HOUSTON", "HB_SOUTH", "HB_WEST", "HB_HUBAVG", "LZ_NORTH", "LZ_HOUSTON", "LZ_SOUTH", "LZ_WEST")
_NOT_HOLDABLE = ("Electricity cannot be stored, so a hub cannot be bought and held: each delivery hour is a separate product that "
                 "settles once. The tradable object is the day-ahead vs real-time spread for an hour, and only for registered ERCOT "
                 "market participants with collateral — not for an individual.")


def _read_xlsx(blob: bytes) -> pd.DataFrame:
    """All data rows of every sheet of an ERCOT report workbook, as strings, with the header row as column names.

    Standard-library reader (no spreadsheet package is installed). The file is untrusted: it is only ever parsed,
    in memory, and every `<c>` cell must be accounted for — an unexpected layout raises instead of losing cells."""
    book = zipfile.ZipFile(io.BytesIO(blob))
    if sum(i.file_size for i in book.infolist()) > _MAX_UNZIPPED:
        raise ValueError("ercot: workbook is implausibly large; refusing to read it")
    raw_strings = book.read("xl/sharedStrings.xml")
    if b"<!DOCTYPE" in raw_strings or b"<!ENTITY" in raw_strings:
        raise ValueError("ercot: workbook declares XML entities; refusing to parse it")
    shared = np.array(["".join(t.text or "" for t in si.iter(_SHEET_NS + "t")) for si in ET.fromstring(raw_strings).iter(_SHEET_NS + "si")], dtype=object)
    sheets = [n for n in book.namelist() if n.lower().startswith("xl/worksheets/sheet") and n.lower().endswith(".xml")]
    frames, header = [], None
    for name in sorted(sheets, key=lambda n: int(re.sub(r"\D", "", n.rsplit("/", 1)[1]) or 0)):
        text = book.read(name).decode("utf-8")
        cells = _CELL.findall(text)
        if len(cells) != text.count("<c "):
            raise ValueError(f"ercot: {name}: read {len(cells)} of {text.count('<c ')} cells; the workbook layout has changed")
        if not cells:
            continue
        values = np.array([c[3] for c in cells], dtype=object)
        is_shared = np.array(['t="s"' in c[2] for c in cells])
        if any('t="' in c[2] and 't="s"' not in c[2] for c in cells):
            raise ValueError(f"ercot: {name}: unexpected cell type; the workbook layout has changed")
        values[is_shared] = shared[values[is_shared].astype(int)]
        wide = pd.DataFrame({"col": [c[0] for c in cells], "row": np.array([c[1] for c in cells], dtype=np.int64), "val": values}).pivot(index="row", columns="col", values="val")
        wide = wide[sorted(wide.columns, key=lambda c: (len(c), c))]
        names = [str(v) for v in wide.iloc[0]]
        if header is not None and names != header:
            raise ValueError(f"ercot: {name}: header {names} differs from {header}")
        header = names
        wide.columns = names
        frames.append(wide.iloc[1:])
    if not frames:
        raise ValueError("ercot: workbook has no data sheets")
    return pd.concat(frames, ignore_index=True)


def _tidy(raw: pd.DataFrame, report: str) -> pd.DataFrame:
    """Raw report rows -> columns `ts` (UTC start of the delivery period), `point`, `price`."""
    point_col = next(c for c in raw.columns if c.startswith("Settlement Point") and "Price" not in c and "Type" not in c)
    stray = raw[point_col].isna() | raw["Settlement Point Price"].isna()
    if int(stray.sum()) > 5:                       # the real-time file carries one generation-stamp row; anything more is a format change
        raise ValueError(f"ercot: {int(stray.sum())} {report} rows without a settlement point or price")
    raw = raw[~stray]
    if "Settlement Point Type" in raw.columns:
        raw = raw[~raw["Settlement Point Type"].isin(["LZEW", "LZ_DCEW"])]       # keep the plain LZ price (see module docstring)
    dates = raw["Delivery Date"].map({d: pd.Timestamp(pd.to_datetime(d, format="%m/%d/%Y")) for d in raw["Delivery Date"].unique()})
    if report == "dam":
        ending = pd.to_numeric(raw["Hour Ending"].str.split(":").str[0]).astype(int)
        offset = pd.to_timedelta(ending - 1, unit="h")
        bad = ~ending.between(1, 24)
    else:
        hour, quarter = pd.to_numeric(raw["Delivery Hour"]).astype(int), pd.to_numeric(raw["Delivery Interval"]).astype(int)
        offset = pd.to_timedelta((hour - 1) * 60 + (quarter - 1) * 15, unit="m")
        bad = ~hour.between(1, 24) | ~quarter.between(1, 4)
    if bad.any():
        raise ValueError(f"ercot: {int(bad.sum())} {report} rows with a delivery period outside the day")
    flag = raw["Repeated Hour Flag"]
    if not flag.isin(["N", "Y"]).all():
        raise ValueError("ercot: unexpected Repeated Hour Flag value")
    # Period START on the local clock. On the fall-back day 01:00-02:00 happens twice: flag N is the first pass
    # (daylight time), flag Y the second (standard time). A label that does not exist locally raises.
    local = pd.DatetimeIndex(dates + offset).tz_localize(TZ, ambiguous=(flag == "N").to_numpy(), nonexistent="raise")
    out = pd.DataFrame({"ts": local.tz_convert("UTC"), "point": raw[point_col].to_numpy(), "price": pd.to_numeric(raw["Settlement Point Price"]).to_numpy(dtype=float)})
    if out.duplicated(["point", "ts"]).any():
        raise ValueError(f"ercot: {report} file has two prices for the same settlement point and UTC period")
    return out


@register
class Ercot(MarketAdapter):
    id = "ercot"
    name = "ERCOT day-ahead and real-time settlement point prices (hubs and load zones)"
    market_types = (MarketType.POWER,)
    source_url = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=13060"
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("1h", "15m")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {MarketType.POWER: (
        "Research on public settlement prices only. Trading the day-ahead vs real-time spread at ERCOT requires registered "
        "market-participant (QSE / Counter-Party) status and posted collateral, which an individual does not have; ERCOT also has no "
        "formal virtual-bid product (the spread is taken with DAM energy-only bids and offers by qualified entities). Hubs and load "
        "zones only (no resource nodes); cleared prices only (no bid curves, no clearing risk, no credit rules); uplift is an "
        "estimate; the current year lags by up to ~6 weeks.")}
    verify_spec = (
        {"symbol": "HB_NORTH", "kind": "curve", "interval": "1h", "start": "2021-02-01", "end": "2021-03-01", "min_rows": 672},
        {"symbol": "LZ_HOUSTON", "kind": "curve", "interval": "15m", "start": "2021-11-01", "end": "2021-11-15", "min_rows": 1344},
    )
    research_universes = {
        "hubs": {"symbols": ["HB_NORTH", "HB_HOUSTON", "HB_SOUTH", "HB_WEST"], "interval": "1h", "start": "2019-01-01", "end": "2026-01-01"},
        "north": {"symbols": ["HB_NORTH", "LZ_NORTH"], "interval": "1h", "start": "2021-01-01", "end": "2023-01-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0, timeout_s=180.0)
        self._docs: dict[str, dict[int, str]] = {}
        self._years: dict[tuple[str, int], pd.DataFrame] = {}     # parsed yearly files, kept for this process only

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in _POINTS:
            raise KeyError(f"ercot has no hub or load zone named {symbol!r}; known: {sorted(_POINTS)}")
        node_type, code, text = _POINTS[symbol]
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.POWER, name=f"ERCOT {text}", base="MWh", quote="USD",
            multiplier=1.0, tick_size=0.01, settlement="cash",
            meta={"price_unit": "USD/MWh", "node_type": node_type, "ercot_settlement_point_type": code, "timezone": TZ,
                  "day_ahead_resolution": "1h", "real_time_resolution": "15m", "storable": False, "buy_and_hold": False,
                  "tradable_by_individual": False, "note": _NOT_HOLDABLE})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """The four 345 kV trading hubs, the hub average and the four competitive load zones by default; `all=True`
        adds the bus-average and Panhandle hubs and the four municipal/co-op load zones (15 points: everything in the files)."""
        return [self.instrument(s) for s in (_POINTS if all else _CURATED)]

    # ---- data ---------------------------------------------------------------------------------------------
    def _doc_ids(self, report: str) -> dict[int, str]:
        if report not in self._docs:
            type_id, prefix = _REPORTS[report]
            listing = self.http.get_json(DOC_LIST, params={"reportTypeId": type_id})
            found: dict[int, str] = {}
            for item in listing["ListDocsByRptTypeRes"]["DocumentList"]:
                doc = item["Document"]
                match = re.fullmatch(prefix + r"_(\d{4})", str(doc.get("FriendlyName", "")))
                if match:
                    found[int(match.group(1))] = str(int(doc["DocID"]))
            self._docs[report] = found
        return self._docs[report]

    def _year(self, report: str, year: int) -> pd.DataFrame | None:
        """One yearly report, parsed (None if ERCOT lists no file for that year). Downloaded once per process."""
        if (report, year) not in self._years:
            doc_id = self._doc_ids(report).get(year)
            if doc_id is None:
                return None
            outer = zipfile.ZipFile(io.BytesIO(self.http.get_bytes(DOWNLOAD, params={"doclookupId": doc_id})))
            members = [i for i in outer.infolist() if i.filename.lower().endswith(".xlsx")]
            if len(members) != 1 or members[0].file_size > _MAX_UNZIPPED:
                raise ValueError(f"ercot: expected one workbook in the {report} {year} archive, found {[i.filename for i in outer.infolist()]}")
            while len(self._years) >= 6:                           # bound memory: a real-time year is ~500k rows
                self._years.pop(next(iter(self._years)))
            self._years[(report, year)] = _tidy(_read_xlsx(outer.read(members[0])), report)
        return self._years[(report, year)]

    def _series(self, report: str, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        """Prices for one point with period start in [start, end), from as many yearly files as the window touches."""
        first_year, last_year = start.tz_convert(TZ).year, (end - pd.Timedelta(seconds=1)).tz_convert(TZ).year
        parts = []
        for year in range(first_year, last_year + 1):
            frame = self._year(report, year)
            if frame is not None:
                rows = frame[(frame["point"] == symbol) & (frame["ts"] >= start) & (frame["ts"] < end)]
                parts.append(pd.Series(rows["price"].to_numpy(), index=pd.DatetimeIndex(rows["ts"])))
        series = pd.concat(parts) if parts else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        if series.index.has_duplicates:
            raise ValueError(f"ercot: {symbol}: the same UTC period appears in two yearly {report} files")
        return series.sort_index()

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Settlement point prices with delivery-period start in [start, end) (UTC). `start=None` means one year before `end`
        (each year is a ~14 MB download); history begins 2010-12-01."""
        if kind is not DataKind.CURVE:
            raise ValueError("ercot serves DataKind.CURVE only")
        if interval not in self.intervals:
            raise ValueError(f"interval must be one of {list(self.intervals)}")
        self.instrument(symbol)                                    # unknown symbols fail here, before any download
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        start = max(start if start is not None else end - pd.Timedelta(days=365), _FIRST_DAY)
        native = self._series("rtm", symbol, start, end) if start < end else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        if interval == "15m":
            frame = pd.DataFrame({"real_time": native})
        else:
            hours = native.groupby(native.index.floor("h")).agg(["mean", "count"])
            real_time = hours["mean"].where(hours["count"] == 4)   # a partial hour is not an hourly price
            day_ahead = self._series("dam", symbol, start, end)
            frame = pd.concat([day_ahead.rename("day_ahead"), real_time.rename("real_time")], axis=1).sort_index()
            frame = frame.dropna(how="all")
            frame.attrs["incomplete_real_time_hours"] = int((hours["count"] != 4).sum())
        frame.index = pd.DatetimeIndex(frame.index, name="ts").tz_convert("UTC")
        frame.attrs.update({"allow_nonpositive": True, "price_unit": "USD/MWh", "source_timezone": TZ, "stamp": "UTC start of the delivery period"})
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable("ercot: there is no quote to paper-trade against — only settlement prices published after the fact")

    def verify(self) -> Verification:
        self._docs.clear()
        self._years.clear()                                        # verification must hit the network, not this process's memory
        return super().verify()

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_per_unit=0.10,     # USD per MWh: an ESTIMATE of uplift, see notes
            settlement="cash, per delivery hour, on ERCOT's daily settlement statements (collateral posted in advance)",
            notes=(
                "ESTIMATE, NOT A TARIFF RATE. ERCOT publishes no per-MWh transaction fee for DAM energy-only bids and offers; what such "
                "a position pays beyond the price difference is uplift: the DAM make-whole charge (on cleared DAM purchases) and the RUC "
                "capacity-short charge (on sellers with no physical cover). Published facts used: the Independent Market Monitor's 2024 "
                "State of the Market report, Table 6, gives RUC make-whole payments of $0.40M (2020), $5.38M (2021), $42.78M (2022), $3.63M "
                "(2023) and $2.69M (2024), and says capacity-short QSEs bear a portion and the rest is shared by load ratio. Assumption: "
                "the worst of those years spread over roughly 430 TWh of annual ERCOT load (round figure, not re-verified) is about "
                "$0.10/MWh; other years work out near $0.001-0.013/MWh. The real charge is hourly, lumpy and falls first on capacity-short "
                "sellers, so in scarcity hours it can be far higher than this flat rate. The ERCOT System Administration Fee ($0.63/MWh "
                "from 2024, PUCT-approved) is charged on load, not on DAM-only positions, and is not included. No spread or slippage is "
                "modelled because positions settle at the published clearing prices; the unmodelled risk is the bid not clearing. "
                "COLLATERAL (general knowledge of the Nodal Protocols, sections 4.4.10 and 16.11; not re-verified this session): a "
                "Counter-Party must be registered, meet minimum capitalisation and post collateral against its total potential exposure; "
                "every DAM bid and offer is credit-checked at submission against available credit, with exposure for energy-only "
                "bids/offers set from the bid price and high percentiles of recent day-ahead vs real-time price differences. The "
                "spread engine does not simulate collateral."),
            sources=("https://potomaceconomics.com/wp-content/uploads/2025/06/2024-State-of-the-Market-Report.pdf",
                     "https://www.ercot.com/mktrules/nprotocols/current",
                     "https://www.ercot.com/services/comm/mkt_notices/M-A010924-01"))
