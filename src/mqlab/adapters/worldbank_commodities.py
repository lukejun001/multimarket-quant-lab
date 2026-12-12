"""World Bank Commodity Price Data ("the Pink Sheet") — monthly benchmark prices for about 70 commodities, 1960 onward.

Source: the workbook `CMO-Historical-Data-Monthly.xlsx` linked from the World Bank's Commodity Markets page (public,
keyless; World Bank open-data terms, attribution required). The document address changes when the World Bank reissues
the file, so the adapter reads the current link from that page and falls back to the last address seen working
(2026-11-20). No spreadsheet library is used: an .xlsx file is a zip of XML and is parsed in memory with the standard
library. Nothing is written to disk, executed or unpickled.

WHAT THESE NUMBERS ARE — AND ARE NOT
  * Each value is the AVERAGE of a benchmark's daily (sometimes weekly) quotations over a calendar month, in nominal
    US dollars per the unit in `Instrument.meta["unit"]`. A monthly average is NOT a price anyone could trade at:
    nobody buys "the October average" on a day in October. So there is no OHLC and no `DataKind.BARS`; the series
    is served as `DataKind.CURVE` (interval `1M`, column `price`), stamped at 00:00Z on the FIRST day of the month.
  * PUBLICATION LAG: month M's average is published early in month M+1 — on or about the second business day
    (observed: the file for December 2024 is dated 2025-01-03 and the file for October 2026 is dated 2026-11-03). A
    backtest must not use the row stamped M-01 before roughly M+1-05. The safe rule, used in this adapter's example:
    a signal built from month M is acted on in month M+2, every day of which is after the publication of M.
  * REVISIONS: the file is the latest vintage, not a point-in-time archive. Recent months are revised (the workbook's
    own "Mismatch Details" sheet lists revisions against the previous issue; LNG Japan's last two months are stated
    to be estimates), so the most recent rows can differ slightly from what was known at the time.
  * DEFINITION BREAKS: many series splice different quotations over time (for example "Coal, Australian" is a futures
    price from February 2022 and a spot price before; several vegetable-oil series changed basis in 2021 and 2024-26).
    The workbook's "Description" sheet documents each one. A momentum signal can pick up a splice as a price move.
  * Averaging also smooths: month-to-month changes of averages are positively autocorrelated even for a random walk
    (Working, 1960), so "momentum" measured between ADJACENT months of this data is partly an artefact.

Missing values ("…" in the workbook: the series did not exist yet, or was discontinued) are absent rows, never filled.
One download serves every symbol for ten minutes within a process (the whole dataset is one 0.6 MB file).
"""
from __future__ import annotations

import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

PAGE = "https://www.worldbank.org/en/research/commodity-markets"
LAST_KNOWN_URL = "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx"
_LINK = re.compile(r"https://thedocs\.worldbank\.org/[A-Za-z0-9/_.-]+?/CMO-Historical-Data-Monthly\.xlsx")
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_MONTH = re.compile(r"^(\d{4})M(\d{2})$")
_MAX_MEMBER_BYTES = 60_000_000          # the price sheet is about 2.6 MB of XML; refuse anything absurd (zip bomb)
_TTL_S = 600.0
PUBLICATION_LAG = "month M is published on or about the second business day of month M+1; do not use it before about day 5 of M+1"

#: The main series (the default instrument list): symbol -> sector. Symbols are the workbook's column names in upper snake case.
MAIN: dict[str, str] = {
    "CRUDE_OIL_AVERAGE": "energy", "CRUDE_OIL_BRENT": "energy", "CRUDE_OIL_DUBAI": "energy", "CRUDE_OIL_WTI": "energy",
    "NATURAL_GAS_US": "energy", "NATURAL_GAS_EUROPE": "energy", "LIQUEFIED_NATURAL_GAS_JAPAN": "energy",
    "COAL_AUSTRALIAN": "energy", "COAL_SOUTH_AFRICAN": "energy",
    "ALUMINUM": "base_metals", "COPPER": "base_metals", "LEAD": "base_metals", "NICKEL": "base_metals", "TIN": "base_metals", "ZINC": "base_metals",
    "IRON_ORE_CFR_SPOT": "base_metals",
    "GOLD": "precious_metals", "SILVER": "precious_metals", "PLATINUM": "precious_metals",
    "MAIZE": "grains", "WHEAT_US_HRW": "grains", "WHEAT_US_SRW": "grains", "RICE_THAI_5": "grains",
    "SOYBEANS": "oils_and_meals", "SOYBEAN_OIL": "oils_and_meals", "SOYBEAN_MEAL": "oils_and_meals", "PALM_OIL": "oils_and_meals",
    "COCOA": "softs", "COFFEE_ARABICA": "softs", "COFFEE_ROBUSTA": "softs", "SUGAR_WORLD": "softs", "COTTON_A_INDEX": "softs",
    "RUBBER_RSS3": "softs", "TEA_AVG_3_AUCTIONS": "softs",
    "UREA": "fertilisers", "DAP": "fertilisers", "TSP": "fertilisers", "PHOSPHATE_ROCK": "fertilisers", "POTASSIUM_CHLORIDE": "fertilisers",
}
#: Where a liquid front-month future tracks the benchmark, its symbol on the `yahoo` adapter (used as an independent check).
FUTURES_PROXY = {"CRUDE_OIL_WTI": "CL=F", "CRUDE_OIL_BRENT": "BZ=F", "NATURAL_GAS_US": "NG=F", "GOLD": "GC=F", "SILVER": "SI=F", "PLATINUM": "PL=F",
                 "COPPER": "HG=F", "MAIZE": "ZC=F", "SOYBEANS": "ZS=F", "WHEAT_US_SRW": "ZW=F", "WHEAT_US_HRW": "KE=F", "COCOA": "CC=F",
                 "COFFEE_ARABICA": "KC=F", "SUGAR_WORLD": "SB=F"}


def symbol_for(header: str) -> str:
    """'Crude oil, Brent' -> 'CRUDE_OIL_BRENT'; 'Rice, Thai 5% ' -> 'RICE_THAI_5'; 'Potassium chloride **' -> 'POTASSIUM_CHLORIDE'."""
    return re.sub(r"[^A-Z0-9]+", "_", header.upper()).strip("_")


def read_xlsx_sheet(blob: bytes, sheet_name: str) -> list[dict[str, str | None]]:
    """Rows of one worksheet as {column letters: cell text}, straight from the zip's XML, in memory.

    The content is untrusted: XML with a DOCTYPE or entity declarations is refused (no entity expansion), members
    larger than `_MAX_MEMBER_BYTES` are refused, and cell values are only ever treated as text."""
    book = zipfile.ZipFile(io.BytesIO(blob))

    def member(name: str) -> ET.Element:
        info = book.getinfo(name)
        if info.file_size > _MAX_MEMBER_BYTES:
            raise ValueError(f"workbook member {name} is {info.file_size} bytes: refusing to expand it")
        raw = book.read(name)
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            raise ValueError(f"workbook member {name} declares a DOCTYPE or entities: refusing to parse it")
        return ET.fromstring(raw)

    targets = {rel.get("Id"): rel.get("Target") for rel in member("xl/_rels/workbook.xml.rels")}
    sheets = {s.get("name"): targets[s.get(_REL)] for s in member("xl/workbook.xml").iter(f"{_NS}sheet")}
    if sheet_name not in sheets:
        raise ValueError(f"workbook has no sheet {sheet_name!r}; it has {sorted(sheets)}")
    strings = ["".join(t.text or "" for t in item.iter(f"{_NS}t")) for item in member("xl/sharedStrings.xml")]
    path = sheets[sheet_name].lstrip("/")
    rows: list[dict[str, str | None]] = []
    for row in member(path if path.startswith("xl/") else f"xl/{path}").iter(f"{_NS}row"):
        cells: dict[str, str | None] = {}
        for cell in row.iter(f"{_NS}c"):
            column = re.match(r"[A-Z]+", cell.get("r") or "")
            value = cell.find(f"{_NS}v")
            if column is None:
                continue
            if cell.get("t") == "s" and value is not None:
                cells[column.group(0)] = strings[int(value.text)]
            elif cell.get("t") == "inlineStr":
                cells[column.group(0)] = "".join(t.text or "" for t in cell.iter(f"{_NS}t"))
            else:
                cells[column.group(0)] = value.text if value is not None else None
        rows.append(cells)
    return rows


def parse_monthly_prices(blob: bytes) -> tuple[pd.DataFrame, dict[str, dict[str, str]], str]:
    """(months x symbols frame of floats with NaN where the sheet has no number, {symbol: {header, unit}}, 'Updated on ...' text)."""
    rows = read_xlsx_sheet(blob, "Monthly Prices")
    first = next(i for i, r in enumerate(rows) if _MONTH.match(str(r.get("A") or "")))
    header = next(r for r in reversed(rows[:first]) if not r.get("A") and sum(1 for v in r.values() if v and not v.strip().startswith("(")) > 10)
    units = rows[first - 1]
    updated = next((str(r["A"]) for r in rows[:first] if str(r.get("A") or "").lower().startswith("updated")), "")
    columns = {col: name.strip() for col, name in header.items() if name and name.strip()}
    info = {symbol_for(name): {"header": name.replace("**", "").strip(), "unit": str(units.get(col) or "").strip().strip("()")} for col, name in columns.items()}
    if len(info) != len(columns):
        raise ValueError("two workbook columns map to the same symbol")

    def number(text: str | None) -> float:
        try:
            return float(text)        # "…" (no data) and blanks are not numbers
        except (TypeError, ValueError):
            return float("nan")

    stamps, values = [], []
    for r in rows[first:]:
        m = _MONTH.match(str(r.get("A") or ""))
        if m:
            stamps.append(f"{m.group(1)}-{m.group(2)}-01")
            values.append([number(r.get(col)) for col in columns])
    frame = pd.DataFrame(values, index=to_utc_index(stamps), columns=[symbol_for(n) for n in columns.values()], dtype="float64")
    return frame, info, updated


@register
class WorldBankCommodities(MarketAdapter):
    id = "worldbank_commodities"
    name = "World Bank Pink Sheet — monthly commodity benchmark prices"
    market_types = (MarketType.COMMODITY,)
    source_url = PAGE
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("1M",)
    trading_days = 252.0
    session_hours = 24.0
    fidelity = "settlement"       # published benchmark averages; no executable prices of any kind
    limitations = {MarketType.COMMODITY: "Monthly AVERAGES of benchmark quotations, published about two business days after month-end and later revised: "
                                         "reference series, not tradable prices. No daily data, no OHLC, no volume, no futures curve or roll; several "
                                         "series splice different quotations over time. Usable for signal research only."}
    verify_spec = (
        {"symbol": "CRUDE_OIL_BRENT", "kind": "curve", "interval": "1M", "start": "2000-01-01", "end": "2024-01-01", "min_rows": 288},
        {"symbol": "GOLD", "kind": "curve", "interval": "1M", "start": "1960-01-01", "end": "2024-01-01", "min_rows": 768},
        {"symbol": "UREA", "kind": "curve", "interval": "1M", "start": "2010-01-01", "end": "2024-01-01", "min_rows": 168},
    )
    research_universes: dict[str, dict[str, Any]] = {}      # none: no bars and nothing tradable to hand the research loop

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.5, timeout_s=60.0)
        self._book: tuple[float, pd.DataFrame, dict[str, dict[str, str]], str] | None = None
        self.last_url = ""

    # ---- the workbook -------------------------------------------------------------------------------------
    def workbook_url(self) -> str:
        """The current monthly workbook, read from the Commodity Markets page; the last address seen working if the page cannot be read."""
        try:
            found = _LINK.search(self.http.get_text(PAGE))
        except Exception:
            found = None
        return found.group(0) if found else LAST_KNOWN_URL

    def _load(self, fresh: bool = False) -> tuple[pd.DataFrame, dict[str, dict[str, str]], str]:
        if fresh or self._book is None or time.monotonic() - self._book[0] > _TTL_S:
            url = self.workbook_url()
            frame, info, updated = parse_monthly_prices(self.http.get_bytes(url))
            if frame.empty:
                raise AdapterUnavailable(f"{self.id}: no monthly rows found in {url}")
            self._book, self.last_url = (time.monotonic(), frame, info, updated), url
        return self._book[1], self._book[2], self._book[3]

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        frame, info, updated = self._load()
        if symbol not in info:
            raise KeyError(f"worldbank_commodities has no series {symbol!r}; available: {sorted(info)}")
        series = frame[symbol].dropna()
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.COMMODITY, name=info[symbol]["header"], base=symbol, quote="USD",
            settlement="none", tradable=False,
            meta={"unit": info[symbol]["unit"], "sector": MAIN.get(symbol, "other"), "frequency": "monthly average, nominal USD",
                  "first_month": series.index[0].strftime("%Y-%m") if len(series) else None, "last_month": series.index[-1].strftime("%Y-%m") if len(series) else None,
                  "publication_lag": PUBLICATION_LAG, "workbook_updated": updated, "futures_proxy_on_yahoo": FUTURES_PROXY.get(symbol),
                  "definitions": "see the workbook's 'Description' sheet; several series splice different quotations over time",
                  "license": "World Bank open data terms of use (attribution: World Bank Commodity Price Data, The Pink Sheet)"})

    def list_instruments(self, all: bool = False, sector: str | None = None, **_: Any) -> list[Instrument]:
        """The 39 main series by default (crude oil, gas, coal, base and precious metals, grains, oils and meals, softs,
        fertilisers); `all=True` lists every column of the workbook's price sheet (about 71); `sector=` filters the main set."""
        _, info, _ = self._load()
        symbols = list(info) if all else [s for s in MAIN if s in info and (sector is None or MAIN[s] == sector)]
        return [self.instrument(s) for s in symbols]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Monthly averages for months whose first day is in [start, end), column `price`. Months without a value are absent."""
        if kind is not DataKind.CURVE or interval != "1M":
            raise ValueError("worldbank_commodities serves DataKind.CURVE at interval '1M' only (monthly averages; there are no bars)")
        frame, info, _ = self._load()
        if symbol not in info:
            raise KeyError(f"worldbank_commodities has no series {symbol!r}")
        series = frame[symbol].dropna()
        if start is not None:
            series = series[series.index >= start]
        if end is not None:
            series = series[series.index < end]
        return series.to_frame("price")

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable(f"{self.id}: {symbol} is a monthly average published after the month ends; it has no bid or ask and cannot be paper-traded")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        """A PROXY: these benchmarks cannot be traded, so there is no venue fee schedule to quote. The numbers are the
        assumed all-in cost of holding the exposure through front-month futures, for signal studies only."""
        liquid = instrument.symbol in FUTURES_PROXY
        return CostModel(
            fee_bps=0.5,                                # assumption: about USD 2.50 exchange + broker fee on a ~USD 50,000 futures contract
            half_spread_bps=2.0 if liquid else 15.0,    # assumption: one tick on a liquid contract; far wider where no liquid future exists
            slippage_bps=7.5 if liquid else 35.0,       # assumption: includes the cost of rolling the contract, amortised per rebalance
            settlement="none (reference series)",
            notes="PROXY COST, ALL ASSUMPTIONS — NOT A VENUE FEE SCHEDULE. A monthly average benchmark cannot be bought or sold. "
                  f"Per side: {'10' if liquid else '50'} bp in total (fee 0.5 bp + half-spread + slippage and roll), meant as the rough cost of "
                  f"carrying the exposure in {'a liquid front-month future (' + FUTURES_PROXY[instrument.symbol] + ' on Yahoo)' if liquid else 'an illiquid or OTC proxy: no liquid listed future tracks this benchmark'}. "
                  "Only the order of magnitude of the exchange fee is a published fact (CME fee schedule); spread, slippage and roll are assumptions, "
                  "and a futures position would also earn or pay roll yield that the spot benchmark does not show.",
            sources=("https://www.cmegroup.com/company/clearing-fees.html", PAGE))
