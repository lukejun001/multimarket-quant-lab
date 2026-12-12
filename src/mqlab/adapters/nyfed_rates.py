"""Overnight money-market reference rates — New York Fed Markets Data API, plus €STR (ECB) and SONIA (Bank of England).

Sources (all public, keyless, verified reachable from this machine on 2026-11-20):
  * New York Fed Markets Data API — SOFR, BGCR, TGCR (from 2018-04-02), EFFR (from 2000-07-03, with the FOMC target),
    OBFR (from 2016-03-01), and the SOFR Averages and Index (from 2020-03-02; the index is 1.00000000 on 2018-04-02).
  * ECB Data Portal — the euro short-term rate (€STR, from 2019-10-01) with its 25th/75th percentiles, volume and count.
  * Bank of England IADB — SONIA (series IUDSOIA, from 1997-01-02).

THESE ARE REFERENCE RATES, NOT INSTRUMENTS. Nobody can buy "SOFR": each series is the volume-weighted median (or
trimmed mean) of overnight transactions that already happened, published the NEXT business morning. They are the
settlement underlyings of SOFR / fed funds / SONIA / €STR futures and swaps, which is what a trader actually holds;
`Instrument.meta["trades_against"]` names those. Every instrument here is `tradable=False`, `settlement="none"`.

Data conventions:
  * `DataKind.CURVE`, interval `1d`, one row per publication (business) day, stamped at 00:00Z of the EFFECTIVE date
    (the day the overnight loans were made). The rate for effective date D is published on the next business day
    (New York Fed: about 08:00 ET for SOFR/BGCR/TGCR, 09:00 ET for EFFR/OBFR; ECB: 08:00 CET; BoE: 09:00 London), so
    a study must not use row D before D+1. Nothing is forward-filled: weekends and holidays are absent.
  * Rates are in PERCENT per annum (5.25 means 5.25 %). Money-market day count: ACT/360 for USD and EUR, ACT/365 for GBP.
  * Columns for the New York Fed rates: `rate`, `p1`, `p25`, `p75`, `p99` (percentiles of the transaction rates),
    `volume_bn` (USD billions). EFFR adds `target_from`, `target_to` (the FOMC target range; before 2008-12-16 the
    target was a single number, served as `target_from` with `target_to` NaN), and `intraday_low`, `intraday_high`,
    `std_dev`, which the Fed published instead of percentiles and volume before 2016-03-01. Fields the source did not
    publish for a date are NaN, never filled.
  * `SOFR_INDEX`: `index`, `avg_30d`, `avg_90d`, `avg_180d` as published (the index value for date D compounds the
    rates effective BEFORE D).
  * `ESTR`: `rate`, `p25`, `p75`, `volume_bn` (EUR billions), `n_transactions`. `SONIA`: `rate`.
  * Rates can be zero or negative (€STR was negative until 2022), so frames carry `allow_nonpositive`.
"""
from __future__ import annotations

import csv
import io
from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

NYFED = "https://markets.newyorkfed.org/api/rates"
ECB = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT+R25+R75+TT+NT"
BOE = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"

_RATE_FIELDS = {"percentRate": "rate", "percentPercentile1": "p1", "percentPercentile25": "p25", "percentPercentile75": "p75",
                "percentPercentile99": "p99", "volumeInBillions": "volume_bn"}
_EFFR_FIELDS = {**_RATE_FIELDS, "targetRateFrom": "target_from", "targetRateTo": "target_to", "intraDayLow": "intraday_low",
                "intraDayHigh": "intraday_high", "stdDeviation": "std_dev"}
_INDEX_FIELDS = {"index": "index", "average30day": "avg_30d", "average90day": "avg_90d", "average180day": "avg_180d"}
_ECB_FIELDS = {"WT": "rate", "R25": "p25", "R75": "p75", "TT": "volume_bn", "NT": "n_transactions"}

_USD_PROXIES = "CME 1-month (SR1) and 3-month (SR3) SOFR futures, SOFR OIS swaps, Treasury bills, repo and money-market funds"
#: symbol -> (source, path, column map, inception, currency, description, day count, what trades against it)
_SERIES: dict[str, dict[str, Any]] = {
    "SOFR": dict(src="nyfed", path="secured/sofr", fields=_RATE_FIELDS, inception="2018-04-02", ccy="USD", day_count="ACT/360",
                 name="Secured Overnight Financing Rate", trades_against=_USD_PROXIES,
                 method="volume-weighted median of overnight Treasury repo (tri-party, GCF and FICC-cleared bilateral)"),
    "EFFR": dict(src="nyfed", path="unsecured/effr", fields=_EFFR_FIELDS, inception="2000-07-03", ccy="USD", day_count="ACT/360",
                 name="Effective Federal Funds Rate", trades_against="CME 30-day federal funds futures (ZQ), fed funds OIS swaps",
                 method="volume-weighted median of overnight federal funds transactions (FR 2420); a volume-weighted mean of brokered trades before 2016-03-01"),
    "OBFR": dict(src="nyfed", path="unsecured/obfr", fields=_RATE_FIELDS, inception="2016-03-01", ccy="USD", day_count="ACT/360",
                 name="Overnight Bank Funding Rate", trades_against="no listed derivative; a cross-check on EFFR (fed funds plus Eurodollar and selected deposits)",
                 method="volume-weighted median of overnight fed funds, Eurodollar and selected deposit transactions"),
    "BGCR": dict(src="nyfed", path="secured/bgcr", fields=_RATE_FIELDS, inception="2018-04-02", ccy="USD", day_count="ACT/360",
                 name="Broad General Collateral Rate", trades_against="no listed derivative; tri-party and GCF repo themselves",
                 method="volume-weighted median of tri-party and GCF Treasury repo"),
    "TGCR": dict(src="nyfed", path="secured/tgcr", fields=_RATE_FIELDS, inception="2018-04-02", ccy="USD", day_count="ACT/360",
                 name="Tri-Party General Collateral Rate", trades_against="no listed derivative; tri-party repo itself",
                 method="volume-weighted median of tri-party Treasury repo (excluding GCF and Fed trades)"),
    "SOFR_INDEX": dict(src="nyfed", path="secured/sofrai", fields=_INDEX_FIELDS, inception="2020-03-02", ccy="USD", day_count="ACT/360",
                       name="SOFR Index and 30/90/180-day SOFR Averages", trades_against=_USD_PROXIES,
                       method="daily compounding of SOFR from 1.00000000 on 2018-04-02; published from 2020-03-02"),
    "ESTR": dict(src="ecb", fields=_ECB_FIELDS, inception="2019-10-01", ccy="EUR", day_count="ACT/360", name="Euro short-term rate (€STR)",
                 trades_against="Eurex and ICE €STR futures, €STR OIS swaps",
                 method="volume-weighted trimmed mean of unsecured overnight borrowing by euro-area banks (MMSR)"),
    "SONIA": dict(src="boe", fields={"IUDSOIA": "rate"}, inception="1997-01-02", ccy="GBP", day_count="ACT/365", name="Sterling Overnight Index Average (SONIA)",
                  trades_against="ICE and CME SONIA futures, SONIA OIS swaps",
                  method="volume-weighted trimmed mean of unsecured overnight sterling deposits (reformed 2018-04-23; earlier values are the brokered-market SONIA)"),
}
_PUBLISHED = {"nyfed": "next US business day, about 08:00 ET (SOFR, BGCR, TGCR, index) or 09:00 ET (EFFR, OBFR)",
              "ecb": "next TARGET2 business day, 08:00 CET", "boe": "next London business day, 09:00"}
_DOCS = {"nyfed": "https://www.newyorkfed.org/markets/reference-rates", "ecb": "https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_short-term_rate/html/index.en.html",
         "boe": "https://www.bankofengland.co.uk/markets/sonia-benchmark"}


@register
class NyFedRates(MarketAdapter):
    id = "nyfed_rates"
    name = "Overnight reference rates (New York Fed SOFR/EFFR/OBFR/BGCR/TGCR, ECB €STR, BoE SONIA)"
    market_types = (MarketType.RATE,)
    source_url = NYFED
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("1d",)
    trading_days = 250.0          # US government securities business days a year (2019-2025 average of the SOFR calendar)
    session_hours = 24.0
    fidelity = "settlement"       # official fixings: the values rate futures and swaps settle against
    limitations = {MarketType.RATE: "Reference rates only (published fixings, percent per annum): not instruments. No futures, swap or bill prices, "
                                    "so nothing here can be bought or sold and backtests are measurements of realised carry, not of a tradable position."}
    verify_spec = (
        {"symbol": "SOFR", "kind": "curve", "interval": "1d", "start": "2019-09-01", "end": "2019-10-01", "min_rows": 20},
        {"symbol": "EFFR", "kind": "curve", "interval": "1d", "start": "2022-01-01", "end": "2023-01-01", "min_rows": 248},
        {"symbol": "ESTR", "kind": "curve", "interval": "1d", "start": "2019-10-01", "end": "2019-11-01", "min_rows": 23},
        {"symbol": "SONIA", "kind": "curve", "interval": "1d", "start": "2020-01-01", "end": "2020-02-01", "min_rows": 22},
    )
    research_universes: dict[str, dict[str, Any]] = {}      # none: there are no bars and nothing tradable to hand the research loop

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.3)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in _SERIES:
            raise KeyError(f"nyfed_rates has no series {symbol!r}; available: {sorted(_SERIES)}")
        s = _SERIES[symbol]
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.RATE, name=s["name"], base=symbol, quote=s["ccy"],
            settlement="none", tradable=False,
            meta={"unit": "percent per annum" if symbol != "SOFR_INDEX" else "index level (1.0 on 2018-04-02) and percent per annum averages",
                  "day_count": s["day_count"], "inception": s["inception"], "method": s["method"], "published": _PUBLISHED[s["src"]],
                  "trades_against": s["trades_against"], "columns": list(s["fields"].values()), "documentation": _DOCS[s["src"]]})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """All eight series this adapter serves (five New York Fed rates, the SOFR Index, €STR and SONIA): the full list."""
        return [self.instrument(s) for s in _SERIES]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Daily fixings with effective date in [start, end). `start=None` means the series' inception."""
        if kind is not DataKind.CURVE or interval != "1d":
            raise ValueError("nyfed_rates serves DataKind.CURVE at interval '1d' only")
        s = _SERIES[self.instrument(symbol).symbol]
        today = pd.Timestamp.now(tz="UTC").normalize()
        start = max(start, pd.Timestamp(s["inception"], tz="UTC")) if start is not None else pd.Timestamp(s["inception"], tz="UTC")
        end = min(end, today + pd.Timedelta(days=1)) if end is not None else today + pd.Timedelta(days=1)
        last = (end - pd.Timedelta(nanoseconds=1)).normalize()            # last calendar date inside [start, end)
        columns = list(s["fields"].values())
        if last < start.normalize():
            frame = pd.DataFrame(columns=columns, index=to_utc_index([]), dtype="float64")
        else:
            frame = getattr(self, f"_fetch_{s['src']}")(s, start.normalize(), last).reindex(columns=columns)
            frame = frame.apply(pd.to_numeric, errors="coerce").astype("float64")      # the source writes "NA" in a few early fields
        frame = frame[(frame.index >= start) & (frame.index < end)].sort_index()
        frame = frame[frame[columns[0]].notna()]
        frame.attrs["allow_nonpositive"] = True
        return frame

    def _fetch_nyfed(self, s: dict[str, Any], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        data = self.http.get_json(f"{NYFED}/{s['path']}/search.json", params={"startDate": first.strftime("%Y-%m-%d"), "endDate": last.strftime("%Y-%m-%d")})
        rows = data.get("refRates") or []
        frame = pd.DataFrame([{col: r.get(key) for key, col in s["fields"].items()} for r in rows], index=to_utc_index([r["effectiveDate"] for r in rows]))
        return frame

    def _fetch_ecb(self, s: dict[str, Any], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        text = self.http.get_text(ECB, params={"format": "csvdata", "startPeriod": first.strftime("%Y-%m-%d"), "endPeriod": last.strftime("%Y-%m-%d")})
        records = [(r["TIME_PERIOD"], s["fields"][r["DATA_TYPE_EST"]], float(r["OBS_VALUE"]))
                   for r in csv.DictReader(io.StringIO(text)) if r.get("DATA_TYPE_EST") in s["fields"] and r.get("OBS_VALUE") not in (None, "")]
        if not records:
            return pd.DataFrame(index=to_utc_index([]))
        frame = pd.DataFrame(records, columns=["date", "field", "value"]).pivot(index="date", columns="field", values="value")
        frame.index = to_utc_index(frame.index)
        frame.columns.name = None
        if "volume_bn" in frame:
            frame["volume_bn"] = frame["volume_bn"] / 1000.0      # the ECB publishes EUR millions
        return frame

    def _fetch_boe(self, s: dict[str, Any], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        text = self.http.get_text(BOE, params={"csv.x": "yes", "Datefrom": first.strftime("%d/%b/%Y"), "Dateto": last.strftime("%d/%b/%Y"),
                                               "SeriesCodes": "IUDSOIA", "CSVF": "TN", "UsingCodes": "Y", "VPD": "Y", "VFD": "N"})
        if not text.lstrip().upper().startswith("DATE"):
            raise ValueError(f"Bank of England IADB did not return CSV (first bytes: {text.strip()[:80]!r})")
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r.get("IUDSOIA") not in (None, "")]
        return pd.DataFrame({"rate": [float(r["IUDSOIA"]) for r in rows]}, index=to_utc_index(pd.to_datetime([r["DATE"] for r in rows], format="%d %b %Y")))

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable(f"{self.id}: {symbol} is a reference rate published once a day; it has no bid or ask and cannot be paper-traded")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            settlement="none (reference rate)",
            notes="ZERO TRADING COST ON PURPOSE, and only because this is a NON-TRADABLE REFERENCE SERIES: a fixing published by a central bank "
                  "has no commission, spread or slippage because it cannot be bought or sold. Results computed with this model are measurements "
                  "of realised overnight carry, not net returns of a strategy. To price a real position use the instrument that settles against "
                  f"the fixing ({instrument.meta.get('trades_against', 'rate futures or swaps')}) and that venue's cost model (for CME SOFR futures: "
                  "the exchange fee per contract plus the quoted half-tick), which this adapter does not provide.",
            sources=("https://www.newyorkfed.org/markets/reference-rates/additional-information-about-reference-rates", _DOCS["ecb"], _DOCS["boe"],
                     "https://www.cmegroup.com/markets/interest-rates/stirs/three-month-sofr.html"))
