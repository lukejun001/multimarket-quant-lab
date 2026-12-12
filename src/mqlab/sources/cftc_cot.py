"""CFTC Commitments of Traders positioning, lagged to the time it was public (keyless Socrata API, publicreporting.cftc.gov).

Three futures-only reports are used, all weekly, dated Tuesday (the as-of day of the positions):
  legacy          6dca-aqww  open interest, non-commercial and commercial long/short (history from 1986-1995 on)
  TFF             gpe5-46if  Traders in Financial Futures: leveraged funds and asset managers (from 2006-06)
  disaggregated   72hh-3qpy  commodities: managed money (from 2006-06)
(The ids `jun7-fc8e` / `yw9f-hn96` / `kh3c-gbw2` are the futures-AND-options "Combined" versions; not used.)

CONTRACT MAP. CFTC contract market codes are stable across renames of the contract (market names changed in 2000, 2004 and
Feb 2022, the code did not), so one code gives one continuous history. The CME also publishes "S&P 500 Consolidated" (13874+)
and "NASDAQ-100 Consolidated" (20974+), which add the big contract to the E-mini; they only start in 2010-06, so the E-mini
codes 13874A and 209742 (E-mini only, from 1997 / 1999) are used: they are the contracts the Yahoo ES=F / NQ=F series track.
FX futures are quoted in USD per foreign unit. Yahoo's JPY=X, CAD=X and CHF=X are foreign units per USD, so for those three the
position shares are multiplied by -1 (net long yen futures = net short USDJPY). Open interest is never flipped.

LAG RULE (why nothing here can look ahead). A report dated Tuesday D is published Friday D+3 at 15:30 New York. The publication
date is not in the data, so it is derived conservatively (`release_date`):
  1. start at D + 3 calendar days;
  2. add one day for every US federal holiday (plus the two national days of mourning, 2018-12-05 and 2025-01-09) that falls on
     a weekday in (D-1, D+3], i.e. the Monday before the report date too, which the real calendar does not always delay;
  3. if the date is a weekend or holiday, move to the next business day;
  4. a report is usable only on rows strictly AFTER that date (row stamped 00:00 UTC of day X sees it when X >= release + 1 day),
     and never before the Monday after D (D + 6 days);
  5. US government shutdowns (1995-11, 1995-12/1996-01, 2013-10, 2018-12/2019-01, 2025-10/11): CFTC stopped publishing and
     released a backlog afterwards, on dates this module does not know. Every report dated inside a shutdown is made usable no
     earlier than 90 days after the shutdown ended, and availability is forced to be non-decreasing in report date (cummax),
     so the reports after the shutdown also wait for the backlog and a rolling percentile never uses a report that was not
     yet public. When in doubt, later: this loses roughly three months of signal after each shutdown.
In a normal week this gives Friday publication, Monday first use: a Tuesday report is NaN (or the previous report) through the
weekend and first appears on Monday's row, 3 days after the Friday 15:30 release. The Friday release is never earlier than the
real one, so it cannot be used before it is public.

The percentile columns rank the current report's non-commercial share among the last 52 (156) reports INCLUDING itself, using
only reports dated up to it (all of which are public by the time it is). They need the full window, so they start a year (three
years) after the first report. History is always downloaded in full (from 1986) so the windows are warm on any index.

CACHE. One parquet per (report, contract code) with only the columns kept, under data/cache/cftc_cot/ via mqlab.cache.
A second call makes no request; a cached file is re-downloaded only when the index reaches past the newest cached report
(+ 14 days) and the file is more than a day old.
"""
from __future__ import annotations

import calendar
import time
from datetime import date, timedelta
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from mqlab import cache
from mqlab.http import Http

BASE = "https://publicreporting.cftc.gov/resource"
REPORTS = {                     # name -> (resource id, {kept column: API field})
    "legacy": ("6dca-aqww", {"oi": "open_interest_all", "nc_long": "noncomm_positions_long_all", "nc_short": "noncomm_positions_short_all",
                             "c_long": "comm_positions_long_all", "c_short": "comm_positions_short_all"}),
    "tff": ("gpe5-46if", {"oi": "open_interest_all", "lev_long": "lev_money_positions_long", "lev_short": "lev_money_positions_short",
                          "am_long": "asset_mgr_positions_long", "am_short": "asset_mgr_positions_short"}),
    "disagg": ("72hh-3qpy", {"oi": "open_interest_all", "mm_long": "m_money_positions_long_all", "mm_short": "m_money_positions_short_all"}),
}
# instrument -> (contract market code, sign, second report). sign -1: the Yahoo pair is quoted foreign-per-USD, the future USD-per-foreign.
CONTRACTS: dict[str, tuple[str, int, str | None]] = {
    "yahoo:ES=F": ("13874A", 1, "tff"),         # E-MINI S&P 500 (legacy from 1997-09)
    "yahoo:NQ=F": ("209742", 1, "tff"),         # NASDAQ MINI (E-mini Nasdaq-100; legacy from 1999-06)
    "yahoo:ZN=F": ("043602", 1, "tff"),         # UST 10Y NOTE (legacy from 1986)
    "yahoo:GC=F": ("088691", 1, "disagg"),      # GOLD, COMEX
    "yahoo:CL=F": ("067651", 1, "disagg"),      # WTI-PHYSICAL, NYMEX
    "yahoo:SI=F": ("084691", 1, "disagg"),      # SILVER, COMEX
    "yahoo:HG=F": ("085692", 1, "disagg"),      # COPPER, COMEX
    "yahoo:ZC=F": ("002602", 1, "disagg"),      # CORN, CBOT
    "yahoo:EURUSD=X": ("099741", 1, "tff"),     # EURO FX
    "yahoo:GBPUSD=X": ("096742", 1, "tff"),     # BRITISH POUND
    "yahoo:AUDUSD=X": ("232741", 1, "tff"),     # AUSTRALIAN DOLLAR
    "yahoo:NZDUSD=X": ("112741", 1, "tff"),     # NZ DOLLAR
    "yahoo:JPY=X": ("097741", -1, "tff"),       # JAPANESE YEN, USDJPY: sign flipped
    "yahoo:CAD=X": ("090741", -1, "tff"),       # CANADIAN DOLLAR, USDCAD: sign flipped
    "yahoo:CHF=X": ("092741", -1, "tff"),       # SWISS FRANC, USDCHF: sign flipped
}
FIELDS = ("open_interest", "noncomm_net_share", "comm_net_share", "noncomm_pct_52w", "noncomm_pct_156w",
          "lev_money_net_share", "asset_mgr_net_share", "managed_money_net_share")

# ---- publication time -------------------------------------------------------------------------------------------------
_EXTRA_HOLIDAYS = {date(2018, 12, 5), date(2025, 1, 9)}          # national days of mourning (Bush, Carter)
SHUTDOWNS = [(date(1995, 11, 14), date(1995, 11, 19)), (date(1995, 12, 16), date(1996, 1, 6)), (date(2013, 10, 1), date(2013, 10, 17)),
             (date(2018, 12, 22), date(2019, 1, 25)), (date(2025, 10, 1), date(2025, 11, 12))]
SHUTDOWN_BACKLOG_DAYS = 90
_holidays: set[date] | None = None


def _holiday_set() -> set[date]:
    global _holidays
    if _holidays is None:
        found = {d.date() for d in USFederalHolidayCalendar().holidays("1985-01-01", "2040-12-31")}
        for year in range(2021, 2041):                           # Juneteenth, in case this pandas does not know it (observed on the nearest weekday)
            d = date(year, 6, 19)
            found |= {d, d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d}
        _holidays = found | _EXTRA_HOLIDAYS
    return _holidays


def _next_business_day(d: date) -> date:
    while d.weekday() >= 5 or d in _holiday_set():
        d += timedelta(days=1)
    return d


def release_date(report_date: Any) -> date:
    """Conservative publication date of the report dated `report_date` (see the module docstring)."""
    d = pd.Timestamp(report_date).date()
    holidays = _holiday_set()
    delay = sum(1 for k in range(-1, 4) if (d + timedelta(days=k)).weekday() < 5 and (d + timedelta(days=k)) in holidays)
    return _next_business_day(d + timedelta(days=3 + delay))


def available_from(report_dates: Sequence[Any]) -> pd.DatetimeIndex:
    """First UTC row stamp (00:00 of a day) at which each report may be used: non-decreasing in report date."""
    out = []
    for raw in report_dates:
        d = pd.Timestamp(raw).date()
        first = max(release_date(d) + timedelta(days=1), d + timedelta(days=6))
        for start, end in SHUTDOWNS:
            if start <= d <= end:
                first = max(first, end + timedelta(days=SHUTDOWN_BACKLOG_DAYS))
        out.append(pd.Timestamp(first, tz="UTC"))
    if not out:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.DatetimeIndex(pd.Series(out).cummax())


# ---- download and cache -----------------------------------------------------------------------------------------------
_client = Http(min_interval_s=0.5)
_client.session.headers["User-Agent"] = "research-client"
REQUESTS = {"count": 0}


def _download(report: str, code: str) -> list[dict[str, Any]]:
    """Every report row of one contract, oldest first, with only the fields kept (one request per 50000 rows)."""
    resource, fields = REPORTS[report]
    select = ",".join(["report_date_as_yyyy_mm_dd", *fields.values()])
    rows: list[dict[str, Any]] = []
    while True:
        params = {"$select": select, "$where": f"cftc_contract_market_code='{code}'", "$order": "report_date_as_yyyy_mm_dd",
                  "$limit": 50000, "$offset": len(rows)}
        REQUESTS["count"] += 1
        page = _client.get_json(f"{BASE}/{resource}.json", params=params)
        rows += page
        if len(page) < 50000:
            return rows


def parse_rows(report: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """API rows -> frame indexed by UTC report date, columns as in REPORTS (floats), duplicates dropped, sorted."""
    fields = REPORTS[report][1]
    if not rows:
        return pd.DataFrame(columns=list(fields), index=pd.DatetimeIndex([], tz="UTC", name="report_date"), dtype=float)
    frame = pd.DataFrame(rows)
    index = pd.DatetimeIndex(pd.to_datetime(frame["report_date_as_yyyy_mm_dd"]).dt.normalize(), name="report_date").tz_localize("UTC")
    out = pd.DataFrame({k: pd.to_numeric(frame.get(v), errors="coerce") for k, v in fields.items()}).astype(float)
    out.index = index
    return out[~out.index.duplicated(keep="last")].sort_index()


def load_report(report: str, code: str, need_until: pd.Timestamp | None = None, refresh: bool = False) -> pd.DataFrame:
    path = cache.cache_path("cftc_cot", report, code, "1w", None, None)
    stale = False
    if not refresh and need_until is not None:
        cached, record = cache.read(path), cache.manifest(path)
        if cached is not None and record is not None and len(cached):
            age_s = time.time() - calendar.timegm(time.strptime(record["fetched_at"], "%Y-%m-%dT%H:%M:%SZ"))
            stale = need_until > cached.index[-1] + pd.Timedelta(days=14) and age_s > 86400
    frame, _ = cache.get_or_fetch(path, lambda: parse_rows(report, _download(report, code)),
                                  {"source": "cftc", "resource": REPORTS[report][0], "contract_code": code, "report": report}, refresh=refresh or stale)
    return frame


# ---- features ---------------------------------------------------------------------------------------------------------
def _share(long: pd.Series, short: pd.Series, oi: pd.Series, sign: int) -> pd.Series:
    return sign * (long - short) / oi.where(oi > 0)


def trailing_percentile(series: pd.Series, window: int) -> pd.Series:
    """Share of the last `window` values (current one included) that are <= the current value; NaN until the window is full."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for i in range(window - 1, len(values)):
        w = values[i - window + 1:i + 1]
        if not np.isnan(w).any():
            out[i] = float((w <= values[i]).mean())
    return pd.Series(out, index=series.index)


def report_features(report: str, frame: pd.DataFrame, sign: int = 1) -> pd.DataFrame:
    """Per-report features, indexed by report date (not yet lagged)."""
    out = pd.DataFrame(index=frame.index)
    out["open_interest"] = frame["oi"]
    if report == "legacy":
        out["noncomm_net_share"] = _share(frame["nc_long"], frame["nc_short"], frame["oi"], sign)
        out["comm_net_share"] = _share(frame["c_long"], frame["c_short"], frame["oi"], sign)
        out["noncomm_pct_52w"] = trailing_percentile(out["noncomm_net_share"], 52)
        out["noncomm_pct_156w"] = trailing_percentile(out["noncomm_net_share"], 156)
    elif report == "tff":
        out = out.drop(columns="open_interest")
        out["lev_money_net_share"] = _share(frame["lev_long"], frame["lev_short"], frame["oi"], sign)
        out["asset_mgr_net_share"] = _share(frame["am_long"], frame["am_short"], frame["oi"], sign)
    else:
        out = out.drop(columns="open_interest")
        out["managed_money_net_share"] = _share(frame["mm_long"], frame["mm_short"], frame["oi"], sign)
    return out


def _lag_to_index(features: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry each report forward from its first usable row; before the first usable row the value is NaN."""
    if features.empty:
        return pd.DataFrame(np.nan, index=index, columns=features.columns)
    stamped = features.copy()
    stamped.index = available_from(features.index)
    stamped = stamped[~stamped.index.duplicated(keep="last")]
    return stamped.reindex(stamped.index.union(index)).ffill().reindex(index)


def positioning(instruments: Sequence[str], index: pd.DatetimeIndex, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """One frame per field in FIELDS, on `index` (UTC daily), one column per instrument; NaN where unmapped or not reported."""
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    need_until = index.max() if len(index) else None
    frames = {f: pd.DataFrame(np.nan, index=index, columns=list(instruments)) for f in FIELDS}
    for instrument in instruments:
        if instrument not in CONTRACTS:
            continue
        code, sign, second = CONTRACTS[instrument]
        for report in ("legacy", second):
            lagged = _lag_to_index(report_features(report, load_report(report, code, need_until, refresh), sign), index)
            for field in lagged.columns:
                frames[field][instrument] = lagged[field]
    for f in frames.values():
        f.index.name = index.name
    return frames
