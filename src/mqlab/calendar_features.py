"""What the calendar says about each bar: where it sits in the US trading session, and which scheduled events fall on
its day. Offered to generated signals as `features["calendar"]`.

Everything here is known before the bar closes, because it is a schedule and not an outcome: exchange hours and
holidays are published years ahead, option expiry is the third Friday, and the Federal Reserve publishes its meeting
dates more than a year in advance. So no column needs a publication lag, and none can leak the future.

Columns (one row per bar, on the price index):
  us_session              1 while the bar overlaps the regular US stock session (09:30-16:00 New York, 13:00 on half days)
  minutes_since_open      minutes from the open to this bar's close; NaN outside the session and on daily bars
  minutes_to_close        minutes from this bar's close to the session close (0 on the last bar); NaN likewise
  session_first_bar       1 on the bar that contains the 09:30 open
  session_last_bar        1 on the bar that contains the close (16:00, or 13:00 on half days)
  day_of_week             0 = Monday ... 6 = Sunday, of the bar's New York date
  trading_day_of_month    1 on the first US trading day of the month
  trading_days_to_month_end   0 on the last US trading day of the month
  quarter_end             1 on the last US trading day of March, June, September and December
  opex_day                1 on monthly option expiry (third Friday, or the trading day before if that is a holiday)
  opex_week               1 from the Monday of expiry week through expiry
  triple_witching         1 on the quarterly expiry (March, June, September, December)
  half_day                1 on a session that closes at 13:00
  fomc_day                1 on the day a SCHEDULED Federal Reserve meeting ends (statement at 14:00 New York)
  fomc_statement_out      1 on bars of that day that start at or after 14:00 New York
  trading_days_to_fomc    US trading days until the next scheduled statement day (0 on the day); NaN past the published calendar
                          (and, like fomc_day and fomc_statement_out, NaN before the first year of the stored calendar, 2016)
  jobs_report_day, cpi_day, pce_day, retail_sales_day, gdp_advance_day
                          1 on the New York date of a release of the employment report, CPI, personal income and outlays
                          (PCE), retail sales or the advance GDP estimate, all published at 08:30 New York, before the open
  trading_days_to_jobs_report, trading_days_to_cpi
                          US trading days until the next employment report / CPI (0 on the release session)
  The release columns come from `mqlab.sources.macro_releases` (actual release dates, 2002 to the day its list was
  generated); they are NaN outside that span. A few releases were delayed by shutdowns, so the distance counted before
  such a delay used a date nobody knew then (see that module).

Company earnings dates are per instrument: `mqlab.instrument_inputs`.

Sources: NYSE holiday and early-closing rules (https://www.nyse.com/markets/hours-calendars), coded as rules plus the
two unscheduled closures since 2016; Federal Reserve meeting calendars
(https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm and the yearly historical pages), fetched and kept
in data/reference/fomc_meetings.json.
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                    USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

from mqlab.paths import data_dir

NEW_YORK = "America/New_York"
FED_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_HISTORICAL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
#: Days the exchange closed that no rule predicts (national days of mourning).
UNSCHEDULED_CLOSURES = ("2018-12-05", "2025-01-09")
COLUMNS = ("us_session", "minutes_since_open", "minutes_to_close", "session_first_bar", "session_last_bar", "day_of_week", "trading_day_of_month", "trading_days_to_month_end", "quarter_end",
           "opex_day", "opex_week", "triple_witching", "half_day", "fomc_day", "fomc_statement_out", "trading_days_to_fomc",
           "jobs_report_day", "cpi_day", "pce_day", "retail_sales_day", "gdp_advance_day", "trading_days_to_jobs_report", "trading_days_to_cpi")
#: The macro release columns, from `mqlab.sources.macro_releases.release_flags`.
RELEASE_COLUMNS = COLUMNS[COLUMNS.index("jobs_report_day"):]
_MONTHS = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})


class _NYSE(AbstractHolidayCalendar):
    # A holiday on a Saturday closes the Friday before and one on a Sunday closes the Monday after, except New Year's
    # Day on a Saturday, when the Friday (31 December) stays open.
    rules = [Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
             USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas Day", month=12, day=25, observance=nearest_workday)]


def trading_days(start: Any, end: Any) -> pd.DatetimeIndex:
    """US stock-exchange trading days from `start` to `end` inclusive (naive dates)."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    holidays = set(_NYSE().holidays(start, end)) | {pd.Timestamp(d) for d in UNSCHEDULED_CLOSURES}
    days = pd.bdate_range(start, end)
    return days[~days.isin(list(holidays))]


def half_days(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The trading days that close at 13:00: the day after Thanksgiving, Christmas Eve, and 3 July (when they trade)."""
    after_thanksgiving = (days.month == 11) & (days.day_of_week == 4) & (days.day >= 23) & (days.day <= 29)
    return days[after_thanksgiving | ((days.month == 12) & (days.day == 24)) | ((days.month == 7) & (days.day == 3))]


def parse_fomc(html: str, year: int | None = None) -> list[dict[str, Any]]:
    """Meetings on one Federal Reserve calendar page: [{"date": last day of the meeting, "scheduled": bool, "label"}].
    `year` is given for a historical page (one year, headings like "Jul/Aug 31-1 Meeting - 2018"); the current page
    carries several years in month/date rows."""
    found = []

    def add(y: int, month_text: str, day_text: str, label: str) -> None:
        days = [int(d) for d in re.findall(r"\d{1,2}", day_text)]
        months = [_MONTHS[m] for m in re.findall(r"[A-Za-z]+", month_text) if m in _MONTHS]
        if not days or not months:
            return
        scheduled = not re.search(r"unscheduled|notation|cancel|conference call", label, re.I)
        found.append({"date": f"{y:04d}-{months[-1]:02d}-{days[-1]:02d}", "scheduled": scheduled, "label": " ".join(label.split())[:80]})

    if year is not None:
        for heading in re.findall(r"<h5[^>]*>([^<]*)</h5>", html):
            m = re.match(r"\s*([A-Za-z/]+)\s+([\d\-]+)\s*(.*?)-\s*(\d{4})\s*$", heading)
            if m and int(m.group(4)) == year:
                add(year, m.group(1), m.group(2), heading)
        return found
    current, month = None, ""
    for token in re.finditer(r"(\d{4}) FOMC Meetings|fomc-meeting__month[^>]*>\s*<strong>([^<]*)</strong>|fomc-meeting__date[^>]*>([^<]*)<", html):
        if token.group(1):
            current = int(token.group(1))
        elif token.group(2) is not None:
            month = token.group(2)
        elif current is not None and month:
            add(current, month, token.group(3), f"{month} {token.group(3)} {current}")
    return found


def fomc_meetings(refresh: bool = False, max_age_days: int = 30) -> list[dict[str, Any]]:
    """Every meeting since 2016 from the Federal Reserve's own pages, kept on disk and re-read monthly (new years and
    the occasional unscheduled meeting appear there). A fetch that fails keeps the stored copy."""
    path = data_dir() / "reference" / "fomc_meetings.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    fresh = stored and pd.Timestamp.now(tz="UTC") - pd.Timestamp(stored["fetched_at"]) < pd.Timedelta(days=max_age_days)
    if stored and fresh and not refresh:
        return stored["meetings"]
    try:
        from mqlab.http import Http
        http = Http(min_interval_s=0.5)
        meetings = parse_fomc(http.get_text(FED_CALENDAR))
        first = min(int(m["date"][:4]) for m in meetings)
        for year in range(2016, first):
            meetings += parse_fomc(http.get_text(FED_HISTORICAL.format(year=year)), year)
        meetings = sorted({m["date"]: m for m in meetings}.values(), key=lambda m: m["date"])
        per_year: dict[str, int] = {}
        for m in meetings:
            if m["scheduled"]:
                per_year[m["date"][:4]] = per_year.get(m["date"][:4], 0) + 1
        this_year = pd.Timestamp.now(tz="UTC").year
        bad = {y: n for y, n in per_year.items() if int(y) <= this_year and n not in (7, 8)}
        if bad or len(per_year) < this_year - 2016 + 1:       # eight scheduled meetings a year; seven in 2020, when March's was cancelled
            raise ValueError(f"parsed an implausible calendar (scheduled meetings per year: {per_year})")
    except Exception:
        if stored:
            return stored["meetings"]
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched_at": pd.Timestamp.now(tz="UTC").isoformat(), "source": FED_CALENDAR, "meetings": meetings}, indent=1), encoding="utf-8")
    return meetings


def calendar_frame(index: pd.DatetimeIndex, interval: str, fomc: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    """The columns described in the module docstring, for bars stamped at their start in UTC. `fomc` (a list from
    `fomc_meetings`) can be passed in; without it the stored calendar is used, and if there is none the three FOMC
    columns are NaN."""
    from mqlab.settings import BAR_SECONDS
    seconds = BAR_SECONDS.get(interval, 86400)
    daily = seconds >= 86400
    out = pd.DataFrame(np.nan, index=index, columns=list(COLUMNS))
    if len(index) == 0:
        return out
    if daily:                                   # a daily bar is stamped 00:00 UTC of its trading date
        dates = pd.DatetimeIndex(index.tz_localize(None).normalize())
        local_start = local_end = None
    else:
        local_start = index.tz_convert(NEW_YORK).tz_localize(None)
        local_end = (index + pd.Timedelta(seconds=seconds)).tz_convert(NEW_YORK).tz_localize(None)
        dates = pd.DatetimeIndex(local_start.normalize())
    days = trading_days(dates.min() - pd.Timedelta(days=40), dates.max() + pd.Timedelta(days=400))
    half = set(half_days(days))
    position = pd.Series(np.arange(len(days)), index=days)
    month = pd.Series(days.to_period("M"), index=days)
    of_month = month.groupby(month).cumcount() + 1
    to_month_end = month.groupby(month).cumcount(ascending=False)
    opex = []
    for period in sorted(set(days.to_period("M"))):
        first = period.start_time
        third_friday = first + pd.Timedelta(days=(4 - first.day_of_week) % 7 + 14)
        earlier = days[days <= third_friday]                      # expiry on a holiday moves to the trading day before
        if len(earlier) and earlier[-1].to_period("M") == period:
            opex.append(earlier[-1])
    opex_idx = pd.DatetimeIndex(opex)
    in_opex_week = np.zeros(len(days), dtype=bool)
    for expiry in opex_idx:
        in_opex_week |= (days >= expiry - pd.Timedelta(days=expiry.day_of_week)) & (days <= expiry)
    is_trading = pd.Series(dates.isin(days), index=index)
    day = pd.DataFrame(index=days)
    day["trading_day_of_month"] = of_month.to_numpy(dtype=float)
    day["trading_days_to_month_end"] = to_month_end.to_numpy(dtype=float)
    day["quarter_end"] = ((to_month_end.to_numpy() == 0) & days.month.isin([3, 6, 9, 12])).astype(float)
    day["opex_day"] = days.isin(opex_idx).astype(float)
    day["opex_week"] = in_opex_week.astype(float)
    day["triple_witching"] = (days.isin(opex_idx) & days.month.isin([3, 6, 9, 12])).astype(float)
    day["half_day"] = days.isin(list(half)).astype(float)
    if fomc is None:
        try:
            fomc = fomc_meetings()
        except Exception:
            fomc = None
    if fomc:
        statement_days = pd.DatetimeIndex(sorted(pd.Timestamp(m["date"]) for m in fomc if m["scheduled"]))
        statement_days = statement_days[statement_days.isin(days)]
        day["fomc_day"] = days.isin(statement_days).astype(float)
        nxt = np.searchsorted(statement_days.values, days.values, side="left")
        ahead = np.full(len(days), np.nan)
        known = nxt < len(statement_days)
        ahead[known] = position.reindex(statement_days[nxt[known]]).to_numpy() - position.to_numpy()[known]
        day["trading_days_to_fomc"] = ahead
    for column in day.columns:
        out[column] = day[column].reindex(dates).to_numpy()
    out.loc[~is_trading.to_numpy(), [c for c in day.columns if c != "trading_days_to_fomc"]] = 0.0
    if fomc:                                    # before the stored calendar's first year nothing is known: NaN, not a false 0 or a
        covered_from = pd.Timestamp(f"{min(m['date'] for m in fomc)[:4]}-01-01")      # distance to the first stored meeting
        before = (dates < covered_from)
        out.loc[before, ["fomc_day", "trading_days_to_fomc"]] = np.nan
    out["day_of_week"] = dates.day_of_week.astype(float)
    _add_releases(out, index, daily)
    if daily:
        out["us_session"] = is_trading.to_numpy().astype(float)
        out["session_first_bar"] = out["session_last_bar"] = out["us_session"]      # a daily bar is the whole session
        if "fomc_day" in day.columns:
            out["fomc_statement_out"] = out["fomc_day"]            # by a daily bar's close the statement is out
        return out
    open_at = dates + pd.Timedelta(hours=9, minutes=30)
    close_at = dates + pd.to_timedelta(np.where(dates.isin(list(half)), 13, 16), unit="h")
    in_session = is_trading.to_numpy() & (local_end > open_at) & (local_start < close_at)
    out["us_session"] = in_session.astype(float)
    out["minutes_since_open"] = np.where(in_session, (local_end - open_at).total_seconds() / 60.0, np.nan)
    out["minutes_to_close"] = np.where(in_session, np.maximum((close_at - local_end).total_seconds() / 60.0, 0.0), np.nan)
    out["session_first_bar"] = (in_session & (local_start <= open_at)).astype(float)
    out["session_last_bar"] = (in_session & (local_end >= close_at)).astype(float)
    if "fomc_day" in day.columns:
        out["fomc_statement_out"] = np.where(out["fomc_day"].isna(), np.nan,
                                             ((out["fomc_day"].to_numpy() == 1.0) & (local_start >= dates + pd.Timedelta(hours=14))).astype(float))
    return out


def _add_releases(out: pd.DataFrame, index: pd.DatetimeIndex, daily: bool) -> None:
    """Fill RELEASE_COLUMNS in place from the stored release dates (a schedule: no lag needed). Left NaN if that fails."""
    try:
        from mqlab.sources.macro_releases import release_flags
        utc = index if index.tz is not None else index.tz_localize("UTC")
        flags = release_flags(utc, names=("jobs_report", "cpi", "pce", "retail_sales", "gdp_advance"), daily=daily)
        for column in RELEASE_COLUMNS:
            out[column] = flags[column].to_numpy(dtype=float)
    except Exception:
        pass
