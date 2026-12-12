"""Historical release dates of major US economic reports, and per-bar flags built from them.

All five reports are published at 08:30 New York time, before the stock market opens at 09:30. So the release day is
the first session that can trade on the news, and the whole New York date of a release is marked (an intraday bar at
03:00 New York is flagged too, although the number comes out five and a half hours later: the flags are schedule facts,
not a claim that the value was known at that bar).

Reports (names accepted by `release_dates`):
  jobs_report    Employment Situation (nonfarm payrolls), BLS, usually the first Friday
  cpi            Consumer Price Index, BLS
  gdp_advance    first estimate of quarterly GDP ("advance"), BEA; the first estimate for 2025Q3 (2025-12-23, delayed by the shutdown) is included
  pce            Personal Income and Outlays (PCE spending and the PCE price index), BEA
  retail_sales   Advance Monthly Retail and Food Services Sales, Census Bureau

Data: `_macro_release_dates.py`, generated from ALFRED (keyless) on its `GENERATED_ON` date; its header says how. The list covers
2002-01-01 to the generation day. Releases scheduled after that day are out of scope, so flags and distances for bars after
that day are NaN rather than a false 0.0, and so are bars before 2002.

`release_flags(index)` columns, per report R in (jobs_report, cpi, gdp_advance, pce, retail_sales):
  R_day                      1.0 on the New York date of a release, else 0.0
  trading_days_to_R          US trading days from the bar's New York date to the next release (0 on the day itself; for a
                             release on a market holiday, such as a Good Friday jobs report, the first session after it counts as
                             the release session). On a weekend bar, the number of sessions until then, so the Saturday before a
                             Monday release is 1.

Lookahead: a release date is a published schedule, normally announced a year ahead, so the distance to the next release can be
known in advance. The exceptions are delays nobody scheduled (the 2013-10, 2019-01 and 2025 government shutdowns, the 2020-03 and
2020-04 postponements): the list holds the dates the reports actually came out, so the distance counted before such a delay
used a date that was only known afterwards. This is a few dates in twenty-five years; do not trade it as a surprise.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from mqlab.calendar_features import NEW_YORK, trading_days
from mqlab.sources import _macro_release_dates as data

NAMES = tuple(data.RELEASE_DATES)
FIRST_COVERED = date(2002, 1, 1)
LAST_COVERED = date.fromisoformat(data.GENERATED_ON)


def release_dates(name: str) -> list[date]:
    """Sorted dates (New York calendar dates, 08:30 New York) on which report `name` was first published, 2002 to the generation day."""
    if name not in data.RELEASE_DATES:
        raise KeyError(f"unknown report {name!r}; choose from {', '.join(NAMES)}")
    return [date.fromisoformat(d) for d in data.RELEASE_DATES[name]]


def _new_york_dates(index: pd.DatetimeIndex, daily: bool | None) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("index must be a timezone-aware (UTC) DatetimeIndex")
    utc = index.tz_convert("UTC")
    if daily is None:                                   # daily bars are stamped 00:00 UTC of their trading date
        daily = bool(len(utc)) and bool((utc == utc.normalize()).all())
    if daily:
        return pd.DatetimeIndex(utc.tz_localize(None).normalize())
    return pd.DatetimeIndex(utc.tz_convert(NEW_YORK).tz_localize(None).normalize())


def release_flags(index: pd.DatetimeIndex, names: tuple[str, ...] | None = None, daily: bool | None = None) -> pd.DataFrame:
    """Flags and distances for each bar of `index` (UTC), as described in the module docstring. Bars stamped exactly 00:00 UTC
    throughout are read as daily bars of that date; anything else is converted to its New York date (override with `daily`)."""
    names = tuple(names) if names is not None else NAMES
    for n in names:
        release_dates(n)                                # validates the names
    dates = _new_york_dates(index, daily)
    columns = [c for n in names for c in (f"{n}_day", f"trading_days_to_{n}")]
    out = pd.DataFrame(np.nan, index=index, columns=columns)
    if len(index) == 0:
        return out
    covered = (dates >= pd.Timestamp(FIRST_COVERED)) & (dates <= pd.Timestamp(LAST_COVERED))
    if not covered.any():
        return out
    lo, hi = dates[covered].min(), dates[covered].max()
    sessions = trading_days(lo - pd.Timedelta(days=10), max(hi, pd.Timestamp(LAST_COVERED)) + pd.Timedelta(days=10))
    session_values = sessions.to_numpy()
    after = np.searchsorted(session_values, dates.to_numpy(), side="right")             # first session strictly after each bar's date
    for n in names:
        releases = pd.DatetimeIndex([pd.Timestamp(d) for d in release_dates(n)])
        out[f"{n}_day"] = np.where(covered, dates.isin(releases).astype(float), np.nan)
        nxt = np.searchsorted(releases.to_numpy(), dates.to_numpy(), side="left")           # first release on or after each date
        known = covered & (nxt < len(releases))
        target = releases.to_numpy()[np.minimum(nxt, len(releases) - 1)]
        target_session = np.searchsorted(session_values, target, side="left")       # the session that trades on the release
        out[f"trading_days_to_{n}"] = np.where(known, target_session - after + 1, np.nan).astype(float)
    return out
