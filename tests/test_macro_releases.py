"""Release dates of the employment report, CPI, advance GDP, PCE and retail sales: the generated data, and the per-bar flags.
Offline tests use the stored dates and hand-made indexes; the live test re-reads ALFRED's own release-date table."""
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab.sources import _macro_release_dates as data
from mqlab.sources import macro_releases as mr


def utc(*stamps):
    return pd.DatetimeIndex([pd.Timestamp(s, tz="UTC") for s in stamps])


def test_known_release_dates_are_in_the_data():
    jobs, cpi, gdp, retail = (set(mr.release_dates(n)) for n in ("jobs_report", "cpi", "gdp_advance", "retail_sales"))
    assert date(2013, 10, 22) in jobs and date(2013, 10, 4) not in jobs          # the October 2013 shutdown delayed the September report
    assert {date(2020, 3, 6), date(2025, 11, 20), date(2025, 12, 16), date(2009, 10, 2)} <= jobs
    assert {date(2022, 6, 10), date(2022, 7, 13), date(2025, 10, 24)} <= cpi      # 8.6% and 9.1% prints; September 2025 CPI after the shutdown (no October 2025 CPI)
    assert {date(2020, 7, 30), date(2020, 4, 29), date(2025, 12, 23)} <= gdp
    assert date(2020, 4, 15) in retail


def test_the_lists_are_sorted_unique_weekdays_and_span_2002_to_now():
    assert set(mr.NAMES) == {"jobs_report", "cpi", "gdp_advance", "pce", "retail_sales"}
    for name in mr.NAMES:
        days = mr.release_dates(name)
        assert days == sorted(set(days)) and all(d.weekday() < 5 for d in days)
        assert date(2002, 1, 1) <= days[0] <= date(2002, 2, 15) and days[-1] <= mr.LAST_COVERED and days[-1] >= date(2026, 10, 1)
    assert 295 <= len(mr.release_dates("jobs_report")) <= 302 and 295 <= len(mr.release_dates("cpi")) <= 302
    assert 95 <= len(mr.release_dates("gdp_advance")) <= 102       # one first estimate a quarter, 2001Q4 to 2026Q3
    # No two employment reports within three weeks of each other: a revision-only vintage would show up as a close pair.
    jobs = mr.release_dates("jobs_report")
    assert min((b - a).days for a, b in zip(jobs, jobs[1:])) >= 14


def test_the_generated_file_says_how_it_was_made():
    text = Path(data.__file__).read_text(encoding="utf-8")
    assert "GENERATED" in text.split('"""')[1] and "ALFRED" in text.split('"""')[1] and re.fullmatch(r"\d{4}-\d\d-\d\d", data.GENERATED_ON)


def test_unknown_report_and_naive_index_are_refused():
    with pytest.raises(KeyError):
        mr.release_dates("ism")
    with pytest.raises(ValueError):
        mr.release_flags(pd.DatetimeIndex(["2013-10-22"]))


def test_daily_flags_land_on_the_release_date_and_nothing_before():
    index = utc("2013-10-21", "2013-10-22", "2013-10-23")
    f = mr.release_flags(index)
    assert f["jobs_report_day"].tolist() == [0.0, 1.0, 0.0]
    assert f["trading_days_to_jobs_report"].iloc[:2].tolist() == [1.0, 0.0]
    assert f["trading_days_to_jobs_report"].iloc[2] == 12.0                       # 2013-11-08 is twelve sessions after 2013-10-23 (the 29th ... 8th)
    assert f.loc[index[0], "jobs_report_day"] == 0.0                              # nothing is marked before the date of publication


def test_intraday_bars_use_the_new_york_date_not_the_utc_date():
    # 2013-10-22 is EDT (UTC-4). 03:00 UTC on the 22nd is 23:00 on the 21st; 02:00 UTC on the 23rd is 22:00 on the 22nd.
    index = utc("2013-10-22 03:00", "2013-10-22 13:00", "2013-10-23 02:00", "2013-10-23 05:00")
    f = mr.release_flags(index)
    assert f["jobs_report_day"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert f["trading_days_to_jobs_report"].iloc[:3].tolist() == [1.0, 0.0, 0.0]


def test_winter_time_shifts_the_new_york_date_the_other_way():
    # 2020-03-06 08:30 EST = 13:30 UTC. 04:59 UTC on 2020-03-07 is 23:59 on the 6th (still the release date); 05:00 UTC is midnight of the 7th.
    f = mr.release_flags(utc("2020-03-06 13:30", "2020-03-07 04:59", "2020-03-07 05:00"))
    assert f["jobs_report_day"].tolist() == [1.0, 1.0, 0.0]


def test_distance_counts_sessions_on_weekends_and_holiday_releases():
    f = mr.release_flags(utc("2013-10-19", "2013-10-21"), daily=True)             # Saturday, Monday; the report came out Tuesday the 22nd
    assert f["trading_days_to_jobs_report"].tolist() == [2.0, 1.0]
    # The 2021-04-02 employment report came out on Good Friday, when the exchange was closed: Monday 04-05 is the session that trades on it.
    g = mr.release_flags(utc("2021-04-01", "2021-04-02"), daily=True)
    assert g["jobs_report_day"].tolist() == [0.0, 1.0] and g["trading_days_to_jobs_report"].tolist() == [1.0, 1.0]


def test_outside_the_covered_span_is_nan_not_zero():
    f = mr.release_flags(utc("2001-12-31", "2002-01-04", "2027-06-01"))
    assert np.isnan(f["cpi_day"].iloc[0]) and np.isnan(f["cpi_day"].iloc[2]) and np.isnan(f["trading_days_to_cpi"].iloc[2])
    assert f["jobs_report_day"].iloc[1] == 1.0                                    # 2002-01-04, the December 2001 report
    last = mr.release_dates("jobs_report")[-1]
    after = mr.release_flags(utc(pd.Timestamp(last) + pd.Timedelta(days=1)), daily=True)
    assert np.isnan(after["trading_days_to_jobs_report"].iloc[0])                 # the next report is beyond what the list knows


def test_columns_and_names_subset():
    f = mr.release_flags(utc("2022-06-10"), names=("cpi",))
    assert list(f.columns) == ["cpi_day", "trading_days_to_cpi"] and f["cpi_day"].iloc[0] == 1.0
    assert list(mr.release_flags(utc("2022-06-10")).columns) == [c for n in mr.NAMES for c in (f"{n}_day", f"trading_days_to_{n}")]


@pytest.mark.live
def test_dates_match_alfreds_release_table():
    from mqlab.http import http
    for name, rid in (("jobs_report", 50), ("cpi", 10), ("gdp_advance", 53), ("pce", 54), ("retail_sales", 9)):
        text = http.get_text(f"https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt")
        listed = {date.fromisoformat(d) for d in re.findall(r"^(\d{4}-\d\d-\d\d)$", text[text.index("Release Dates:\n"):], flags=re.M)}
        ours = set(mr.release_dates(name))
        assert ours <= listed, sorted(ours - listed)                                # ours is the subset that were first publications
        assert len(ours) >= 0.8 * len([d for d in listed if d.year >= 2002 and d <= mr.LAST_COVERED]) or name == "gdp_advance"
