"""FINRA short-sale data: daily short-sale volume and twice-monthly short interest.

The offline tests feed small hand-made files shaped like the real ones through the module's one network function and
isolate the cache. The `live` tests check facts directly against files downloaded from cdn.finra.org."""
import numpy as np
import pandas as pd
import pytest

from mqlab.sources import finra_short as fs

DAILY_HEADER = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"
INTEREST_HEADER = ('"accountingYearMonthNumber"|"symbolCode"|"issueName"|"issuerServicesGroupExchangeCode"|"marketClassCode"|'
                   '"currentShortPositionQuantity"|"previousShortPositionQuantity"|"stockSplitFlag"|"averageDailyVolumeQuantity"|'
                   '"daysToCoverQuantity"|"revisionFlag"|"changePercent"|"changePreviousNumber"|"settlementDate"')


def daily_text(day, rows):
    """rows: (symbol, short, exempt, total, market)."""
    d = pd.Timestamp(day).strftime("%Y%m%d")
    return "\n".join([DAILY_HEADER] + [f"{d}|{s}|{sv}|{ex}|{tot}|{mk}" for s, sv, ex, tot, mk in rows]) + "\n"


def interest_text(day, rows):
    """rows: (symbol, shares, previous, average daily volume, days to cover)."""
    d = pd.Timestamp(day).strftime("%Y%m%d")
    iso = pd.Timestamp(day).strftime("%Y-%m-%d")
    body = [f'"{d}"|"{s}"|"{s} Inc"|"A"|"NYSE"|"{cur}"|"{prev}"||"{adv}"|"{dtc}"||"0.00"|"0"|"{iso}"' for s, cur, prev, adv, dtc in rows]
    return "\n".join([INTEREST_HEADER] + body) + "\n"


def utc(start, end):
    return fs.trading_days(start, end).tz_localize("UTC")


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Replace the network with a dict url -> text (`served.urls` lists every request) and isolate the cache."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(fs, "DAILY_START", pd.Timestamp("2024-02-01"))
    monkeypatch.setattr(fs, "INTEREST_START", pd.Timestamp("2024-02-29"))
    pages: dict[str, str] = {}
    urls: list[str] = []

    def fetch_text(url):
        urls.append(url)
        return pages.get(url)
    monkeypatch.setattr(fs, "fetch_text", fetch_text)
    api = type("Served", (), {})()
    api.pages, api.urls = pages, urls
    api.history = lambda h: monkeypatch.setattr(fs, "history", lambda: h)
    api.daily = lambda day, rows: pages.__setitem__(fs.DAILY_URL.format(d=pd.Timestamp(day).strftime("%Y%m%d")), daily_text(day, rows))
    api.interest = lambda day, rows: pages.__setitem__(fs.INTEREST_URL.format(d=pd.Timestamp(day).strftime("%Y%m%d")), interest_text(day, rows))
    return api


def serve_ramp(served, ticker="AAA", start="2024-02-01", end="2024-03-15"):
    """One file a trading day; the ticker's short volume is 100 + k out of 1000, k = 0, 1, 2... by file."""
    for k, d in enumerate(fs.trading_days(start, end)):
        served.daily(d, [(ticker, 100 + k, 0, 1000, "B,Q,N")])


# ---- daily short-sale volume ----------------------------------------------------------------------------------

def test_a_daily_file_is_usable_from_the_next_trading_day(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.daily("2024-03-04", [("AAA", 300, 5, 1000, "B,Q,N")])
    served.daily("2024-03-05", [("AAA", 600, 0, 1000, "B,Q,N")])
    index = utc("2024-03-04", "2024-03-08")
    out = fs.short_activity(["AAA@2015"], index)
    r = out["short_volume_ratio"]["AAA@2015"]
    assert np.isnan(r.iloc[0])                      # the 4th: its own file comes out after the close
    assert r.iloc[1] == pytest.approx(0.3)           # the 5th sees the 4th
    assert r.iloc[2] == pytest.approx(0.6)           # the 6th sees the 5th
    assert r.iloc[3] == pytest.approx(0.6)           # no file for the 6th and 7th: the last one is carried a few days only
    assert set(out) == set(fs.KEYS) and all(k.startswith("short_") for k in out)


def test_the_value_is_not_carried_beyond_five_calendar_days(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.daily("2024-03-04", [("AAA", 300, 0, 1000, "Q")])
    r = fs.short_activity(["AAA@2015"], utc("2024-03-04", "2024-03-18"))["short_volume_ratio"]["AAA@2015"]
    assert r.loc["2024-03-08"] == pytest.approx(0.3) and np.isnan(r.loc["2024-03-11"])


def test_twenty_day_average_uses_the_last_twenty_files_before_the_bar(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    serve_ramp(served)
    index = utc("2024-02-01", "2024-03-18")
    out = fs.short_activity(["AAA@2015"], index)
    ratio, avg = out["short_volume_ratio"]["AAA@2015"], out["short_volume_ratio_20d"]["AAA@2015"]
    assert ratio.iloc[10] == pytest.approx((100 + 9) / 1000)
    assert np.isnan(avg.iloc[14]) and not np.isnan(avg.iloc[15])      # 14 files are too few, 15 are enough
    assert avg.iloc[30] == pytest.approx(np.mean([(100 + k) / 1000 for k in range(10, 30)]))   # files 10..29, the bar is 30


def test_facilities_are_summed(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.daily("2024-03-04", [("AAA", 100, 1, 400, "Q"), ("AAA", 300, 0, 600, "N"), ("ZZZ", 1, 0, 1000, "Q")])
    parsed = fs.parse_daily(served.pages[fs.DAILY_URL.format(d="20240304")], {"AAA"})
    assert parsed.to_dict("records") == [{"date": pd.Timestamp("2024-03-04"), "symbol": "AAA", "short": 400.0, "exempt": 1.0, "total": 1000.0}]
    r = fs.short_activity(["AAA@2015"], utc("2024-03-04", "2024-03-06"))["short_volume_ratio"]["AAA@2015"]
    assert r.iloc[1] == pytest.approx(0.4)           # (100 + 300) / (400 + 600), not the mean of 0.25 and 0.5


def test_a_zero_total_is_nan_not_a_division_error(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.daily("2024-03-04", [("AAA", 0, 0, 0, "Q")])
    r = fs.short_activity(["AAA@2015"], utc("2024-03-04", "2024-03-06"))["short_volume_ratio"]["AAA@2015"]
    assert r.isna().all()


# ---- which ticker on which day ---------------------------------------------------------------------------------

def test_a_renamed_company_follows_its_new_ticker_and_never_the_reused_old_one(served):
    served.history({"FB@2015": (("FB", None, "2024-03-05"), ("META", "2024-03-06", None))})
    served.daily("2024-03-04", [("FB", 200, 0, 1000, "Q")])
    served.daily("2024-03-05", [("FB", 300, 0, 1000, "Q")])
    # from the 6th the company is META; FB is an unrelated ETF now (very different numbers)
    served.daily("2024-03-06", [("META", 400, 0, 1000, "Q"), ("FB", 900, 0, 1000, "Q")])
    served.daily("2024-03-07", [("META", 500, 0, 1000, "Q"), ("FB", 950, 0, 1000, "Q")])
    r = fs.short_activity(["FB@2015"], utc("2024-03-04", "2024-03-08"))["short_volume_ratio"]["FB@2015"]
    assert r.iloc[1] == pytest.approx(0.2) and r.iloc[2] == pytest.approx(0.3)      # the 5th and 6th see FB's own 4th and 5th
    assert r.iloc[3] == pytest.approx(0.4) and r.iloc[4] == pytest.approx(0.5)      # the 7th and 8th see META's 6th and 7th


def test_the_old_ticker_row_of_the_other_company_does_not_leak_before_the_switch(served):
    served.history({"FB@2015": (("FB", None, "2024-03-05"), ("META", "2024-03-06", None))})
    served.daily("2024-03-04", [("FB", 200, 0, 1000, "Q"), ("META", 999, 0, 1000, "Q")])     # a META row before the company had it
    r = fs.short_activity(["FB@2015"], utc("2024-03-04", "2024-03-06"))["short_volume_ratio"]["FB@2015"]
    assert r.iloc[1] == pytest.approx(0.2)


def test_class_share_tickers_use_each_files_spelling(served):
    served.history({"BRK.B@2015": (("BRK.B", None, None),)})
    served.daily("2024-03-04", [("BRK/B", 300, 0, 1000, "Q")])
    served.interest("2024-02-29", [("BRKB", 1000, 900, 500, 2.0)])
    out = fs.short_activity(["BRK.B@2015"], utc("2024-03-04", "2024-03-20"))
    assert out["short_volume_ratio"]["BRK.B@2015"].iloc[1] == pytest.approx(0.3)
    assert out["short_interest"]["BRK.B@2015"].iloc[-1] == 1000


DAYS = pd.bdate_range("2022-01-03", "2022-12-30")


def vol(segments):
    """A volume series on DAYS: segments = [(first day, last day or None, volume)]; 0 elsewhere."""
    s = pd.Series(0.0, index=DAYS)
    for a, b, v in segments:
        s[(s.index >= a) & (s.index <= (b or "2100-01-01"))] = v
    return s


def test_derive_history_switches_on_the_day_the_volume_moves_and_never_uses_a_reused_old_ticker():
    # FB: 1,000,000 a day until 2022-06-08, then an unrelated tiny ETF; META: a tiny ETF all year, the company from 06-09
    volumes = {"FB": vol([("2022-01-03", "2022-06-08", 1_000_000), ("2022-06-09", None, 300)]),
               "META": vol([("2022-01-03", "2022-06-08", 500), ("2022-06-09", None, 900_000)])}
    rows = fs.derive_history("FB", ["META", "GHOST"], volumes)
    assert rows == [("FB", None, "2022-06-08"), ("META", "2022-06-09", None)]
    assert fs.derive_history("FB", ["META"], volumes, stop="2022-03-01") == [("FB", None, "2022-03-01")]
    assert fs.derive_history("AAA", [], {"AAA": vol([("2022-01-03", None, 10)])}) == [("AAA", None, None)]


def test_a_second_class_or_preferred_that_trades_alongside_is_not_a_rename():
    volumes = {"BRK.B": vol([("2022-01-03", None, 1_000_000)]), "BRK.A": vol([("2022-01-03", None, 500)]),
               "LATE": vol([("2022-06-01", None, 400)])}               # a preferred listed in June: the common stock goes on
    assert fs.derive_history("BRK.B", ["BRK.A", "LATE"], volumes) == [("BRK.B", None, None)]


def test_a_new_ticker_that_was_already_big_under_another_company_is_not_the_rename():
    # the candidate DOC traded 900,000 a day for another company all year: no handover from a stock that stays as it was
    volumes = {"HCP": vol([("2022-01-03", None, 1_000_000)]), "DOC": vol([("2022-01-03", None, 900_000)])}
    assert fs.derive_history("HCP", ["DOC"], volumes) == [("HCP", None, None)]


def test_derive_history_chains_two_renames():
    volumes = {"HCP": vol([("2022-01-03", "2022-03-03", 1_000_000)]), "PEAK": vol([("2022-03-04", "2022-08-18", 1_100_000)]),
               "DOC": vol([("2022-01-03", "2022-02-01", 800_000), ("2022-08-19", None, 1_200_000)])}   # DOC: another company until Feb
    rows = fs.derive_history("HCP", ["DOC", "PEAK"], volumes)
    assert rows == [("HCP", None, "2022-03-03"), ("PEAK", "2022-03-04", "2022-08-18"), ("DOC", "2022-08-19", None)]


# ---- unmapped, not started, offline ----------------------------------------------------------------------------

def test_unmapped_and_not_yet_started_are_nan(served):
    served.history({"AAA@2015": (("AAA", None, None),), "LATE@2015": (("LATE", "2024-03-06", None),)})
    served.daily("2024-03-04", [("AAA", 300, 0, 1000, "Q"), ("LATE", 500, 0, 1000, "Q")])
    served.daily("2024-03-07", [("LATE", 500, 0, 1000, "Q")])
    index = utc("2024-02-26", "2024-03-06")                  # before any file of the cache starts: all NaN at first
    out = fs.short_activity(["AAA@2015", "NOPE@2015", "LATE@2015", "alpaca:AAA@2015"], index)
    r = out["short_volume_ratio"]
    assert r["NOPE@2015"].isna().all()                       # no ticker history
    assert r["AAA@2015"].loc[:"2024-03-04"].isna().all()     # before the data starts
    assert r["AAA@2015"].loc["2024-03-05"] == pytest.approx(0.3)
    assert r["LATE@2015"].isna().all()                       # its ticker only began on the 6th, whose file is not out until the 7th
    assert r["alpaca:AAA@2015"].equals(r["AAA@2015"])
    assert out["short_interest"].isna().all().all()          # no interest report at all


def test_offline_makes_no_request_and_uses_only_the_cache(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.daily("2024-03-04", [("AAA", 300, 0, 1000, "Q")])
    index = utc("2024-03-04", "2024-03-06")
    assert fs.short_activity(["AAA@2015"], index, offline=True)["short_volume_ratio"].isna().all().all()
    assert served.urls == []
    fs.short_activity(["AAA@2015"], index)
    n = len(served.urls)
    out = fs.short_activity(["AAA@2015"], index, offline=True)
    assert len(served.urls) == n and out["short_volume_ratio"]["AAA@2015"].iloc[1] == pytest.approx(0.3)


def test_a_second_call_makes_no_request_and_a_longer_one_asks_only_for_the_new_days(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    serve_ramp(served)
    fs.short_activity(["AAA@2015"], utc("2024-02-01", "2024-02-29"))
    first = list(served.urls)
    assert fs.DAILY_URL.format(d="20240228") in first and fs.DAILY_URL.format(d="20240229") not in first    # the last bar needs no file of its own day
    served.urls.clear()
    fs.short_activity(["AAA@2015"], utc("2024-02-01", "2024-02-29"))
    assert served.urls == []
    fs.short_activity(["AAA@2015"], utc("2024-02-01", "2024-03-05"))
    days = {u[-12:-4] for u in served.urls if "CNMS" in u}
    assert days == {"20240229", "20240301", "20240304"}


def test_nothing_after_the_last_bar_is_requested(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    fs.short_activity(["AAA@2015"], utc("2024-03-04", "2024-03-05"))
    assert all(u[-12:-4] <= "20240304" for u in served.urls if "CNMS" in u)


# ---- short interest --------------------------------------------------------------------------------------------

def test_publication_follows_finras_schedule_of_seven_business_days():
    assert fs.publication_date("2026-11-13") == pd.Timestamp("2026-11-24")
    assert fs.publication_date("2026-11-30") == pd.Timestamp("2026-12-09")       # Thanksgiving is not in this span
    assert fs.publication_date("2026-12-15") == pd.Timestamp("2026-12-24")
    assert fs.publication_date("2026-12-31") == pd.Timestamp("2027-01-12")       # New Year's Day is skipped
    assert fs.publication_date("2024-12-16") == pd.Timestamp("2024-12-26")       # Christmas Day is skipped (not a FINRA-quoted date)


def test_settlement_dates_are_the_fifteenth_and_the_last_business_day_moved_back():
    got = [d.strftime("%Y%m%d") for d in fs.settlement_dates("2017-12-29", "2018-04-30")]
    assert got == ["20171229", "20180112", "20180131", "20180215", "20180228", "20180315", "20180329", "20180413", "20180430"]


def test_short_interest_is_usable_only_after_the_publication_day_and_the_change_is_from_the_previous_report(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.interest("2024-02-29", [("AAA", 1000, 900, 500, 2.0)])       # published 2024-03-11, usable from the 12th
    served.interest("2024-03-15", [("AAA", 1300, 1000, 500, 2.6)])      # published 2024-03-26, usable from the 27th
    index = utc("2024-03-01", "2024-04-02")
    out = fs.short_activity(["AAA@2015"], index)
    s, dtc, chg = (out[k]["AAA@2015"] for k in ("short_interest", "short_days_to_cover", "short_interest_change"))
    assert s.loc[:"2024-03-11"].isna().all()                      # the publication day itself is not usable
    assert s.loc["2024-03-12"] == 1000 and dtc.loc["2024-03-12"] == 2.0 and np.isnan(chg.loc["2024-03-12"])
    assert s.loc["2024-03-26"] == 1000                            # the second report's publication day: still the old one
    assert s.loc["2024-03-27"] == 1300 and dtc.loc["2024-03-27"] == 2.6 and chg.loc["2024-03-27"] == 300
    assert [u for u in served.urls if "shrt" in u and "20240328" in u] == []      # published 2024-04-09: after the last bar


def test_interest_is_stale_after_forty_days_and_the_sentinel_days_to_cover_is_nan(served):
    served.history({"AAA@2015": (("AAA", None, None),)})
    served.interest("2024-02-29", [("AAA", 1000, 900, 0, 999.99)])
    out = fs.short_activity(["AAA@2015"], utc("2024-03-11", "2024-04-30"))
    s, dtc = out["short_interest"]["AAA@2015"], out["short_days_to_cover"]["AAA@2015"]
    assert s.loc["2024-03-12"] == 1000 and np.isnan(dtc.loc["2024-03-12"])
    assert s.loc["2024-04-19"] == 1000 and np.isnan(s.loc["2024-04-30"])


def test_a_stray_quote_inside_an_issue_name_does_not_break_the_file():
    text = interest_text("2024-02-29", [("AAA", 1000, 900, 500, 2.0), ("BBB", 5, 5, 5, 1.0)])
    text = text.replace('"BBB Inc"', '"BBB 5" Notes"')            # real files have names like this
    got = fs.parse_interest(text, pd.Timestamp("2024-02-29"), {"AAA", "BBB"}).set_index("symbol")
    assert got.loc["AAA", "shares"] == 1000 and got.loc["BBB", "shares"] == 5


def test_interest_follows_the_ticker_as_of_the_settlement_date(served):
    served.history({"FB@2015": (("FB", None, "2024-03-05"), ("META", "2024-03-06", None))})
    served.interest("2024-02-29", [("FB", 1000, 900, 500, 2.0), ("META", 7, 7, 7, 7.0)])
    served.interest("2024-03-15", [("META", 1500, 1000, 500, 3.0), ("FB", 9, 9, 9, 9.0)])
    s = fs.short_activity(["FB@2015"], utc("2024-03-01", "2024-04-02"))
    assert s["short_interest"]["FB@2015"].loc["2024-03-12"] == 1000
    assert s["short_interest"]["FB@2015"].loc["2024-03-27"] == 1500
    assert s["short_interest_change"]["FB@2015"].loc["2024-03-27"] == 500


# ---- live ------------------------------------------------------------------------------------------------------

@pytest.mark.live
def test_live_the_first_daily_file_is_2018_08_01_and_facebooks_row_matches_the_real_file():
    assert fs.fetch_text(fs.DAILY_URL.format(d="20180731")) is None       # FINRA answers 403 for earlier dates
    text = fs.fetch_text(fs.DAILY_URL.format(d="20180801"))
    assert text is not None and text.splitlines()[0] == DAILY_HEADER
    row = fs.parse_daily(text, {"FB", "BRK/B"}).set_index("symbol")
    assert (row.loc["FB", "short"], row.loc["FB", "exempt"], row.loc["FB", "total"]) == (5322266, 9368, 15430612)
    assert row.loc["BRK/B", "total"] == 933857


@pytest.mark.live
def test_live_short_interest_first_report_and_class_share_spelling():
    assert fs.fetch_text(fs.INTEREST_URL.format(d="20171215")) is None
    text = fs.fetch_text(fs.INTEREST_URL.format(d="20171229"))
    assert text is not None and text.splitlines()[0] == INTEREST_HEADER.replace('"', "")
    row = fs.parse_interest(text, pd.Timestamp("2017-12-29"), {"A", "BRKB"}).set_index("symbol")
    assert row.loc["A", "shares"] == 4197300 and row.loc["A", "previous"] == 4257746 and row.loc["A", "days_to_cover"] == 3.40
    assert row.loc["BRKB", "shares"] == 9210097


@pytest.mark.live
def test_live_facebook_becomes_meta_on_the_day_its_volume_moves_to_the_meta_ticker(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(fs, "DAILY_START", pd.Timestamp("2022-06-02"))
    rows = fs.history()["FB@2015"]
    assert rows[0][0] == "FB" and rows[1][0] == "META" and rows[1][1] is not None and rows[1][1].startswith("2022-06")
    switch = pd.Timestamp(rows[1][1])
    before = fs.parse_daily(fs.fetch_text(fs.DAILY_URL.format(d=(switch - fs.BDAY).strftime("%Y%m%d"))), {"FB", "META"}).set_index("symbol")
    fb_after = fs.parse_daily(fs.fetch_text(fs.DAILY_URL.format(d=switch.strftime("%Y%m%d"))), {"FB", "META"}).set_index("symbol")
    # META was a small ETF's ticker for a year before (so "first appearance" would be wrong): the company's volume moves on `switch`
    assert before.loc["FB", "total"] > 5_000_000
    assert "META" not in before.index or before.loc["META", "total"] < 1_000_000
    assert "FB" not in fb_after.index and fb_after.loc["META", "total"] > 5_000_000
    monkeypatch.setattr(fs, "INTEREST_START", pd.Timestamp("2022-05-31"))
    idx = utc(switch - pd.Timedelta(days=3), switch + fs.BDAY)          # the last bar sees the switch day's file
    out = fs.short_activity(["FB@2015"], idx)["short_volume_ratio"]["FB@2015"]
    meta = fb_after.loc["META"]
    assert out.index[-1] == (switch + fs.BDAY).tz_localize("UTC")
    assert out.iloc[-1] == pytest.approx(meta["short"] / meta["total"])
