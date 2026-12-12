"""SEC EDGAR point-in-time data: earnings-release days and fundamentals.

The offline tests feed small hand-made JSON shaped like the real `data.sec.gov` responses through the module's one
network function. The two `live` tests check known facts against the real service."""
import numpy as np
import pandas as pd
import pytest

from mqlab.sources import sec_edgar as se

CIKS = {"AAA@2015": "0000000001", "BBB@2015": "0000000002"}


def utc_days(start, end):
    return pd.bdate_range(start, end, tz="UTC")


def submissions(rows, files=()):
    """rows: (accession, filing date, acceptance UTC, form, items)."""
    cols = list(zip(*rows)) if rows else [(), (), (), (), ()]
    recent = dict(zip(["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"], map(list, cols)))
    return {"cik": "1", "name": "Alpha Inc", "tickers": ["AAA"], "formerNames": [], "filings": {"recent": recent, "files": list(files)}}


def fact(end, val, filed, start=None, accn="x"):
    out = {"end": end, "val": val, "accn": accn, "fy": 2019, "fp": "Q1", "form": "10-Q", "filed": filed}
    if start:
        out["start"] = start
    return out


def company_facts(**tags):
    """tags: "taxonomy/Tag" -> list of fact dicts (USD, or shares for dei)."""
    facts = {}
    for key, items in tags.items():
        taxonomy, tag = key.split("/")
        unit = "shares" if tag in ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding") else "USD"
        facts.setdefault(taxonomy, {})[tag] = {"units": {unit: items}}
    return {"cik": 1, "entityName": "Alpha Inc", "facts": facts}


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Replace the network with a dict url -> JSON (`served.urls` lists every request) and isolate the cache."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(se, "_cik_map", lambda: CIKS)
    pages: dict[str, object] = {}
    urls: list[str] = []

    def get_json(url):
        urls.append(url)
        return pages[url]
    monkeypatch.setattr(se, "get_json", get_json)
    pages_api = type("Served", (), {})()
    pages_api.pages, pages_api.urls = pages, urls
    return pages_api


def serve_filings(served, cik, rows, files=(), extra=None):
    served.pages[se.SUBMISSIONS_URL.format(name=f"CIK{cik}.json")] = submissions(rows, files)
    for name, block in (extra or {}).items():
        served.pages[se.SUBMISSIONS_URL.format(name=name)] = block


# ---- earnings days ------------------------------------------------------------------------------------------

def test_release_before_0930_new_york_counts_for_that_day_and_at_or_after_0930_for_the_next(served):
    index = utc_days("2019-01-28", "2019-02-08")
    serve_filings(served, "0000000001", [
        ("a1", "2019-01-29", "2019-01-29T13:29:59.000Z", "8-K", "2.02,9.01"),        # 08:29:59 EST: before the open, Tuesday 29th
        ("a2", "2019-01-31", "2019-01-31T14:30:00.000Z", "8-K", "2.02"),             # 09:30:00 EST exactly: Friday 1st
        ("a3", "2019-02-04", "2019-02-04T21:30:00.000Z", "8-K", "2.02"),             # 16:30 after the close: Tuesday 5th
    ])
    flags = se.earnings_days(["AAA@2015"], index)["AAA@2015"]
    assert list(flags[flags == 1.0].index.strftime("%Y-%m-%d")) == ["2019-01-29", "2019-02-01", "2019-02-05"]
    assert flags.sum() == 3


def test_daylight_saving_time_is_converted_not_assumed(served):
    index = utc_days("2019-07-22", "2019-07-31")
    serve_filings(served, "0000000001", [
        ("a1", "2019-07-23", "2019-07-23T13:29:00.000Z", "8-K", "2.02"),             # 09:29 EDT: that day
        ("a2", "2019-07-25", "2019-07-25T13:31:00.000Z", "8-K", "2.02"),             # 09:31 EDT: next day (08:31 if EST were assumed)
    ])
    flags = se.earnings_days(["AAA@2015"], index)["AAA@2015"]
    assert list(flags[flags == 1.0].index.strftime("%Y-%m-%d")) == ["2019-07-23", "2019-07-26"]


def test_weekend_or_holiday_acceptance_rolls_to_the_next_bar_and_other_filings_are_ignored(served):
    index = utc_days("2019-01-28", "2019-02-08")
    serve_filings(served, "0000000001", [
        ("a1", "2019-02-02", "2019-02-02T15:00:00.000Z", "8-K", "2.02"),             # Saturday morning: Monday 4th
        ("a2", "2019-02-05", "2019-02-05T12:00:00.000Z", "8-K", "5.02,9.01"),        # an officer change, not earnings
        ("a3", "2019-02-06", "2019-02-06T12:00:00.000Z", "8-K/A", "2.02"),           # an amendment is not a new release
        ("a4", "2019-02-07", "2019-02-07T12:00:00.000Z", "10-Q", ""),
        ("a5", "2019-02-07", "2019-02-07T12:00:00.000Z", "8-K", ""),                 # no item codes: cannot be told apart, not counted
    ])
    flags = se.earnings_days(["AAA@2015"], index)["AAA@2015"]
    assert list(flags[flags == 1.0].index.strftime("%Y-%m-%d")) == ["2019-02-04"]


def test_releases_outside_the_index_do_not_mark_its_edges(served):
    index = utc_days("2019-03-01", "2019-03-08")
    serve_filings(served, "0000000001", [
        ("a1", "2018-01-30", "2018-01-30T12:00:00.000Z", "8-K", "2.02"),             # long before the first bar
        ("a2", "2019-03-08", "2019-03-08T21:00:00.000Z", "8-K", "2.02"),             # reacts after the last bar
    ])
    assert se.earnings_days(["AAA@2015"], index)["AAA@2015"].sum() == 0.0


def test_older_filings_are_followed_but_pages_that_end_before_2016_are_not(served):
    recent = [("a3", "2019-01-29", "2019-01-29T21:00:00.000Z", "8-K", "2.02")]
    files = [{"name": "CIK0000000001-submissions-001.json", "filingFrom": "2012-01-01", "filingTo": "2017-12-31"},
             {"name": "CIK0000000001-submissions-002.json", "filingFrom": "2001-01-01", "filingTo": "2011-12-31"}]
    old = {"accessionNumber": ["a1"], "filingDate": ["2016-04-26"], "acceptanceDateTime": ["2016-04-26T20:30:00.000Z"], "form": ["8-K"], "items": ["2.02"]}
    serve_filings(served, "0000000001", recent, files, {"CIK0000000001-submissions-001.json": old})
    flags = se.earnings_days(["AAA@2015"], utc_days("2016-04-20", "2019-02-01"))["AAA@2015"]
    assert list(flags[flags == 1.0].index.strftime("%Y-%m-%d")) == ["2016-04-27", "2019-01-30"]
    assert not any("002.json" in u for u in served.urls) and any("001.json" in u for u in served.urls)


def test_unmapped_symbols_are_nan_and_mapped_ones_are_not(served):
    index = utc_days("2019-01-28", "2019-02-08")
    serve_filings(served, "0000000001", [("a1", "2019-01-29", "2019-01-29T21:00:00.000Z", "8-K", "2.02")])
    out = se.earnings_days(["AAA@2015", "NOPE@2015"], index)
    assert out["NOPE@2015"].isna().all() and out["AAA@2015"].notna().all()
    assert list(out.columns) == ["AAA@2015", "NOPE@2015"] and out.index.equals(index)
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{"us-gaap/Assets": [fact("2018-12-31", 5.0, "2019-02-01")]})
    funda = se.fundamentals(["AAA@2015", "NOPE@2015"], index, fields=["total_assets"])
    assert funda["total_assets"]["NOPE@2015"].isna().all() and funda["days_since_filing"]["NOPE@2015"].isna().all()
    assert funda["total_assets"]["AAA@2015"].notna().any()


def test_a_successor_registrant_continues_the_same_company(served, monkeypatch):
    monkeypatch.setattr(se, "_successors", lambda: {"AAA@2015": ("0000000009",)})
    serve_filings(served, "0000000001", [("a1", "2019-01-29", "2019-01-29T21:00:00.000Z", "8-K", "2.02")])
    serve_filings(served, "0000000009", [("b1", "2019-02-05", "2019-02-05T12:00:00.000Z", "8-K", "2.02")])
    flags = se.earnings_days(["AAA@2015"], utc_days("2019-01-28", "2019-02-08"))["AAA@2015"]
    assert list(flags[flags == 1.0].index.strftime("%Y-%m-%d")) == ["2019-01-30", "2019-02-05"]


def test_a_second_call_makes_no_request_and_offline_mode_reads_only_the_cache(served):
    index = utc_days("2019-01-28", "2019-02-08")
    serve_filings(served, "0000000001", [("a1", "2019-01-29", "2019-01-29T21:00:00.000Z", "8-K", "2.02")])
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{"us-gaap/Assets": [fact("2018-12-31", 5.0, "2019-02-01")]})
    first = se.earnings_days(["AAA@2015"], index)
    f1 = se.fundamentals(["AAA@2015"], index, fields=["total_assets"])
    made = len(served.urls)
    assert made >= 2
    assert se.earnings_days(["AAA@2015"], index).equals(first)
    assert se.fundamentals(["AAA@2015"], index, fields=["total_assets"])["total_assets"].equals(f1["total_assets"])
    assert len(served.urls) == made
    assert se.earnings_days(["BBB@2015"], index, offline=True)["BBB@2015"].isna().all()      # never fetched, so never guessed
    assert len(served.urls) == made


# ---- fundamentals -------------------------------------------------------------------------------------------

def test_a_value_is_usable_from_the_trading_day_after_its_filing_date(served):
    index = utc_days("2019-05-01", "2019-05-10")                         # Wed 1st .. Fri 10th
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{
        "us-gaap/Assets": [fact("2019-03-31", 100.0, "2019-05-03"), fact("2018-12-31", 90.0, "2019-02-20")]})   # filed on a Friday
    s = se.fundamentals(["AAA@2015"], index, fields=["total_assets"])
    assets, age = s["total_assets"]["AAA@2015"], s["days_since_filing"]["AAA@2015"]
    assert (assets[:"2019-05-03"] == 90.0).all()                         # the filing day itself still shows the old value
    assert assets["2019-05-06"] == 100.0 and (assets["2019-05-06":] == 100.0).all()      # Monday: the next bar
    assert age["2019-05-03"] == 72.0 and age["2019-05-06"] == 3.0 and age["2019-05-10"] == 7.0


def test_the_earliest_filed_value_wins_and_a_later_restatement_is_never_seen(served):
    index = utc_days("2019-01-02", "2019-12-31")
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{
        "us-gaap/Assets": [fact("2018-12-31", 100.0, "2019-02-15", accn="orig"),
                           fact("2018-12-31", 111.0, "2019-11-05", accn="restated"),         # the same period as a comparative
                           fact("2019-06-30", 120.0, "2019-08-01", accn="q2")]})
    assets = se.fundamentals(["AAA@2015"], index, fields=["total_assets"])["total_assets"]["AAA@2015"]
    assert assets["2019-03-01"] == 100.0 and assets["2019-07-01"] == 100.0
    assert assets["2019-08-02"] == 120.0 and assets["2019-11-06"] == 120.0 and assets["2019-12-31"] == 120.0   # never 111


def test_the_earliest_filing_across_fallback_tags_wins_so_a_tag_change_stays_continuous(served):
    index = utc_days("2019-01-02", "2019-12-31")
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{
        "us-gaap/SalesRevenueNet": [fact("2018-12-31", 400.0, "2019-02-20", start="2018-01-01"),
                                    fact("2019-03-31", 90.0, "2019-05-01", start="2019-01-01")],
        "us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax": [fact("2018-12-31", 399.0, "2019-08-01", start="2018-01-01"),
                                                                        fact("2019-06-30", 95.0, "2019-08-01", start="2019-04-01")]})
    s = se.fundamentals(["AAA@2015"], index, fields=["revenue"])
    revenue, period = s["revenue"]["AAA@2015"], s["revenue__period_days"]["AAA@2015"]
    assert revenue["2019-03-01"] == 400.0 and period["2019-03-01"] == 364.0          # the old tag filed first
    assert revenue["2019-05-02"] == 90.0 and 88 <= period["2019-05-02"] <= 91         # a quarter replaces last year's annual figure
    assert revenue["2019-08-02"] == 95.0                                             # the new tag takes over, not 399


def test_year_to_date_figures_are_kept_but_a_shorter_period_for_the_same_end_is_preferred(served):
    index = utc_days("2019-01-02", "2019-12-31")
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{
        "us-gaap/NetCashProvidedByUsedInOperatingActivities": [fact("2019-06-30", 50.0, "2019-08-01", start="2019-01-01"),        # six months: all a 10-Q gives
                                                               fact("2019-03-31", 20.0, "2019-05-01", start="2019-01-01")],
        "us-gaap/NetIncomeLoss": [fact("2019-06-30", 30.0, "2019-08-01", start="2019-01-01"), fact("2019-06-30", 14.0, "2019-08-01", start="2019-04-01")]})
    s = se.fundamentals(["AAA@2015"], index, fields=["operating_cash_flow", "net_income"])
    assert s["operating_cash_flow"]["AAA@2015"]["2019-09-03"] == 50.0 and s["operating_cash_flow__period_days"]["AAA@2015"]["2019-09-03"] == 180.0
    assert s["net_income"]["AAA@2015"]["2019-09-03"] == 14.0


def test_liabilities_are_derived_only_when_never_tagged_and_multi_class_shares_add_up(served):
    index = utc_days("2019-01-02", "2019-12-31")
    served.pages[se.FACTS_URL.format(cik="0000000001")] = company_facts(**{
        "us-gaap/LiabilitiesAndStockholdersEquity": [fact("2018-12-31", 1000.0, "2019-02-15"), fact("2019-03-31", 1100.0, "2019-05-01")],
        "us-gaap/StockholdersEquity": [fact("2018-12-31", 400.0, "2019-02-15"), fact("2019-03-31", 450.0, "2019-05-01")],
        "us-gaap/Liabilities": [fact("2019-03-31", 640.0, "2019-05-01")],               # tagged for this period: no derivation
        "dei/EntityCommonStockSharesOutstanding": [fact("2019-02-10", 7.0, "2019-02-15", accn="k"), fact("2019-02-10", 3.0, "2019-02-15", accn="k"),
                                                   fact("2019-02-10", 3.0, "2019-02-15", accn="k")]})     # two classes (a repeated row is not a third)
    s = se.fundamentals(["AAA@2015"], index, fields=["total_liabilities", "shares_outstanding"])
    assert s["total_liabilities"]["AAA@2015"]["2019-03-01"] == 600.0 and s["total_liabilities"]["AAA@2015"]["2019-06-03"] == 650.0 - 10.0
    assert s["shares_outstanding"]["AAA@2015"]["2019-03-01"] == 10.0
    assert s["shares_outstanding"]["AAA@2015"]["2019-02-15"] != s["shares_outstanding"]["AAA@2015"]["2019-02-15"]     # NaN until after the filing


def test_unknown_field_is_an_error(served):
    with pytest.raises(ValueError):
        se.fundamentals(["AAA@2015"], utc_days("2019-01-02", "2019-01-10"), fields=["ebitda"])


# ---- identity -----------------------------------------------------------------------------------------------

def test_the_user_agent_is_generic_and_carries_no_name_or_email():
    assert se.USER_AGENT == "research-client"
    sent = se._http().session.headers["User-Agent"]
    assert sent == "research-client" and "@" not in sent
    assert not any(part in sent.lower() for part in ("luke", "jun", "gmail", "http"))
    assert se._http().min_interval_s >= 0.25                       # under 4 requests a second


# ---- live ---------------------------------------------------------------------------------------------------

@pytest.mark.live
def test_live_apple_reports_after_the_close_so_the_reaction_day_is_the_next_one(monkeypatch):
    monkeypatch.setattr(se, "_cik_map", lambda: {"AAPL@2015": "0000320193"})
    index = utc_days("2019-01-10", "2019-03-29")                              # (Apple's 2019-01-02 shareholder letter, also item 2.02, is before it)
    flags = se.earnings_days(["AAPL@2015"], index)["AAPL@2015"]
    assert flags["2019-01-30"] == 1.0 and flags["2019-01-29"] == 0.0         # 8-K item 2.02 accepted 2019-01-29 after the close
    assert flags.sum() == 1.0
    long = se.earnings_days(["AAPL@2015"], utc_days("2016-01-04", "2025-12-31"))["AAPL@2015"]
    assert 35 <= long.sum() <= 45                                             # about four a year for ten years


@pytest.mark.live
def test_live_apple_revenue_becomes_known_the_day_after_the_10q_is_filed(monkeypatch):
    monkeypatch.setattr(se, "_cik_map", lambda: {"AAPL@2015": "0000320193"})
    index = utc_days("2020-01-20", "2020-02-14")
    s = se.fundamentals(["AAPL@2015"], index, fields=["revenue", "net_income", "total_assets", "shares_outstanding"])
    revenue = s["revenue"]["AAPL@2015"]
    assert revenue["2020-01-29"] != 91_819_000_000.0                          # quarter to 2019-12-28: 10-Q filed 2020-01-29
    assert revenue["2020-01-30"] == 91_819_000_000.0 and 84 <= s["revenue__period_days"]["AAPL@2015"]["2020-01-30"] <= 98
    assert revenue["2020-01-28"] == 64_040_000_000.0                          # the quarter to 2019-09-28 (filed in the 10-K of 2019-10-31) until then
    assert s["days_since_filing"]["AAPL@2015"]["2020-01-30"] == 1.0
    assert s["shares_outstanding"]["AAPL@2015"]["2020-02-03"] > 4e9
