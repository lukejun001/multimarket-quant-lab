"""SEC insider transactions (Form 4), point in time.

The offline tests build small zip files shaped like SEC's quarterly "Insider Transactions Data Sets" (tab-separated
SUBMISSION, REPORTINGOWNER, NONDERIV_TRANS and DERIV_TRANS tables) and serve them through the module's one network
function. The contact address in these tests is a made-up value set with monkeypatch, never a real one. The `live`
tests download one real quarter."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from mqlab.sources import sec_edgar as se
from mqlab.sources import sec_insiders as si

CIKS = {"AAA@2015": "0000000001", "BBB@2015": "0000000002", "CCC@2015": "0000000003"}
FAKE = "tester" + chr(64) + "example.invalid"          # built, not written out: no address may sit in a source file


def days(start, end):
    return pd.bdate_range(start, end, tz="UTC")


def stamp(date):
    return pd.Timestamp(date).strftime("%d-%b-%Y").upper()


class Quarter:
    """One hand-made quarterly zip."""

    def __init__(self):
        self.sub, self.own, self.trans, self.deriv = [], [], [], []

    def filing(self, acc, filed, issuer, owners, trans, doc="4", derivative=()):
        """owners: [(cik, relationship)]; trans, derivative: [(code, trans date, shares, price)]."""
        self.sub.append({"ACCESSION_NUMBER": acc, "FILING_DATE": stamp(filed), "DOCUMENT_TYPE": doc, "ISSUERCIK": issuer, "ISSUERTRADINGSYMBOL": "XXX"})
        for cik, rel in owners:
            self.own.append({"ACCESSION_NUMBER": acc, "RPTOWNERCIK": cik, "RPTOWNER_RELATIONSHIP": rel, "RPTOWNER_TITLE": ""})
        for rows, into in ((trans, self.trans), (derivative, self.deriv)):
            for code, when, shares, price in rows:
                into.append({"ACCESSION_NUMBER": acc, "TRANS_DATE": stamp(when), "TRANS_CODE": code, "TRANS_SHARES": shares,
                             "TRANS_PRICEPERSHARE": price, "TRANS_ACQUIRED_DISP_CD": "A" if code == "P" else "D"})
        return self

    def zip(self) -> bytes:
        cols = {"SUBMISSION": (self.sub, ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"]),
                "REPORTINGOWNER": (self.own, ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]),
                "NONDERIV_TRANS": (self.trans, ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"]),
                "DERIV_TRANS": (self.deriv, ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for name, (rows, header) in cols.items():
                z.writestr(f"{name}.tsv", pd.DataFrame(rows, columns=header).to_csv(sep="\t", index=False))
        return buf.getvalue()


def index_html(quarters):
    folder = lambda y: "structureddata" if y < 2026 else "datastandardsinnovation"          # the folder in SEC's URLs changes  # noqa: E731
    return "".join(f'<a href="/files/{folder(y)}/data/insider-transactions-data-sets/{y}q{q}_form345.zip">{y} Q{q}</a>' for y, q in quarters)


@pytest.fixture
def served(monkeypatch, tmp_path):
    """The network is a dict of quarter -> zip bytes (`served.urls` lists every request); the cache is a temp folder."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(se, "_cik_map", lambda: CIKS)
    monkeypatch.setattr(se, "_successors", lambda: {})
    zips: dict[tuple[int, int], bytes] = {}
    urls: list[str] = []

    def get_bytes(url):
        urls.append(url)
        if url == si.INDEX_URL:
            return index_html(zips).encode()
        for (y, q), data in zips.items():
            if url.endswith(f"/{y}q{q}_form345.zip"):
                return data
        raise AssertionError(f"unexpected url {url}")
    monkeypatch.setattr(si, "_get_bytes", get_bytes)
    api = type("Served", (), {})()
    api.zips, api.urls = zips, urls
    return api


def officer(cik="0000000101"):
    return [(cik, "Officer")]


# ---- the contact address -----------------------------------------------------------------------------------------

def test_the_user_agent_carries_the_address_only_to_sec_hosts(monkeypatch):
    monkeypatch.setenv("SEC_CONTACT_EMAIL", FAKE)
    for url in ("https://www.sec.gov/files/x.zip", "https://data.sec.gov/submissions/CIK0000000001.json", "https://sec.gov/x"):
        assert se.identified_user_agent(url) == f"mqlab-research {FAKE}"
    for url in ("https://example.com/sec.gov", "https://evilsec.gov/x", "https://sec.gov.example.com/x", "https://www.sec.gov.evil.net/x", "http://localhost/x"):
        with pytest.raises(ValueError) as err:
            se.identified_user_agent(url)
        assert FAKE not in str(err.value)


def test_an_unset_or_malformed_address_is_a_clear_error_that_never_shows_the_value(monkeypatch):
    monkeypatch.delenv("SEC_CONTACT_EMAIL", raising=False)
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL"):
        se.identified_user_agent("https://www.sec.gov/files/x.zip")
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "  ")
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL"):
        se.identified_user_agent("https://www.sec.gov/files/x.zip")
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "not an address\r\nX-Evil: 1")
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL") as err:
        se.identified_user_agent("https://www.sec.gov/files/x.zip")
    assert "not an address" not in str(err.value) and "X-Evil" not in str(err.value)


def test_a_www_request_sends_the_address_in_the_user_agent_header_only_and_does_not_follow_redirects(monkeypatch):
    sent = []

    class Stub:
        def request(self, method, url, **kwargs):
            sent.append((method, url, kwargs))
            return type("Resp", (), {"status_code": 200, "content": b"zip"})()
    monkeypatch.setattr(se.paths, "load_env", lambda: None)               # the real .env must not leak into this test
    monkeypatch.setattr(se, "_www_client", Stub())
    monkeypatch.setenv("SEC_CONTACT_EMAIL", FAKE)
    assert se.www_get_bytes("https://www.sec.gov/files/x.zip") == b"zip"
    (method, url, kwargs), = sent
    assert method == "GET" and url == "https://www.sec.gov/files/x.zip" and kwargs["allow_redirects"] is False
    assert kwargs["headers"] == {"User-Agent": f"mqlab-research {FAKE}"} and set(kwargs) == {"headers", "allow_redirects"}
    monkeypatch.delenv("SEC_CONTACT_EMAIL")
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL"):
        se.www_get_bytes("https://www.sec.gov/files/x.zip")
    assert len(sent) == 1                                                  # nothing was sent without an address
    with pytest.raises(ValueError):
        se.www_get_bytes("https://example.com/x")


def test_the_keyless_data_sec_gov_client_keeps_its_generic_user_agent(monkeypatch):
    monkeypatch.setenv("SEC_CONTACT_EMAIL", FAKE)
    assert se._http().session.headers["User-Agent"] == "research-client"


# ---- the quarterly files ---------------------------------------------------------------------------------------

def test_the_index_page_links_are_read_whatever_the_folder():
    links = si.quarter_links(index_html([(2015, 4), (2026, 3)]))
    assert links == {(2015, 4): "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/2015q4_form345.zip",
                     (2026, 3): "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/2026q3_form345.zip"}
    assert si.quarter_end(2026, 3) == pd.Timestamp("2026-09-30") and si.quarter_end(2016, 1) == pd.Timestamp("2016-03-31")


def test_only_open_market_purchases_and_sales_by_officers_and_directors_are_kept():
    q = Quarter()
    q.filing("a1", "2019-02-01", "0000000001", [("0000000101", "Officer")],
             [("P", "2019-01-30", 100, 10.0), ("S", "2019-01-30", 50, 20.0), ("M", "2019-01-30", 100, 1.0), ("G", "2019-01-30", 100, 0.0),
              ("A", "2019-01-30", 100, 0.0), ("F", "2019-01-30", 30, 20.0), ("J", "2019-01-30", 10, 5.0), ("D", "2019-01-30", 10, 5.0)],
             derivative=[("P", "2019-01-30", 999, 1.0), ("S", "2019-01-30", 999, 1.0)])
    q.filing("a2", "2019-02-01", "0000000001", [("0000000102", "TenPercentOwner")], [("P", "2019-01-30", 1000, 10.0)])            # only a ten-percent owner
    q.filing("a3", "2019-02-01", "0000000001", [("0000000103", "Other")], [("S", "2019-01-30", 1000, 10.0)])
    q.filing("a4", "2019-02-01", "0000000001", [("0000000104", "Director,TenPercentOwner")], [("P", "2019-01-30", 7, 10.0)])      # a director too: counts
    q.filing("a5", "2019-02-01", "0000000001", [("0000000102", "TenPercentOwner"), ("0000000105", "Director")], [("S", "2019-01-30", 3, 10.0)])   # joint: counts, by the director
    q.filing("a6", "2019-02-01", "0000000001", [("0000000101", "Officer")], [("P", "2019-01-30", 5, 10.0)], doc="5")             # a Form 5
    q.filing("a7", "2019-02-01", "0000000001", [("0000000101", "Officer")], [("P", "2019-01-30", 5, 10.0)], doc="3")
    q.filing("a8", "2019-02-01", "0000000999", [("0000000101", "Officer")], [("P", "2019-01-30", 5, 10.0)])                      # another company
    q.filing("a9", "2019-02-01", "0000000001", [("0000000101", "Officer")], [("P", "2019-01-30", 5, np.nan), ("S", "2019-01-30", 0, 10.0)])   # no price, no shares
    df = si.distill_quarter(q.zip(), {"0000000001"})
    assert sorted(zip(df["accession"], df["code"], df["shares"])) == [("a1", "P", 100.0), ("a1", "S", 50.0), ("a4", "P", 7.0), ("a5", "S", 3.0)]
    row = df[(df["accession"] == "a1") & (df["code"] == "P")].iloc[0]
    assert row["value"] == 1000.0 and row["owner_cik"] == "0000000101" and row["filing_date"] == pd.Timestamp("2019-02-01")
    assert row["trans_date"] == pd.Timestamp("2019-01-30") and row["issuer_cik"] == "0000000001"
    assert df[df["accession"] == "a5"]["owner_cik"].iloc[0] == "0000000105"


# ---- amendments --------------------------------------------------------------------------------------------------

def table(*rows):
    cols = ["issuer_cik", "owner_cik", "accession", "doc_type", "filing_date", "trans_date", "code", "shares", "price"]
    df = pd.DataFrame([(("0000000001", "0000000101") + r) for r in rows], columns=cols)
    df["filing_date"], df["trans_date"] = pd.to_datetime(df["filing_date"]), pd.to_datetime(df["trans_date"])
    df["value"] = df["shares"] * df["price"]
    df["retired"] = pd.NaT
    return df


def test_an_amendment_that_repeats_a_transaction_does_not_count_it_twice():
    df = table(("a1", "4", "2019-02-01", "2019-01-30", "P", 100.0, 10.0), ("a1", "4", "2019-02-01", "2019-01-30", "P", 100.0, 10.0),      # two lots, same price
               ("b1", "4/A", "2019-02-08", "2019-01-30", "P", 100.0, 10.0), ("b1", "4/A", "2019-02-08", "2019-01-30", "P", 100.0, 10.0),
               ("c1", "4/A", "2019-02-20", "2019-01-30", "P", 100.0, 10.0))                                                                  # a second amendment
    out = si.resolve_amendments(df)
    assert list(out["accession"]) == ["a1", "a1"] and out["retired"].isna().all()


def test_a_correcting_amendment_replaces_the_original_from_its_own_filing_date():
    df = table(("a1", "4", "2019-02-01", "2019-01-30", "P", 100.0, 10.0), ("a1", "4", "2019-02-01", "2019-01-30", "P", 50.0, 10.0),
               ("b1", "4/A", "2019-02-08", "2019-01-30", "P", 50.0, 10.0), ("b1", "4/A", "2019-02-08", "2019-01-30", "P", 60.0, 10.0))     # 100 -> 60
    out = si.resolve_amendments(df).sort_values(["accession", "shares"]).reset_index(drop=True)
    assert list(zip(out["accession"], out["shares"])) == [("a1", 50.0), ("a1", 100.0), ("b1", 60.0)]
    assert out["retired"].notna().tolist() == [False, True, False] and out["retired"][1] == pd.Timestamp("2019-02-08")


def test_amendments_of_other_days_or_insiders_are_not_confused():
    df = table(("a1", "4", "2019-02-01", "2019-01-30", "P", 100.0, 10.0), ("a2", "4", "2019-02-01", "2019-01-31", "P", 100.0, 10.0),
               ("b1", "4/A", "2019-02-08", "2019-01-31", "P", 100.0, 10.0))
    out = si.resolve_amendments(df)
    assert sorted(out["accession"]) == ["a1", "a2"] and out["retired"].isna().all()


# ---- frames on the trading calendar -------------------------------------------------------------------------------

def build(served, quarter, symbols=("AAA@2015",), index=None, **kw):
    served.zips[(2015, 4)] = Quarter().zip()
    served.zips[(2019, 2)] = quarter.zip()                       # covered through 2019-06-30
    return si.insider_activity(list(symbols), index if index is not None else days("2019-01-02", "2019-06-28"), **kw)


def test_a_filing_counts_from_the_trading_day_after_its_filing_date_not_the_transaction_date(served):
    q = Quarter().filing("a1", "2019-05-03", "0000000001", officer(), [("P", "2019-04-01", 100, 10.0)])           # filed Friday, traded a month earlier
    out = build(served, q, index=days("2019-04-29", "2019-05-10"))
    value = out["insider_buy_value_90d"]["AAA@2015"]
    assert (value[:"2019-05-03"] == 0.0).all()                         # the filing day itself, and the trade day long before, show nothing
    assert (value["2019-05-06":] == 1000.0).all()                      # Monday: the next bar
    assert (out["insider_buyers_90d"]["AAA@2015"]["2019-05-06":] == 1.0).all() and (out["insider_buy_value_30d"]["AAA@2015"]["2019-05-06":] == 1000.0).all()


def test_the_trailing_windows_are_measured_from_filing_dates(served):
    q = Quarter().filing("a1", "2019-01-15", "0000000001", officer(), [("P", "2018-10-01", 100, 10.0)])           # traded 106 days before filing
    out = build(served, q)
    v90, v30 = out["insider_buy_value_90d"]["AAA@2015"], out["insider_buy_value_30d"]["AAA@2015"]
    assert v90["2019-01-15"] == 0.0 and v90["2019-01-16"] == 1000.0
    assert v90["2019-04-15"] == 1000.0 and v90["2019-04-16"] == 0.0            # filing date + 90 days is the last day in
    assert v30["2019-01-16"] == 1000.0 and v30["2019-02-14"] == 1000.0 and v30["2019-02-15"] == 0.0
    assert out["insider_buyers_30d"]["AAA@2015"]["2019-02-15"] == 0.0 and out["insider_buyers_90d"]["AAA@2015"]["2019-03-01"] == 1.0


def test_value_distinct_insiders_and_the_net_buying_ratio(served):
    q = (Quarter().filing("a1", "2019-02-01", "0000000001", officer("0000000101"), [("P", "2019-01-30", 100, 10.0), ("P", "2019-01-30", 100, 20.0)])
         .filing("a2", "2019-02-04", "0000000001", [("0000000102", "Director")], [("P", "2019-02-01", 10, 10.0), ("S", "2019-02-01", 20, 10.0)])
         .filing("a3", "2019-02-05", "0000000001", officer("0000000101"), [("S", "2019-02-04", 500, 1.0), ("S", "2019-02-04", 100, 2.0)]))
    out = build(served, q)
    at = lambda name, day: out[name]["AAA@2015"][day]  # noqa: E731
    assert at("insider_buy_value_90d", "2019-02-06") == 3100.0 and at("insider_sell_value_90d", "2019-02-06") == 200.0 + 700.0
    assert at("insider_buyers_90d", "2019-02-06") == 2.0 and at("insider_sellers_90d", "2019-02-06") == 2.0      # 101 and 102 each bought and sold
    assert at("insider_net_buy_ratio_90d", "2019-02-06") == pytest.approx((3100.0 - 900.0) / 4000.0)
    assert at("insider_buyers_90d", "2019-02-04") == 1.0 and at("insider_sellers_90d", "2019-02-04") == 0.0      # a2 is not yet usable on its filing day
    assert np.isnan(at("insider_net_buy_ratio_90d", "2019-01-31"))                                                # nothing filed: no ratio, but a zero amount
    assert at("insider_buy_value_90d", "2019-01-31") == 0.0


def test_an_amendment_does_not_double_count_in_the_frames_and_a_correction_takes_over_when_it_is_filed(served):
    q = (Quarter().filing("a1", "2019-02-01", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)])
         .filing("b1", "2019-02-08", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)], doc="4/A")
         .filing("a2", "2019-03-01", "0000000001", officer("0000000102"), [("P", "2019-02-27", 100, 10.0)])
         .filing("b2", "2019-03-08", "0000000001", officer("0000000102"), [("P", "2019-02-27", 40, 10.0)], doc="4/A"))     # 100 -> 40 shares
    v = build(served, q)["insider_buy_value_90d"]["AAA@2015"]
    assert v["2019-02-05"] == 1000.0 and v["2019-02-12"] == 1000.0
    assert v["2019-03-04"] == 2000.0 and v["2019-03-08"] == 2000.0           # the correction is not known before it is filed
    assert v["2019-03-11"] == 1400.0


def test_unmapped_symbols_and_dates_outside_the_data_are_nan_never_zero(served):
    q = Quarter().filing("a1", "2019-02-01", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)])
    out = build(served, q, symbols=("AAA@2015", "NOPE@2015"), index=days("2019-06-24", "2019-07-10"))
    assert all(frame["NOPE@2015"].isna().all() for frame in out.values())
    assert all(list(frame.columns) == ["AAA@2015", "NOPE@2015"] for frame in out.values())
    flat = out["insider_buy_value_90d"]["AAA@2015"]
    assert flat["2019-07-01"] == 0.0                                         # the day after the last covered filing date: covered
    assert flat["2019-07-02":].isna().all()                                  # later bars: July filings are not in the data
    early = si.insider_activity(["AAA@2015"], days("2015-11-02", "2016-01-08"), offline=True)["insider_buy_value_90d"]["AAA@2015"]
    assert early[:"2015-12-29"].isna().all() and early["2016-01-04"] == 0.0     # a 90-day window may not reach before the first file


def test_the_frames_are_the_documented_handful_on_the_given_index(served):
    out = build(served, Quarter().filing("a1", "2019-02-01", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)]))
    assert list(out) == list(si.FRAMES) and all(k.startswith("insider_") for k in out)
    index = days("2019-01-02", "2019-06-28")
    assert all(f.index.equals(index) for f in out.values())


def test_a_second_call_makes_no_request_and_offline_reads_only_the_cache(served):
    q = Quarter().filing("a1", "2019-02-01", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)])
    first = build(served, q)
    made = list(served.urls)
    assert made[0] == si.INDEX_URL and len(made) == 3                        # the index page and the two quarters, once for all companies
    again = si.insider_activity(["AAA@2015"], days("2019-01-02", "2019-06-28"))
    assert len(served.urls) == len(made) and all(first[k].equals(again[k]) for k in first)
    assert si.insider_activity(["BBB@2015"], days("2019-01-02", "2019-06-28"), offline=True)["insider_buyers_90d"]["BBB@2015"].isna().all()
    assert len(served.urls) == len(made)
    si.insider_activity(["AAA@2015", "BBB@2015"], days("2019-01-02", "2019-06-28"))     # BBB was never fetched: one more pass over the files
    assert len(served.urls) == 2 * len(made)
    path = si._path("0000000001")
    assert path.is_file() and si.cache_manifest("0000000001")["covered_through"] == "2019-06-30"


def test_a_successor_registrants_filings_continue_the_same_company(served, monkeypatch):
    monkeypatch.setattr(se, "_successors", lambda: {"AAA@2015": ("0000000009",)})
    q = (Quarter().filing("a1", "2019-02-01", "0000000001", officer(), [("P", "2019-01-30", 100, 10.0)])
         .filing("b1", "2019-03-01", "0000000009", officer("0000000102"), [("P", "2019-02-27", 100, 10.0)]))
    out = build(served, q)
    assert out["insider_buyers_90d"]["AAA@2015"]["2019-03-04"] == 2.0


def test_a_missing_first_quarter_is_an_error_not_a_silent_gap(served):
    served.zips[(2019, 2)] = Quarter().zip()
    with pytest.raises(RuntimeError, match="2015q4"):
        si.insider_activity(["AAA@2015"], days("2019-04-01", "2019-04-10"))


# ---- live ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def contact():
    from mqlab.paths import load_env
    load_env()
    import os
    if not os.environ.get("SEC_CONTACT_EMAIL"):
        pytest.skip("SEC_CONTACT_EMAIL is not set: www.sec.gov refuses unidentified requests")


@pytest.mark.live
def test_live_the_data_set_starts_in_2006_and_has_the_tables_and_columns_used(contact):
    links = si.quarter_links(_text(si.INDEX_URL))
    assert min(links) == (2006, 1) and (2015, 4) in links and (2016, 1) in links
    with zipfile.ZipFile(io.BytesIO(se.www_get_bytes(links[(2016, 1)]))) as z:
        for name, cols in {"SUBMISSION.tsv": ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"],
                           "REPORTINGOWNER.tsv": ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"],
                           "NONDERIV_TRANS.tsv": ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"]}.items():
            header = z.open(name).readline().decode().rstrip("\r\n").split("\t")
            assert set(cols) <= set(header), name


def _text(url):
    return se.www_get_bytes(url).decode("utf-8", "replace")


@pytest.mark.live
def test_live_jamie_dimon_bought_500000_jpmorgan_shares_on_2016_02_11_and_it_is_usable_the_next_day(contact):
    links = si.quarter_links(_text(si.INDEX_URL))
    df = si.resolve_amendments(si.distill_quarter(se.www_get_bytes(links[(2016, 1)]), {"0000019617"}))      # JPMorgan Chase & Co.
    big = df[(df["code"] == "P") & (df["trans_date"] == "2016-02-11") & (df["shares"] >= 40_000)]
    assert big["shares"].sum() == 500_000 and big["filing_date"].nunique() == 1 and big["filing_date"].iloc[0] == pd.Timestamp("2016-02-11")
    assert 26e6 < big["value"].sum() < 27e6                                    # about $26.6 million, by one insider
    cols = si._columns(df, se._day_index(days("2016-02-08", "2016-02-16")))
    buy = pd.Series(cols["insider_buy_value_90d"], index=days("2016-02-08", "2016-02-16"))
    assert 26.5e6 < buy["2016-02-12"] - buy["2016-02-11"] < 26.7e6               # filed the 11th: the jump comes on the 12th, not before
