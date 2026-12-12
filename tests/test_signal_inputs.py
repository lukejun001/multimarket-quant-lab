"""The point-in-time inputs a generated signal is given, and what the idea-writing model is told about them and about the
bar it must clear. Offline: the real source modules run on small hand-made responses (the network functions are replaced)."""
import json

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, calendar_features as cal, instrument_inputs as ii
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel
from mqlab.experiments import generated, literature, proposers, workflow
from mqlab.sources import cftc_cot as cot, market_context, sec_edgar as se, sec_insiders

CIKS = {"AAA@2015": "0000000001", "BBB@2015": "0000000002"}
MIXED = ["alpaca:AAA@2015", "alpaca:SPY", "yahoo:ES=F", "alpaca:BBB@2015"]


def submissions(rows):
    cols = list(zip(*rows)) if rows else [(), (), (), (), ()]
    recent = dict(zip(["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"], map(list, cols)))
    return {"cik": "1", "name": "Alpha Inc", "tickers": ["AAA"], "formerNames": [], "filings": {"recent": recent, "files": []}}


def fact(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "accn": f"x{filed}", "fy": 2019, "fp": "Q", "form": "10-Q", "filed": filed}


def facts_doc():
    income = [fact("2018-10-01", "2018-12-31", 10.0, "2019-02-05"), fact("2019-01-01", "2019-03-31", 12.0, "2019-05-02"),
              fact("2019-04-01", "2019-06-30", 15.0, "2019-08-01"), fact("2019-07-01", "2019-09-30", 9.0, "2019-11-04")]
    assets = [{"end": e, "val": v, "accn": f"a{f}", "filed": f} for e, v, f in
              (("2018-12-31", 100.0, "2019-02-05"), ("2019-03-31", 110.0, "2019-05-02"), ("2019-06-30", 125.0, "2019-08-01"), ("2019-09-30", 130.0, "2019-11-04"))]
    return {"cik": 1, "entityName": "Alpha Inc", "facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": income}}, "Assets": {"units": {"USD": assets}}}}}


def cot_row(day, nc_long, c_short):
    return {"report_date_as_yyyy_mm_dd": f"{day}T00:00:00.000", "open_interest_all": "1000", "noncomm_positions_long_all": str(nc_long),
            "noncomm_positions_short_all": "100", "comm_positions_long_all": "200", "comm_positions_short_all": str(c_short)}


@pytest.fixture
def sources(monkeypatch, tmp_path):
    """The SEC and CFTC modules on hand-made responses, with an isolated cache; `sources.urls` / `sources.cot_calls` list requests."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(se, "_cik_map", lambda: CIKS)
    state = type("Sources", (), {"urls": [], "cot_calls": []})()
    pages = {se.SUBMISSIONS_URL.format(name="CIK0000000001.json"): submissions([
                 ("a1", "2019-02-05", "2019-02-05T21:30:00.000Z", "8-K", "2.02,9.01"),        # after the close: reacts on the 6th
                 ("a2", "2019-05-02", "2019-05-02T12:00:00.000Z", "8-K", "2.02"),             # 08:00 New York: reacts that day
                 ("a3", "2019-08-01", "2019-08-01T20:05:00.000Z", "8-K", "2.02"),
                 ("a4", "2019-11-04", "2019-11-04T11:00:00.000Z", "8-K", "2.02")]),
             se.SUBMISSIONS_URL.format(name="CIK0000000002.json"): submissions([("b1", "2019-07-24", "2019-07-24T21:00:00.000Z", "8-K", "2.02")]),
             se.FACTS_URL.format(cik="0000000001"): facts_doc(),
             se.FACTS_URL.format(cik="0000000002"): {"cik": 2, "entityName": "Beta", "facts": {}}}

    def get_json(url):
        state.urls.append(url)
        return pages[url]
    monkeypatch.setattr(se, "get_json", get_json)
    # The insider data sets are downloaded from www.sec.gov with the contact address in SEC_CONTACT_EMAIL. Offline tests
    # must neither depend on that setting nor reach sec.gov when it is set: the download is replaced by a no-op.
    monkeypatch.setattr(sec_insiders, "ensure", lambda ciks, refresh=False: 0)
    weeks =[str(d.date()) for d in pd.date_range("2018-12-04", "2019-12-31", freq="W-TUE")]
    rows = {("legacy", "13874A"): [cot_row(d, 300 + 10 * i, 400 + 5 * i) for i, d in enumerate(weeks)],
            ("tff", "13874A"): []}

    def download(report, code):
        state.cot_calls.append((report, code))
        return rows.get((report, code), [])
    monkeypatch.setattr(cot, "_download", download)
    return state


INDEX = pd.bdate_range("2019-01-02", "2019-12-31", tz="UTC")


# ---- per-instrument inputs: present only where the instruments have them --------------------------------------------
def test_inputs_are_built_only_for_instruments_the_sources_cover(sources):
    assert ii.groups(["alpaca:AAA@2015", "alpaca:SPY"]) == ["earnings_day", "sec_fundamentals", "insider_transactions"]
    assert ii.groups(["alpaca:AAA@2015"], "1h") == []                             # a release day cannot be placed inside a session
    assert ii.groups(["alpaca:AAA", "yahoo:AAA@2015"]) == []                      # only dated Alpaca symbols are mapped
    assert ii.groups(["yahoo:ES=F", "yahoo:XLB"]) == ["cot_positioning"] and ii.groups(["binance_spot:BTCUSDT"]) == []
    assert ii.build(["alpaca:SPY", "yahoo:XLB"], INDEX, "1d") == ({}, [])
    assert sources.urls == [] and sources.cot_calls == []                         # nothing is loaded for a universe with no mapped symbol

    frames, missing = ii.build(MIXED, INDEX, "1d")
    assert missing == [] and set(frames) == {"earnings_day", *ii.sec_keys(), *ii.cot_keys(), *ii.insider_keys()}      # insiders: nothing cached here, so NaN
    assert all(list(f.columns) == MIXED and f.index.equals(INDEX) for f in frames.values())
    earn = frames["earnings_day"]
    assert list(earn.index[earn["alpaca:AAA@2015"] == 1.0].strftime("%m-%d")) == ["02-06", "05-02", "08-02", "11-04"]
    assert earn[["alpaca:SPY", "yahoo:ES=F"]].isna().all().all() and earn["alpaca:BBB@2015"].sum() == 1.0
    income, days = frames["sec_net_income"]["alpaca:AAA@2015"], frames["sec_net_income_period_days"]["alpaca:AAA@2015"]
    assert income.loc["2019-02-05"] != income.loc["2019-02-05"] and income.loc["2019-02-06"] == 10.0     # usable the day after filing
    assert income.loc["2019-08-01"] == 12.0 and income.loc["2019-08-02"] == 15.0 and days.loc["2019-08-02"] == 90.0
    assert frames["sec_total_assets"]["alpaca:AAA@2015"].loc["2019-12-31"] == 130.0
    assert frames["sec_net_income"]["alpaca:BBB@2015"].isna().all() and frames["sec_gross_profit"].isna().all().all()
    share = frames["cot_noncomm_net_share"]
    assert share["yahoo:ES=F"].notna().sum() > 200 and share.drop(columns="yahoo:ES=F").isna().all().all()
    assert ii.build(MIXED, INDEX, "1h")[0].keys() == {*ii.cot_keys()}             # intraday: positioning only


def test_sec_values_after_the_cache_was_fetched_are_unknown_not_zero(sources):
    today = pd.Timestamp.now(tz="UTC").normalize()
    index = pd.bdate_range(today - pd.Timedelta(days=20), today + pd.Timedelta(days=10), tz="UTC")
    frames, _ = ii.build(["alpaca:AAA@2015"], index, "1d")
    earn, assets = frames["earnings_day"]["alpaca:AAA@2015"], frames["sec_total_assets"]["alpaca:AAA@2015"]
    assert earn[index < today].eq(0.0).all() and earn[index >= today].isna().all()
    assert assets[index <= today].eq(130.0).all() and assets[index > today].isna().all()


def test_a_forward_step_refetches_only_old_sec_files(sources, monkeypatch):
    ii.build(["alpaca:AAA@2015", "alpaca:BBB@2015"], INDEX, "1d")
    first = len(sources.urls)
    assert ii.build(["alpaca:AAA@2015", "alpaca:BBB@2015"], INDEX, "1d", refresh=True)[1] == [] and len(sources.urls) == first   # fetched just now
    assert ii.refresh_sec(["alpaca:AAA@2015", "alpaca:BBB@2015"], max_age_hours=0.0) == [] and len(sources.urls) == first + 4

    def down(url):
        raise ConnectionError("down")
    monkeypatch.setattr(se, "get_json", down)
    problems = ii.refresh_sec(["alpaca:AAA@2015", "alpaca:BBB@2015"], max_age_hours=0.0)
    assert len(problems) == 1 and "4 files could not be fetched" in problems[0]
    assert ii.build(["alpaca:AAA@2015"], INDEX, "1d")[0]["earnings_day"]["alpaca:AAA@2015"].sum() == 4     # the cached files still serve


def test_a_failing_source_is_named_and_never_fails_the_run(sources, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("down")
    monkeypatch.setattr(se, "earnings_days", broken)
    monkeypatch.setattr(cot, "positioning", broken)
    frames, missing = ii.build(MIXED, INDEX, "1d")
    assert "earnings_day" not in frames and "sec_net_income" in frames and not any(k.startswith("cot_") for k in frames)
    assert any(m.startswith("earnings_day: ConnectionError") for m in missing) and any(m.startswith("cot_positioning") for m in missing)

    # through the lab: the price panels are given, every other source fails or is absent, and the features still arrive
    lab = Lab(db_path=":memory:")
    bars = pd.DataFrame(100.0, index=INDEX, columns=MIXED)
    monkeypatch.setattr(lab, "panel", lambda *a, **k: bars)
    monkeypatch.setattr(lab, "history", broken)
    monkeypatch.setattr(market_context, "frame", broken)
    monkeypatch.setattr(market_context, "auction_flags", broken)
    monkeypatch.setattr(cal, "fomc_meetings", lambda: [])
    monkeypatch.setattr(ii, "build", broken)
    out = lab.signal_features(MIXED, INDEX, "2019-01-01", "2019-12-31", "1d")
    named = " ".join(out["context"].attrs["missing"])
    assert {"open", "high", "low", "context", "calendar"} <= set(out) and out["context"].empty
    assert "vix:" in named and "market_context" in named and "treasury auction days" in named and "instrument inputs" in named
    assert out["calendar"]["cpi_day"].sum() == 12                                # the release schedule needs no download


def test_cutting_the_history_leaves_every_earlier_value_unchanged(sources):
    full, _ = ii.build(MIXED, INDEX, "1d")
    calendar = cal.calendar_frame(INDEX, "1d", [])
    for cut in (25, 90, 150, 230):                         # before, between and after filings, reports and releases
        short, _ = ii.build(MIXED, INDEX[:cut], "1d")
        assert set(short) == set(full)
        for key, frame in short.items():
            assert np.allclose(full[key].iloc[:cut].to_numpy(), frame.to_numpy(), equal_nan=True), (key, cut)
        part = cal.calendar_frame(INDEX[:cut], "1d", [])[list(cal.RELEASE_COLUMNS)]
        assert np.allclose(calendar[list(cal.RELEASE_COLUMNS)].iloc[:cut].to_numpy(), part.to_numpy(), equal_nan=True)
    # the shape survives what the sandbox does: cut every frame at the same row, and send only the keys the code names
    data = BacktestInputs(pd.DataFrame(1.0, index=INDEX, columns=MIXED), None, None, {i: CostModel() for i in MIXED}, {i: 1.0 for i in MIXED},
                          252.0, "1d", features={"calendar": calendar, **full})
    head = data.head(40)
    assert all(len(f) == 40 and list(f.columns) == list(full[k].columns) for k, f in head.features.items() if k != "calendar")
    sent = generated.sent_features('x = features["earnings_day"]; y = features.get("sec_net_income")', head.features)
    assert set(sent) == {"calendar", "earnings_day", "sec_net_income"}


def test_fomc_columns_are_unknown_before_the_stored_calendar_starts():
    fomc = [{"date": "2016-01-27", "scheduled": True, "label": ""}, {"date": "2016-03-16", "scheduled": True, "label": ""}]
    index = pd.bdate_range("2015-12-28", "2016-01-29", tz="UTC")
    f = cal.calendar_frame(index, "1d", fomc)
    before = f.index < pd.Timestamp("2016-01-01", tz="UTC")
    after = (f.index >= pd.Timestamp("2016-01-01", tz="UTC")) & (f["us_session"] == 1)       # holidays have no distance, as before
    assert f.loc[before, ["fomc_day", "fomc_statement_out", "trading_days_to_fomc"]].isna().all().all()
    assert f.loc[after, "fomc_day"].sum() == 1 and f.loc[after, "trading_days_to_fomc"].notna().all()
    hourly = cal.calendar_frame(pd.date_range("2015-12-30 15:00", periods=3, freq="1h", tz="UTC"), "1h", fomc)
    assert hourly["fomc_statement_out"].isna().all()


# ---- what the model is told -----------------------------------------------------------------------------------------
@pytest.fixture
def db(tmp_path):
    lab = Lab(db_path=str(tmp_path / "ledger.sqlite"))
    yield lab.db
    lab.db.close()


def _idea(db, title, instruments, verdict="negative", universe=None, details=None, dsr=None, backtested=True):
    spec = {"instruments": instruments, "interval": "1d", "title": title, **({"universe": universe} if universe else {})}
    hid, _ = db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title=title, rationale="r", spec=spec)
    if backtested:
        db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=instruments, interval="1d",
                          start=None, end=None, status="ok")
    db.add_verdict(hid, verdict, f"{verdict} because", deflated_sharpe=dsr, details=details or {})
    return hid


def test_the_brief_shows_the_bar_each_universe_sets(db):
    long = {"instruments": ["yahoo:XLB", "yahoo:XLE"], "interval": "1d", "start": "2000-01-01", "end": "2026-11-01", "market_type": "etf",
            "has_funding": False, "inputs": []}
    for k in range(4):
        _idea(db, f"sector rule {k}", ["tiingo:XLE"])                               # same asset, another source: counts
    brief = proposers.lab_brief({"yahoo/us_sector_etfs": long}, db)
    shown = json.loads(brief[brief.index('{"yahoo/us_sector_etfs"'):])["yahoo/us_sector_etfs"]
    expected, grid = workflow.needed_sharpe(db, long), workflow.needed_sharpe(db, long, single_setting=False)
    assert shown["bar"] == {"out_of_sample_years": expected["out_of_sample_years"], "out_of_sample_years_with_grid": grid["out_of_sample_years"],
                            "ideas_counted": 5, "sharpe_needed": round(expected["sharpe_needed"], 2), "sharpe_needed_with_grid": round(grid["sharpe_needed"], 2)}
    assert shown["bar"]["out_of_sample_years"] > shown["bar"]["out_of_sample_years_with_grid"] and "inputs" not in shown
    assert "out-of-sample DAYS, not the number of instruments" in brief and "PARAM_GRID = {}" in brief
    assert "THE BAR" not in proposers.lab_brief({"yahoo/us_sector_etfs": long})          # without the ledger nothing is claimed
    for key in ("earnings_day", "sec_net_income_period_days", "cot_comm_net_share", "vvix", "skew", "vix9d", "jobs_report_day", "trading_days_to_cpi"):
        assert key in proposers.CONTRACT
    assert "perpetual funding, spot-perp basis" not in proposers.RESEARCH_PRIORS and "earnings_day" in proposers.RESEARCH_PRIORS


def test_the_memory_summarises_instead_of_listing_every_title(db):
    for k in range(20):
        _idea(db, f"old idea number {k}", ["yahoo:SPY"], universe="yahoo/multi_asset_etfs")
    _idea(db, "near miss", ["yahoo:GLD"], "inconclusive", "yahoo/multi_asset_etfs",
          {"best_test_sharpe": 0.9, "luck_bar_sharpe": 0.7, "sharpe_after_removing_market_exposure": 0.5}, dsr=0.91)
    _idea(db, "far miss", ["yahoo:TLT"], "inconclusive", "yahoo/multi_asset_etfs", {"best_test_sharpe": 0.2}, dsr=0.3)
    memory = proposers.research_memory(db)
    text = json.dumps(memory)
    assert "titles_already_used" not in memory and "old idea number 0" not in text and len(memory["latest_verdicts"]) == 12
    assert memory["closest_inconclusive"][0] == {"title": "near miss", "universe": "yahoo/multi_asset_etfs", "out_of_sample_sharpe": 0.9,
                                                 "deflated_sharpe": 0.91, "luck_bar_sharpe": 0.7, "sharpe_after_removing_market_exposure": 0.5,
                                                 "reason": "inconclusive because"}
    assert {"universe": "yahoo/multi_asset_etfs", "negative": 20, "inconclusive": 2} in memory["verdicts_by_universe"]
    assert proposers.used_titles(db) >= {"old idea number 0", "near miss"}
    with pytest.raises(ValueError, match="already been used"):                      # titles are still never reused
        proposers.check_proposal({"title": "Old idea number 0", "reason": "r", "universe": "u", "instruments": ["yahoo:SPY"]},
                                 {"u": {"instruments": ["yahoo:SPY"]}}, proposers.used_titles(db))


CITED = {"post_earnings_announcement_drift": "Bernard and Thomas (1989), 'Post-earnings-announcement drift: Delayed price response or risk premium?', Journal of Accounting Research 27 (Supplement)",
         "earnings_announcement_premium": "Frazzini and Lamont (2007), 'The earnings announcement premium and trading volume', NBER Working Paper 13090",
         "accruals": "Sloan (1996), 'Do stock prices fully reflect information in accruals and cash flows about future earnings?', The Accounting Review 71(3)",
         "gross_profitability": "Novy-Marx (2013), 'The other side of value: The gross profitability premium', Journal of Financial Economics 108(1)",
         "asset_growth": "Cooper, Gulen and Schill (2008), 'Asset growth and the cross-section of stock returns', Journal of Finance 63(4)",
         "share_issuance": "Pontiff and Woodgate (2008), 'Share issuance and cross-sectional returns', Journal of Finance 63(2)",
         "macro_announcement_premium": "Savor and Wilson (2013), 'How much do investors care about macroeconomic risk? Evidence from scheduled economic "
                                       "announcements', Journal of Financial and Quantitative Analysis 48(2)",
         "hedging_pressure": "de Roon, Nijman and Veld (2000), 'Hedging pressure effects in futures markets', Journal of Finance 55(3)"}


def test_effects_that_need_an_input_are_offered_only_where_it_exists(db):
    from mqlab.sources._sec_cik_2015 import CIK_2015
    stocks = [f"alpaca:{s}" for s in list(CIK_2015)[:120]]
    universes = {"alpaca/sp500_2015": {"instruments": stocks, "interval": "1d", "market_type": "equity"},           # inputs worked out from the ids
                 "yahoo/mega": {"instruments": [f"yahoo:S{i}" for i in range(120)], "interval": "1d", "market_type": "equity", "inputs": []},
                 "yahoo/futures_majors": {"instruments": ["yahoo:ES=F", "yahoo:NQ=F", "yahoo:ZN=F", "yahoo:GC=F"], "interval": "1d", "market_type": "future",
                                          "inputs": ["cot_positioning"]},
                 "yahoo/us_sector_etfs": {"instruments": ["yahoo:XLB", "yahoo:XLE"], "interval": "1d", "market_type": "etf", "inputs": []}}
    assert {e["key"]: e["citation"] for e in literature.EFFECTS if e["key"] in CITED} == CITED
    where = {e["key"]: e["universes"] for e in literature.untested(db, universes)}
    for key in ("post_earnings_announcement_drift", "earnings_announcement_premium", "accruals", "gross_profitability", "asset_growth", "share_issuance"):
        assert where[key] == ["alpaca/sp500_2015"], key
    assert where["hedging_pressure"] == ["yahoo/futures_majors"]
    assert where["macro_announcement_premium"] == ["yahoo/futures_majors", "yahoo/us_sector_etfs"]
    assert "under half the companies" in next(e["claim"] for e in literature.EFFECTS if e["key"] == "gross_profitability")
    assert not any(literature.fits(e, {**universes["alpaca/sp500_2015"], "interval": "1h"}) for e in literature.EFFECTS if e["needs"].get("inputs"))
    assert workflow.available_universes(["yahoo"])["yahoo/futures_majors"]["inputs"] == ["cot_positioning"]


# ---- which universes a proposal is offered ---------------------------------------------------------------------------
def test_universes_that_share_assets_share_their_history_and_low_bars_come_up_more(db):
    universes = {"yahoo/spy": {"instruments": ["yahoo:SPY", "yahoo:QQQ"], "interval": "1d", "start": "2000-01-01", "end": "2026-11-01"},
                 "alpaca/spy": {"instruments": ["alpaca:SPY"], "interval": "1d", "start": "2024-06-01", "end": "2026-11-01"},
                 "yahoo/gold": {"instruments": ["yahoo:GLD"], "interval": "1d", "start": "2024-06-01", "end": "2026-11-01"},
                 "yahoo/oil": {"instruments": ["yahoo:USO"], "interval": "1d", "start": "2024-06-01", "end": "2026-11-01"}}
    for k in range(5):
        _idea(db, f"spy idea {k}", ["tiingo:SPY"], universe="tiingo/long_history")      # another universe and source, the same asset
    _idea(db, "named only", [], universe="yahoo/gold", backtested=False)
    assert proposers.ideas_touching(db, universes) == {"yahoo/spy": 5, "alpaca/spy": 5, "yahoo/gold": 1, "yahoo/oil": 0}
    draws = []
    for n in range(60):
        draws += list(proposers.offered_universes(db, universes, 1))
        db.add_hypothesis(source="pilot", family="x", market_type="x", title=f"filler {n}", rationale="", spec={"n": n})
    # the long history needs a far lower Sharpe; alpaca/spy has the same ideas against it and a short history
    assert draws.count("yahoo/spy") > 12 and draws.count("alpaca/spy") < 6                  # about 23 and 1.5 expected
