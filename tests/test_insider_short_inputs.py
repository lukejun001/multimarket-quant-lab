"""The insider-transaction and short-sale inputs of a signal (`mqlab.instrument_inputs`), offline: the real source modules run on
small hand-made SEC zips and FINRA files served through their one network function each, with an isolated cache."""
import numpy as np
import pandas as pd
import pytest

from mqlab import instrument_inputs as ii
from mqlab.experiments import generated, literature
from mqlab.sources import finra_short as fs, sec_edgar as se, sec_insiders as si

from .test_finra_short import daily_text, interest_text
from .test_sec_insiders import Quarter, index_html

CIKS = {"AAA@2015": "0000000001", "BBB@2015": "0000000002", "CCC@2015": "0000000003"}
HISTORY = {"AAA@2015": (("AAA", None, None),), "BBB@2015": (("BBB", None, None),)}       # CCC has SEC data but no FINRA ticker history
MIXED = ["alpaca:AAA@2015", "alpaca:SPY", "yahoo:ES=F", "alpaca:CCC@2015", "alpaca:BBB@2015"]
INDEX = pd.bdate_range("2019-02-01", "2019-03-20", tz="UTC")
NEW = [*si.FRAMES, *fs.KEYS]


class Net:
    """Request logs of the two fake networks."""
    sec: list = []
    finra: list = []


@pytest.fixture
def net(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(se, "_cik_map", lambda: CIKS)
    monkeypatch.setattr(se, "_successors", lambda: {})
    monkeypatch.setattr(se, "get_json", lambda url: (_ for _ in ()).throw(ConnectionError("down")))     # the other SEC groups are missing here
    monkeypatch.setattr(fs, "history", lambda: HISTORY)
    monkeypatch.setattr(fs, "DAILY_START", pd.Timestamp("2019-02-01"))
    monkeypatch.setattr(fs, "INTEREST_START", pd.Timestamp("2019-02-28"))
    quarters = {(y, q): Quarter() for y, q in [(2015, 4), *[(y, q) for y in (2016, 2017, 2018) for q in (1, 2, 3, 4)], (2019, 1)]}
    quarters[(2019, 1)].filing("a1", "2019-02-12", "0000000001", [("0000000101", "Officer")], [("P", "2019-02-08", 100, 10.0)])
    zips = {k: q.zip() for k, q in quarters.items()}
    pages = {fs.DAILY_URL.format(d=d.strftime("%Y%m%d")): daily_text(d, [("AAA", 100 + k, 0, 1000, "B,Q,N")])
             for k, d in enumerate(fs.trading_days("2019-02-01", "2019-03-19"))}
    pages[fs.INTEREST_URL.format(d="20190228")] = interest_text("2019-02-28", [("AAA", 5000, 4000, 1000, 5.0)])
    state = Net()
    state.sec, state.finra = [], []

    def get_bytes(url):
        state.sec.append(url)
        return index_html(zips).encode() if url == si.INDEX_URL else next(b for (y, q), b in zips.items() if url.endswith(f"/{y}q{q}_form345.zip"))

    def fetch_text(url):
        state.finra.append(url)
        return pages.get(url)
    monkeypatch.setattr(si, "_get_bytes", get_bytes)
    monkeypatch.setattr(fs, "fetch_text", fetch_text)
    state.fill = lambda ciks=tuple(CIKS.values()): (si.ensure(ciks), fs.sync_daily("2019-03-19"), fs.sync_interest("2019-03-20"))
    return state


def test_the_groups_appear_only_for_the_instruments_the_sources_cover(net):
    assert ii.groups(["alpaca:AAA@2015", "alpaca:SPY"]) == ["earnings_day", "sec_fundamentals", "insider_transactions", "short_activity"]
    assert ii.groups(["alpaca:CCC@2015"]) == ["earnings_day", "sec_fundamentals", "insider_transactions"]       # no FINRA ticker history
    assert ii.groups(["alpaca:AAA@2015"], "1h") == [] and ii.groups(["alpaca:AAA", "yahoo:AAA@2015", "alpaca:SPY"]) == []
    assert ii.keys("insider_transactions") == list(si.FRAMES) and ii.keys("short_activity") == list(fs.KEYS)
    assert ii.build(["alpaca:SPY", "yahoo:XLB"], INDEX, "1d") == ({}, []) and net.sec == [] and net.finra == []     # nothing loaded or requested
    assert ii.build(["alpaca:CCC@2015"], INDEX, "1d")[0].keys().isdisjoint(fs.KEYS)


def test_a_backtest_reads_the_caches_and_requests_nothing(net):
    net.fill()
    asked = (len(net.sec), len(net.finra))
    frames, missing = ii.build(MIXED, INDEX, "1d")
    assert (len(net.sec), len(net.finra)) == asked
    assert set(NEW) <= set(frames) and all("insider" not in m and "short" not in m for m in missing)
    assert all(list(frames[k].columns) == MIXED and frames[k].index.equals(INDEX) for k in NEW)
    buy = frames["insider_buy_value_90d"]
    assert buy.loc["2019-02-12", "alpaca:AAA@2015"] == 0.0 and buy.loc["2019-02-13", "alpaca:AAA@2015"] == 1000.0     # usable the day after filing
    assert buy["alpaca:CCC@2015"].eq(0.0).all() and buy[["alpaca:SPY", "yahoo:ES=F"]].isna().all().all()             # none filed is 0, unmapped is NaN
    ratio = frames["short_volume_ratio"]
    assert np.isnan(ratio.loc["2019-02-01", "alpaca:AAA@2015"]) and ratio.loc["2019-02-04", "alpaca:AAA@2015"] == 0.1      # file of Friday, usable Monday
    assert ratio[["alpaca:SPY", "yahoo:ES=F", "alpaca:CCC@2015"]].isna().all().all()
    interest = frames["short_interest"]["alpaca:AAA@2015"]
    assert interest.dropna().eq(5000.0).all() and interest.index[interest.notna()][0] > pd.Timestamp("2019-03-08", tz="UTC")     # after publication


def test_a_look_ahead_cut_leaves_earlier_values_unchanged(net):
    net.fill()
    full, _ = ii.build(MIXED, INDEX, "1d")
    for cut in (8, 15, 30):
        short, _ = ii.build(MIXED, INDEX[:cut], "1d")
        for key in NEW:
            assert np.allclose(full[key].iloc[:cut].to_numpy(), short[key].to_numpy(), equal_nan=True), (key, cut)


def test_a_failing_source_is_named_and_never_fails_the_run(net, monkeypatch):
    net.fill()

    def broken(*args, **kwargs):
        raise ConnectionError("down")
    monkeypatch.setattr(si, "insider_activity", broken)
    frames, missing = ii.build(MIXED, INDEX, "1d")
    assert not any(k in frames for k in si.FRAMES) and "short_volume_ratio" in frames
    assert any(m.startswith("insider_transactions: ConnectionError") for m in missing)
    monkeypatch.setattr(fs, "short_activity", broken)
    frames, missing = ii.build(MIXED, INDEX, "1d")
    assert not any(k in frames for k in NEW) and any(m.startswith("short_activity: ConnectionError") for m in missing)


def test_the_forward_path_degrades_to_missing_on_a_network_failure_or_no_contact_address(net, monkeypatch):
    net.fill(["0000000001", "0000000003"])                 # BBB has no insider table yet, so a forward step tries to build it
    asked = len(net.sec)

    def down(url):
        raise ConnectionError("down")
    monkeypatch.setattr(si, "_get_bytes", down)
    monkeypatch.setattr(fs, "fetch_text", down)
    later = pd.bdate_range("2019-02-01", "2019-04-30", tz="UTC")                   # bars past the cached files: a forward step asks FINRA for more
    frames, missing = ii.build(MIXED, later, "1d", refresh=True)
    assert any(m.startswith("insider_transactions refresh: ConnectionError") for m in missing)
    assert any(m.startswith("short_activity refresh: ConnectionError") for m in missing)
    assert frames["insider_buy_value_90d"].loc["2019-02-13", "alpaca:AAA@2015"] == 1000.0 and frames["insider_buy_value_90d"]["alpaca:BBB@2015"].isna().all()
    assert frames["short_volume_ratio"].loc["2019-02-04", "alpaca:AAA@2015"] == 0.1          # the cached files still serve

    monkeypatch.setattr(si, "_get_bytes", se.www_get_bytes)             # the real network function, with no contact address set
    monkeypatch.setattr(se.paths, "load_env", lambda *a, **k: None)
    monkeypatch.delenv(se.CONTACT_ENV, raising=False)
    problems = ii.refresh_insiders(["alpaca:AAA@2015", "alpaca:BBB@2015"], max_age_hours=0.0)
    assert len(problems) == 1 and problems[0].startswith("insider_transactions refresh: RuntimeError") and len(net.sec) == asked
    assert ii.refresh_insiders(["alpaca:AAA@2015"], max_age_hours=1e9) == []                # fresh enough: nothing to fetch, so no contact address needed


def test_only_the_inputs_a_signal_names_reach_the_sandbox(net):
    net.fill()
    frames, _ = ii.build(MIXED, INDEX, "1d")
    features = {"open": frames["short_interest"], "context": frames["short_interest"], "calendar": frames["short_interest"], **frames}
    sent = generated.sent_features('a = features["insider_buy_value_90d"]; b = features.get("short_days_to_cover")', features)
    assert set(sent) == {*generated.ALWAYS_SENT, "insider_buy_value_90d", "short_days_to_cover"} - {"high", "low"}
    assert set(generated.sent_features("x = 1", features)) == {"open", "context", "calendar"}


def test_the_new_effects_are_offered_only_where_the_input_exists():
    from mqlab.sources._sec_cik_2015 import CIK_2015
    stocks = [f"alpaca:{s}" for s in list(CIK_2015)[:120]]
    universes = {"alpaca/sp500_2015": {"instruments": stocks, "interval": "1d", "market_type": "equity"},
                 "alpaca/sec_only": {"instruments": stocks, "interval": "1d", "market_type": "equity", "inputs": ["earnings_day", "sec_fundamentals"]},
                 "alpaca/short_only": {"instruments": stocks, "interval": "1d", "market_type": "equity", "inputs": ["short_activity"]},
                 "yahoo/mega": {"instruments": [f"yahoo:S{i}" for i in range(120)], "interval": "1d", "market_type": "equity", "inputs": []},
                 "alpaca/intraday": {"instruments": stocks, "interval": "1h", "market_type": "equity"}}
    cited = {"insider_purchases": "Lakonishok and Lee (2001), 'Are insider trades informative?', Review of Financial Studies 14(1)",
             "opportunistic_insider_trades": "Cohen, Malloy and Pomorski (2012), 'Decoding inside information', Journal of Finance 67(3)",
             "informed_short_selling": "Boehmer, Jones and Zhang (2008), 'Which shorts are informed?', Journal of Finance 63(2)",
             "short_interest": "Desai, Ramesh, Thiagarajan and Balachandran (2002), 'An investigation of the informational role of short interest in the "
                               "Nasdaq market', Journal of Finance 57(5)",
             "days_to_cover": "Hong, Li, Ni, Scheinkman and Yan (2016), 'Days to cover and stock returns', NBER Working Paper 21166"}
    assert {e["key"]: e["citation"] for e in literature.EFFECTS if e["key"] in cited} == cited
    assert "aggregate insider buying" in next(e["claim"] for e in literature.EFFECTS if e["key"] == "opportunistic_insider_trades")
    fits = {k: [u for u, spec in universes.items() if literature.fits(e, spec)] for k, e in ((e["key"], e) for e in literature.EFFECTS if e["key"] in cited)}
    assert fits["insider_purchases"] == fits["opportunistic_insider_trades"] == ["alpaca/sp500_2015"]
    assert fits["informed_short_selling"] == fits["short_interest"] == fits["days_to_cover"] == ["alpaca/sp500_2015", "alpaca/short_only"]
