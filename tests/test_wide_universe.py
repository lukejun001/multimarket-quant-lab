"""The universe of every S&P 500 member at the end of 2015 (and the 2018 list it replaced): dated symbols, the
companies that stopped trading, the series this lab cuts, and how a universe of hundreds reaches a model, the luck
adjustment and a forward test. Offline."""
import json

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters, pipeline
from mqlab.adapters import _index_members as members
from mqlab.adapters.alpaca import Alpaca
from mqlab.costs import CostModel
from mqlab.engines import vector
from mqlab.experiments import literature, novelty, proposers, workflow


@pytest.fixture
def alpaca():
    return adapters.get("alpaca")


def universe():
    symbols = Alpaca.research_universes["sp500_2015"]["symbols"]
    return {"instruments": [f"alpaca:{s}" for s in symbols], "interval": "1d", "start": "2016-01-01", "end": "2026-11-01", "market_type": "equity",
            "has_funding": False, "note": Alpaca.research_universes["sp500_2015"]["note"]}


def test_a_dated_symbol_is_the_company_that_had_the_ticker_then(alpaca):
    assert Alpaca.as_of("FB@2018") == ("FB", "2018-12-31") and Alpaca.as_of("BRK.B@2018") == ("BRK.B", "2018-12-31") and Alpaca.as_of("SPY") == ("SPY", None)
    for wrong in ("FB@18", "@2018", "FB@last"):
        with pytest.raises(ValueError):
            Alpaca.as_of(wrong)
    inst = alpaca.instrument("FB@2018")
    assert inst.id == "alpaca:FB@2018" and inst.base == "FB" and inst.meta["ticker_as_of"] == "2018-12-31" and inst.market_type.value == "equity"
    assert workflow.asset_key("alpaca:AAPL@2018") == workflow.asset_key("yahoo:AAPL") == "ticker:AAPL"      # one asset for the luck adjustment


def test_the_list_is_the_whole_index_of_2015_including_what_later_disappeared(alpaca):
    symbols = Alpaca.research_universes["sp500_2015"]["symbols"]
    assert Alpaca.research_universes["sp500_2015"]["start"] == "2016-01-01" and "sp500_2018" not in Alpaca.research_universes
    assert len(symbols) == 502 == len(set(symbols)) == len(members.UNIVERSE_2015) and all("@20" in s for s in symbols)
    for kept in ("CELG@2015", "RHT@2015", "FB@2015", "ANTM@2015", "BRK.B@2015", "AAPL@2015",     # bought, failed, renamed, unchanged
                 "EMC@2015", "MON@2015", "TWX@2015", "BBBY@2015", "CHK@2015",                                             # gone before 2019, or bankrupt later
                 "AABA@2017", "KDP@2018", "DLPH@2015", "BHI@2015"):                                                       # named by a later ticker in the source
        assert kept in symbols, kept
    assert len(members.MEMBERS_2018) == 505 == len(set(members.MEMBERS_2018))                   # the list it replaced is kept: three ideas were judged on it
    known = set(symbols) | {f"{t}@2018" for t in members.MEMBERS_2018}
    assert set(members.ENDED) <= known and set(members.CUT) <= known and not set(members.ENDED) & set(members.CUT)
    in_universe = [s for s in symbols if s in members.ENDED]
    assert 80 <= len(in_universe) <= 130 and 15 <= sum(1 for s in symbols if s in members.CUT) <= 30
    assert all("2016-01-04" < day < "2026-10-30" for day in list(members.ENDED.values()) + list(members.CUT.values()))
    assert not alpaca.quotable("CELG@2015") and not alpaca.quotable("DOW@2015") and not alpaca.quotable("DWDP@2018")
    assert alpaca.quotable("AAPL@2015") and alpaca.quotable("AAPL@2018") and alpaca.quotable("SPY")


def test_a_series_alpaca_stitches_wrongly_stops_on_its_last_good_day(alpaca, monkeypatch):
    days = pd.date_range("2019-05-20", "2019-06-10", freq="B", tz="UTC")
    wrong = pd.DataFrame({"open": 30.0, "high": 31.0, "low": 29.0, "close": [30.0] * 10 + [76.0] * (len(days) - 10), "volume": 1e6},
                         index=days + pd.Timedelta(hours=4))              # Alpaca stamps a daily bar at New York midnight
    monkeypatch.setattr(alpaca, "_bars", lambda symbol, timeframe, start, end, adjustment: wrong.copy())
    start, end = pd.Timestamp("2019-05-01", tz="UTC"), pd.Timestamp("2019-07-01", tz="UTC")
    for symbol in ("DWDP@2018", "DOW@2015"):                              # the same company under each list's name for it
        cut = alpaca.fetch(symbol, adapters.base.DataKind.BARS, start, end, "1d")
        assert cut.index[-1] == pd.Timestamp("2019-05-31", tz="UTC") and float(cut["close"].max()) == 30.0      # the false +149 % never arrives
    whole = alpaca.fetch("AAPL@2015", adapters.base.DataKind.BARS, start, end, "1d")
    assert whole.index[-1] == days[-1] and alpaca.history_end("AAPL@2015") is None and alpaca.history_end("DWDP") is None
    monkeypatch.setitem(members.BAD_BARS, "AAPL@2015", ["2019-05-28"])                              # one plainly wrong bar is left out, nothing else
    holed = alpaca.fetch("AAPL@2015", adapters.base.DataKind.BARS, start, end, "1d")
    assert len(holed) == len(whole) - 1 and pd.Timestamp("2019-05-28", tz="UTC") not in holed.index and "JWN@2015" in members.BAD_BARS


def test_a_company_that_stops_trading_is_paid_out_at_its_last_price():
    days = pd.date_range("2022-01-03", periods=6, freq="B", tz="UTC")
    prices = pd.DataFrame({"kept": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0], "bought": [20.0, 20.0, 22.0, np.nan, np.nan, np.nan]}, index=days)
    weights = pd.DataFrame({"kept": 0.0, "bought": 1.0}, index=days)             # the rule never notices the company has gone
    free = CostModel(fee_bps=0.0, half_spread_bps=0.0, slippage_bps=0.0, impact_coeff=0.0)
    res = vector.run_weights(prices, weights, free, capital=1000.0, lag=0)
    assert res.meta["positions_settled_at_series_end"] == 1
    assert res.equity.iloc[-1] == pytest.approx(1100.0)                           # +10 % to the last price, then cash: nothing lost, nothing invented


def test_costs_use_each_companys_own_measured_spread(alpaca):
    measured, symbols = members.MEASURED_HALF_SPREAD_BPS_DATED, Alpaca.research_universes["sp500_2015"]["symbols"]
    assert sum(1 for s in symbols if s in measured) >= 495 and all(0.05 < v < 200 for v in measured.values())
    assert members.UNMEASURED_HALF_SPREAD_BPS_DATED >= float(np.median(list(measured.values())))      # the unknown are costed as the wide ones
    assert measured["AAPL@2015"] == measured["AAPL@2018"] and measured["FB@2015"] == measured["FB@2018"]      # one company, one measurement
    model = alpaca.cost_model(alpaca.instrument("AAPL@2015"))
    assert model.half_spread_bps == measured["AAPL@2015"] and "MEASURED" in model.notes
    assert alpaca.cost_model(alpaca.instrument("SCG@2018")).half_spread_bps == members.UNMEASURED_HALF_SPREAD_BPS_DATED     # never traded in the sample


def test_a_model_is_shown_a_large_universe_as_a_count_and_asks_for_all_of_it():
    big, small = universe(), {"instruments": ["alpaca:SPY", "alpaca:QQQ"], "interval": "1d", "start": "2016-01-01", "end": "2026-11-01", "market_type": "etf", "has_funding": False}
    assert proposers.shown_instruments(small["instruments"]) == small["instruments"]
    shown = proposers.shown_instruments(big["instruments"])
    assert isinstance(shown, str) and shown.startswith("502 instruments") and '"all"' in shown
    brief = proposers.lab_brief({"alpaca/sp500_2015": big, "alpaca/pair": small})
    assert brief.count("@2018") < 12 and "later bought, merged or delisted" in brief and "alpaca:QQQ" in brief
    assert "A column can stop part-way through the history" in proposers.CONTRACT
    ok = proposers.check_proposal({"title": "t", "reason": "r", "universe": "alpaca/sp500_2015", "instruments": "all"}, {"alpaca/sp500_2015": big}, set())
    assert ok["instruments"] == big["instruments"]
    with pytest.raises(ValueError) as wrong:
        proposers.check_proposal({"title": "t", "reason": "r", "universe": "alpaca/sp500_2015", "instruments": ["alpaca:NOPE"]}, {"alpaca/sp500_2015": big}, set())
    assert len(str(wrong.value)) < 500                                             # the correction does not recite 504 ids
    hypothesis = proposers.to_hypothesis({**ok, "published_effect": None}, {"alpaca/sp500_2015": big}, "llm-code")
    assert len(hypothesis["spec"]["instruments"]) == 502
    prompt = proposers.coding_prompt(hypothesis, reply="block")
    assert "502 instruments (the columns of prices)" in prompt and prompt.count("@2018") <= 6
    assert len(novelty.describe("t", "r", big["instruments"], "1d").split()) < 12 and "alpaca:SPY" in novelty.describe("t", "r", small["instruments"], "1d")


def test_effects_that_need_breadth_are_offered_only_where_there_is_breadth():
    broad = [e for e in literature.EFFECTS if e["needs"].get("min_instruments", 0) >= 100]
    assert len(broad) >= 8 and all(e["key"] in literature.KEYS and e["citation"] and e["claim"] for e in broad)
    forty = {"instruments": [f"alpaca:S{i}" for i in range(40)], "interval": "1d", "market_type": "equity"}
    assert all(literature.fits(e, universe()) for e in broad) and not any(literature.fits(e, forty) for e in broad)
    assert not any(literature.fits(e, {**universe(), "interval": "1h"}) for e in broad)


def test_a_forward_test_quotes_a_sample_of_a_large_universe_and_skips_the_dead(alpaca, monkeypatch):
    big = universe()["instruments"]
    sample = pipeline._quote_sample(big)
    assert len(sample) == 12 == len(set(sample)) and set(sample) <= set(big)
    assert all(alpaca.quotable(adapters.split_id(i)[1]) for i in sample)
    assert pipeline._quote_sample(["alpaca:SPY", "alpaca:CELG@2018", "alpaca:EMC@2015", "alpaca:QQQ"]) == ["alpaca:SPY", "alpaca:QQQ"]
    asked = []

    def quote(symbol):
        asked.append(symbol)
        return {"bid": 99.0, "ask": 101.0, "ts": "now", "source": "book"}
    monkeypatch.setattr(alpaca, "live_quote", quote)
    assert pipeline._waiting_for_market(big) == "" and len(asked) == 12             # not 504 requests every quarter of an hour
    monkeypatch.setattr(alpaca, "live_quote", lambda symbol: {"bid": 99.0, "ask": 101.0, "ts": "then", "source": "last_bar"})
    assert "waiting for the market to open" in pipeline._waiting_for_market(big)


def test_the_luck_bar_depends_on_the_number_of_trials_and_the_length_of_the_sample_only():
    from mqlab import metrics
    assert workflow.luck_bar_variance(1001) == pytest.approx(0.001)

    def bar(trials, periods):                    # the annual Sharpe the best of `trials` skill-less daily rules is expected to show
        return metrics.expected_max_sharpe(trials, workflow.luck_bar_variance(periods)) * 252 ** 0.5
    assert bar(1, 1000) == 0.0                                                    # one rule, nothing to select from
    assert 1.1 < bar(127, 1005) < 1.4                                             # the wide stock universe on the day it opened (from 2019)
    assert 0.95 < bar(145, 1389) < 1.2                                            # and from 2016
    assert bar(127, 4000) < bar(127, 1000) < bar(500, 1000)                       # more history lowers it, more trials raise it
    hourly = metrics.expected_max_sharpe(127, workflow.luck_bar_variance(1005 * 7)) * (252 * 7) ** 0.5
    assert hourly == pytest.approx(bar(127, 1005), rel=0.01)                      # the same years in smaller bars: the same annual bar


def test_the_member_file_says_where_the_list_came_from():
    text = (members.__doc__ or "")
    assert "fja05680/sp500" in text and "2018-12-24" in text and "not the index provider's own record" in text
    json.dumps(members.CUT)
