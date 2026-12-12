"""What ideas are given to work with and where they may look: the calendar features, the published effects, the two
gates on research universes, and replication on unseen data. Offline, except the test marked live."""
import json

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, calendar_features as cal, pipeline
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel
from mqlab.engines.vector import run_weights
from mqlab.experiments import generated, literature, proposers

FOMC = [{"date": "2025-09-17", "scheduled": True, "label": ""}, {"date": "2025-10-29", "scheduled": True, "label": ""},
        {"date": "2025-08-22", "scheduled": False, "label": "notation vote"}]


# ---- calendar ------------------------------------------------------------------------------------------------------
def test_trading_days_and_half_days_follow_the_exchange_rules():
    days = cal.trading_days("2021-12-20", "2022-01-05")
    assert pd.Timestamp("2021-12-24") not in days and pd.Timestamp("2021-12-31") in days         # Christmas on a Saturday closes Friday; New Year does not
    assert pd.Timestamp("2024-03-29") not in cal.trading_days("2024-03-25", "2024-04-02")         # Good Friday
    assert pd.Timestamp("2022-06-20") not in cal.trading_days("2022-06-13", "2022-06-24")         # Juneteenth, observed Monday, from 2022
    assert pd.Timestamp("2021-06-18") in cal.trading_days("2021-06-14", "2021-06-25")             # not a market holiday before that
    assert pd.Timestamp("2025-01-09") not in cal.trading_days("2025-01-06", "2025-01-10")         # the unscheduled closure for a state funeral
    assert [str(d.date()) for d in cal.half_days(cal.trading_days("2024-01-01", "2024-12-31"))] == ["2024-07-03", "2024-11-29", "2024-12-24"]
    assert len(cal.half_days(cal.trading_days("2020-07-01", "2020-07-10"))) == 0                  # 3 July 2020 was the holiday itself


def test_the_fed_calendar_pages_are_parsed_and_unscheduled_meetings_are_marked():
    current = ('<h4><a>2026 FOMC Meetings</a></h4><div class="fomc-meeting__month col"><strong>January</strong></div>\n'
               '<div class="fomc-meeting__date col">27-28</div><div class="fomc-meeting--shaded fomc-meeting__month c"><strong>Apr/May</strong></div>'
               '<div class="fomc-meeting__date col">30-1*</div><div class="fomc-meeting__month col"><strong>August</strong></div>'
               '<div class="fomc-meeting__date col">22 (notation vote)</div>')
    assert cal.parse_fomc(current) == [{"date": "2026-01-28", "scheduled": True, "label": "January 27-28 2026"},
                                       {"date": "2026-05-01", "scheduled": True, "label": "Apr/May 30-1* 2026"},
                                       {"date": "2026-08-22", "scheduled": False, "label": "August 22 (notation vote) 2026"}]
    old = "<h5>January 28-29 Meeting - 2020</h5><h5>March 15 (unscheduled) Meeting - 2020</h5><h5>March 17-18 (cancelled) Meeting - 2020</h5><h5>Jul/Aug 31-1 Meeting - 2018</h5>"
    assert [(m["date"], m["scheduled"]) for m in cal.parse_fomc(old, 2020)] == [("2020-01-29", True), ("2020-03-15", False), ("2020-03-18", False)]


def test_calendar_columns_on_intraday_bars_are_measured_at_the_bar_close():
    index = pd.date_range("2025-09-17 13:30", "2025-09-17 19:45", freq="15min", tz="UTC")           # one full session, 09:30-16:00 New York
    f = cal.calendar_frame(index, "15m", FOMC)
    assert list(f.columns) == list(cal.COLUMNS) and f["us_session"].eq(1).all() and f["day_of_week"].eq(2).all()
    assert (f["minutes_since_open"].iloc[0], f["minutes_to_close"].iloc[0], f["minutes_to_close"].iloc[-1]) == (15.0, 375.0, 0.0)
    assert f["fomc_day"].eq(1).all() and f["trading_days_to_fomc"].eq(0).all()
    assert f["fomc_statement_out"].tolist() == [0.0] * 18 + [1.0] * 8                              # out from the bar that starts at 14:00
    assert f["opex_week"].eq(1).all() and f["opex_day"].eq(0).all()                                # expiry is the Friday of that week
    weekend = cal.calendar_frame(pd.date_range("2025-09-20 14:00", periods=3, freq="1h", tz="UTC"), "1h", FOMC)     # a market that never closes
    assert weekend["us_session"].eq(0).all() and weekend["minutes_to_close"].isna().all() and weekend["fomc_day"].eq(0).all()
    half = cal.calendar_frame(pd.DatetimeIndex(["2024-11-29 17:45", "2024-11-29 18:00"], tz="UTC"), "15m", FOMC)   # 12:45 and 13:00 on a half day
    assert half["us_session"].tolist() == [1.0, 0.0] and half["minutes_to_close"].iloc[0] == 0.0 and half["half_day"].eq(1).all()
    assert half["session_last_bar"].tolist() == [1.0, 0.0]
    assert f["session_first_bar"].tolist() == [1.0] + [0.0] * 25 and f["session_last_bar"].tolist() == [0.0] * 25 + [1.0]
    hourly = cal.calendar_frame(pd.date_range("2025-09-17 13:00", periods=7, freq="1h", tz="UTC"), "1h", FOMC)     # Alpaca's hourly bars start on the hour
    assert hourly["us_session"].eq(1).all()                                                                         # no row outside the session
    assert hourly["session_first_bar"].tolist() == [1.0] + [0.0] * 6 and hourly["session_last_bar"].tolist() == [0.0] * 6 + [1.0]


def test_calendar_columns_on_daily_bars_use_the_trading_date():
    index = pd.DatetimeIndex(["2025-09-16", "2025-09-17", "2025-09-18", "2025-09-19", "2025-09-30", "2025-10-01"], tz="UTC")
    f = cal.calendar_frame(index, "1d", FOMC)
    assert f["fomc_day"].tolist() == [0, 1, 0, 0, 0, 0] and f["fomc_statement_out"].tolist() == [0, 1, 0, 0, 0, 0]
    assert f["trading_days_to_fomc"].tolist()[:3] == [1.0, 0.0, 29.0] and f["opex_day"].tolist() == [0, 0, 0, 1, 0, 0]
    assert f["triple_witching"].tolist() == [0, 0, 0, 1, 0, 0] and f["quarter_end"].tolist() == [0, 0, 0, 0, 1, 0]
    assert f["trading_days_to_month_end"].iloc[4] == 0 and f["trading_day_of_month"].iloc[5] == 1 and f["minutes_to_close"].isna().all()
    no_fed = cal.calendar_frame(index, "1d", [])
    assert no_fed["opex_day"].sum() == 1                                                            # the rest of the calendar needs no download


@pytest.mark.live
def test_the_calendar_matches_the_real_trading_days_and_the_fed_publishes_eight_meetings_a_year():
    real = Lab().history("alpaca:SPY", "bars", "2016-01-01", "2026-11-01", "1d").index.tz_localize(None)
    mine = cal.trading_days(real.min(), real.max())
    assert len(real) > 2700 and list(real.difference(mine)) == [] and list(mine.difference(real)) == []
    meetings = [m for m in cal.fomc_meetings(refresh=True) if m["scheduled"]]
    per_year = pd.Series([m["date"][:4] for m in meetings]).value_counts()
    assert per_year.loc[[str(y) for y in range(2016, 2027) if y != 2020]].eq(8).all() and per_year["2020"] == 7
    assert "2018-12-19" in {m["date"] for m in meetings}


# ---- costs ---------------------------------------------------------------------------------------------------------
def test_market_impact_is_measured_against_a_days_volume_not_one_bars():
    index = pd.date_range("2024-01-02 14:30", periods=4, freq="15min", tz="UTC", name="ts")
    prices = pd.DataFrame({"X": [100.0] * 4}, index=index)
    volumes = pd.DataFrame({"X": [10_000.0] * 4}, index=index)                                     # $1M traded per bar
    model = CostModel(impact_coeff=0.1, max_participation=1.0)
    per_bar = run_weights(prices, prices * 0 + 1.0, model, volumes=volumes, capital=10_000.0, lag=0)
    per_day = run_weights(prices, prices * 0 + 1.0, model, volumes=volumes, capital=10_000.0, lag=0, bars_per_day=25.0)
    assert per_bar.costs["spread_slippage_impact"] == pytest.approx(10_000 * 0.1 * np.sqrt(0.01), rel=0.02)
    assert per_day.costs["spread_slippage_impact"] == pytest.approx(per_bar.costs["spread_slippage_impact"] / 5.0, rel=0.02)      # sqrt(25)
    assert generated.limits(50_000) == (45.0, generated.MAX_BYTES, "512m") and generated.limits(200_000)[0] == 180.0 and generated.limits(10 ** 9)[0] == 900.0


# ---- gates on where ideas may look ----------------------------------------------------------------------------------
class _Venue:
    session_hours = 24.0

    def __init__(self, closes, per_side_bps):
        self.closes, self.per_side_bps = closes, per_side_bps

    def fetch(self, symbol, kind, start, end, interval):
        return pd.DataFrame({"close": self.closes}, index=pd.date_range("2026-01-01", periods=len(self.closes), freq="1h", tz="UTC"))

    def instrument(self, symbol):
        return symbol

    def cost_model(self, instrument):
        return CostModel(half_spread_bps=self.per_side_bps)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "any")                 # the working lab.toml narrows these; the tests set their own
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "false")
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    yield lab
    lab.db.close()


def test_a_universe_is_closed_when_costs_are_large_against_its_moves_or_its_venue_is_shut(lab, monkeypatch):
    wiggle = [100.0 * (1 + 0.001 * (-1) ** i) for i in range(50)]                                  # every bar moves about 20 bp
    venues = {"cheap": _Venue(wiggle, 2.0), "dear": _Venue(wiggle, 10.0), "offshore": _Venue(wiggle, 1.0)}
    monkeypatch.setattr(pipeline.adapters, "get", lambda adapter_id: venues[adapter_id])
    everything = {f"{v}/hour": {"instruments": [f"{v}:A"], "interval": "1h"} for v in venues}
    monkeypatch.setattr(pipeline.workflow, "available_universes", lambda adapter_ids=None: everything)
    assert pipeline.cost_to_move(lab, everything["cheap/hour"]) == pytest.approx(2 * 2.0 / 20.0, rel=0.02)
    monkeypatch.setenv("MQLAB_RESEARCH_MAX_COST_TO_MOVE", "0.5")
    monkeypatch.setenv("MQLAB_ACCESS_CLOSED_VENUES", "offshore")
    open_, left_out = pipeline.research_universes(lab)
    reasons = {x["universe"]: x["reason"] for x in left_out}
    assert list(open_) == ["cheap/hour"] and open_["cheap/hour"]["cost_to_move"] == pytest.approx(0.2, rel=0.02)
    assert "a round trip costs 100% of a typical 1h move" in reasons["dear/hour"] and "offshore is not open to the account holder" in reasons["offshore/hour"]
    venues["cheap"].per_side_bps = 50.0
    assert list(pipeline.research_universes(lab)[0]) == ["cheap/hour"]                             # remembered for 12 hours, not measured again
    assert list(pipeline.research_universes(lab, refresh=True)[0]) == []
    monkeypatch.setenv("MQLAB_RESEARCH_MAX_COST_TO_MOVE", "0")
    assert sorted(pipeline.research_universes(lab)[0]) == ["cheap/hour", "dear/hour"]              # the limit is a setting; the closed venue stays closed


def test_a_universe_waits_until_enough_unpublished_history_has_been_recorded(lab, monkeypatch):
    class Recorder(_Venue):
        days = 3.0

        def recorded(self, symbol):
            return {"days": self.days, "coverage": 0.5}

    venue = Recorder([100.0, 101.0, 100.0], 1.0)
    monkeypatch.setattr(pipeline.adapters, "get", lambda adapter_id: venue)
    monkeypatch.setattr(pipeline.workflow, "available_universes", lambda adapter_ids=None: {"us/carry": {"instruments": ["us:P"], "interval": "1d", "min_recorded_days": 120}})
    open_, left_out = pipeline.research_universes(lab)
    assert open_ == {} and left_out[0]["reason"].startswith("1.5 of the 120 days of funding history")
    venue.days = 300.0
    assert list(pipeline.research_universes(lab)[0]) == ["us/carry"]


# ---- replication ---------------------------------------------------------------------------------------------------
def _idea_with_a_verdict(lab, reason, title="rule"):
    hid, _ = lab.db.add_hypothesis(source="pilot", family="trend", market_type="etf", title=title, rationale="r",
                                   spec={"instruments": ["x:A"], "strategy": "ts_momentum", "grid": {"lookback": [5]}, "interval": "1d", "start": "2025-01-01",
                                         "end": "2026-01-01", "title": title})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 5}, instruments=["x:A"], interval="1d",
                                start="2025-01-01", end="2026-01-01", status="ok", meta={})
    lab.db.add_verdict(hid, "inconclusive", reason, best_experiment_id=eid, n_trials=7, details={"best_test_sharpe": 2.0})
    return hid


def test_a_frozen_rule_run_once_on_unseen_data_decides_an_idea_held_back_only_by_luck(lab, monkeypatch):
    rng = np.random.default_rng(3)
    index = pd.date_range("2020-01-01", periods=400, freq="D", tz="UTC")
    steps = rng.normal(0.0, 0.01, 400)
    prices = pd.DataFrame({"x:A": 100.0 * np.cumprod(1.0 + steps)}, index=index)
    data = BacktestInputs(prices, None, None, {"x:A": CostModel()}, {"x:A": 1.0}, 365.0, "1d")
    monkeypatch.setattr(lab, "backtest_inputs", lambda *a, **k: data)
    luck = "positive walk-forward (Sharpe 2.00) but deflated Sharpe 0.10 is below 0.95 after 7 trials (not distinguishable from luck)"
    knows_tomorrow = pd.DataFrame({"x:A": np.sign(np.roll(steps, -2))}, index=index)               # traded a bar later, it is still right every day
    monkeypatch.setattr(pipeline, "_frozen_weights", lambda lab, config, d: knows_tomorrow)

    hid = _idea_with_a_verdict(lab, luck)
    with pytest.raises(ValueError, match="must not overlap"):
        pipeline.replicate(lab, hid, "2025-06-01", "2025-12-01")
    won = pipeline.replicate(lab, hid, "2020-01-01", "2021-02-04")
    assert won["replicated"] and won["t_stat"] > 2 and (won["verdict_before"], won["verdict"]) == ("inconclusive", "promising")
    assert won["reason"].startswith("replicated: the frozen rule, run once on 2020-01-01") and won["replications_run_before_this_one"] == 0
    latest = lab.db.latest_verdict(hid)
    assert latest["n_trials"] == 8 and latest["details"]["replication"]["days"] == 399 and latest["details"]["best_test_sharpe"] == 2.0
    assert lab.db.experiments(hid)[-1]["meta"]["replication"] is True                              # it is in the ledger and counts against later ideas

    other = _idea_with_a_verdict(lab, luck + "; only 30% of the 4 parameter sets made money out-of-sample (fragile to the setting)", "second")
    kept = pipeline.replicate(lab, other, "2020-01-01", "2021-02-04")
    assert kept["replicated"] and kept["verdict"] == "inconclusive" and "answers luck but not the rest" in kept["reason"]

    monkeypatch.setattr(pipeline, "_frozen_weights", lambda lab, config, d: -knows_tomorrow)
    lost = pipeline.replicate(lab, _idea_with_a_verdict(lab, luck, "third"), "2020-01-01", "2021-02-04")
    assert not lost["replicated"] and lost["verdict"] == "negative" and lost["reason"].startswith("did not replicate") and lost["replications_run_before_this_one"] == 2


# ---- published effects ------------------------------------------------------------------------------------------------
def test_proposals_start_from_published_effects_nobody_has_tested_here(lab):
    universes = {"alpaca/etfs_15m": {"instruments": ["alpaca:SPY", "alpaca:IWM"], "interval": "15m", "market_type": "etf", "start": "2016-01-01", "end": None, "has_funding": False},
                 "alpaca/large_stocks_1h": {"instruments": [f"alpaca:S{i}" for i in range(8)], "interval": "1h", "market_type": "equity", "start": "2019-01-01", "end": None, "has_funding": False}}
    assert len({e["key"] for e in literature.EFFECTS}) == len(literature.EFFECTS) and all(e["citation"] and e["claim"] for e in literature.EFFECTS)
    open_ = {e["key"]: e for e in literature.untested(lab.db, universes)}
    assert "market_intraday_momentum" not in open_ and "hedging_demand_intraday_momentum" not in open_       # ideas 122 and 123 covered them
    assert open_["pre_fomc_drift"]["universes"] == ["alpaca/etfs_15m"] and open_["beta_earned_overnight"]["universes"] == ["alpaca/large_stocks_1h"]
    assert set(open_["residual_reversal_statistical_arbitrage"]["universes"]) == {"alpaca/large_stocks_1h"}     # two ETFs are too few for it
    assert literature.untested(lab.db, {"x/coins": {"instruments": ["x:B"], "interval": "1h", "market_type": "crypto_spot"}}) == []
    prompt = proposers.proposal_prompt({}, [], list(open_.values()))
    assert "PUBLISHED EFFECTS NOT YET TESTED HERE" in prompt and "Lucca and Moench (2015)" in prompt and '"published_effect"' in prompt
    assert "PUBLISHED EFFECTS" not in proposers.proposal_prompt({}, [], [])

    base = {"title": "Drift before the Fed", "reason": "why", "universe": "alpaca/etfs_15m", "instruments": ["alpaca:SPY"]}
    ok = proposers.check_proposal({**base, "published_effect": "pre_fomc_drift"}, universes, set(), list(open_.values()))
    spec = proposers.to_hypothesis(ok, universes, "llm-code")["spec"]
    assert spec["published_effect"] == "pre_fomc_drift" and spec["published_effect_source"].startswith("Lucca and Moench (2015)")
    assert "published_effect" not in proposers.check_proposal({**base, "published_effect": None}, universes, set(), list(open_.values()))
    for wrong, why in (("made_up_effect", "must be null or one of"), ("market_intraday_momentum", "already been tested"), ("beta_earned_overnight", "needs one of")):
        with pytest.raises(ValueError, match=why):
            proposers.check_proposal({**base, "published_effect": wrong}, universes, set(), list(open_.values()))
    first, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title=ok["title"], rationale="r", spec=spec)
    assert "pre_fomc_drift" not in {e["key"] for e in literature.untested(lab.db, universes)}                 # once tried, it leaves the list
    assert json.dumps(literature.covered(lab.db)["pre_fomc_drift"]) == "[1]"
    # an attempt whose code never traded has tested nothing: the effect is offered again, twice at most
    lab.db.add_verdict(first, "inconclusive", "no parameter set traded at least 10 times; nothing to judge", details={"thresholds": {}})
    assert "pre_fomc_drift" in {e["key"] for e in literature.untested(lab.db, universes)} and literature.covered(lab.db)["pre_fomc_drift"] == []
    second, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title="Drift again", rationale="r",
                                      spec={**spec, "rationale": "a second try"})
    lab.db.add_experiment(second, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=["alpaca:SPY"], interval="15m",
                          start=None, end=None, status="rejected", error="look-ahead", meta={"attempt": 1, "code_path": "experiments/generated/x.py"})
    lab.db.add_verdict(second, "error", "the code failed")
    assert "pre_fomc_drift" not in {e["key"] for e in literature.untested(lab.db, universes)}
    assert literature.attempts(lab.db)["pre_fomc_drift"] == {"tested": [], "unjudged": [first, second]}
    lab.db.add_verdict(second, "inconclusive", "not distinguishable from luck", details={"best_params": {}})   # judged after all
    assert literature.covered(lab.db)["pre_fomc_drift"] == [second]
