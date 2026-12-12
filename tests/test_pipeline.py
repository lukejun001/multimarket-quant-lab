"""The pipeline: ideate -> test -> promote -> paper -> status. Offline tests cover the bookkeeping and the review
statistics on a throwaway database; the live test walks one real idea through every stage on real Binance data and
live quotes, with simulated fills only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, pipeline
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel

BTC, ETH = "binance_spot:BTCUSDT", "binance_spot:ETHUSDT"
SPEC = {"instruments": [BTC, ETH], "strategy": "ts_momentum", "grid": {"lookback": [60]}, "interval": "1d", "start": "2024-01-01", "end": "2026-11-01"}
IDEA = {"source": "template", "family": "trend", "market_type": "crypto_spot", "title": "offline idea", "rationale": "test", "spec": SPEC}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    yield lab
    lab.db.close()


def _deployment(lab, returns, mean=0.001, std=0.01):
    hid, _ = lab.db.add_hypothesis(**IDEA)
    did = lab.db.add_deployment(hid, account="acct", capital=100_000.0, config={}, baseline={"mean_per_period": mean, "std_per_period": std, "periods_per_year": 365.0, "test_sharpe": 1.9})
    equity = 100_000.0
    for day, r in enumerate(returns):
        equity *= 1.0 + r
        assert lab.db.add_paper_mark(did, bar=f"2026-01-{day + 1:02d}", equity=equity, cash=equity, positions={}, n_fills=0, fees=1.0)
    return lab.db.deployments()[0]


def test_review_waits_for_enough_marks_before_judging_a_forward_test(lab):
    out = pipeline.review(lab, _deployment(lab, [0.01] * 5))
    assert out["state"] == "too_early" and out["marks"] == 5 and out["fees"] == 5.0
    assert out["forward_return"] == pytest.approx(1.01 ** 5 - 1)


def test_review_flags_a_forward_test_far_below_its_backtest_and_passes_one_in_line(lab):
    rng = np.random.default_rng(7)
    bad = pipeline.review(lab, _deployment(lab, list(rng.normal(-0.01, 0.01, 25))))        # backtest promised +0.1 % a bar
    assert bad["state"] == "underperforming" and bad["z_vs_backtest"] < -2
    lab.db.conn.execute("DELETE FROM paper_marks")
    lab.db.conn.execute("DELETE FROM deployments")
    good = pipeline.review(lab, _deployment(lab, list(rng.normal(0.001, 0.01, 25))))
    assert good["state"] == "tracking" and abs(good["z_vs_backtest"]) < 2


def test_a_bar_is_marked_once_and_status_reports_the_funnel(lab):
    d = _deployment(lab, [0.0, 0.0])
    assert lab.db.add_paper_mark(d["id"], bar="2026-01-01", equity=1.0, cash=1.0, positions={}, n_fills=0, fees=0.0) is False   # same bar: ignored
    lab.db.add_verdict(d["hypothesis_id"], "promising", "test", n_trials=1)
    hid2, _ = lab.db.add_hypothesis(**{**IDEA, "title": "second", "spec": {**SPEC, "grid": {"lookback": [30]}}})
    st = pipeline.status(lab)
    assert st["ideas"] == 2 and st["untested"] == 1 and st["verdicts"] == {"promising": 1}
    assert st["by_source"] == {"template": {"promising": 1, "untested": 1}}
    assert st["forward_tests"]["active"] == 1 and st["forward_tests"]["deployments"][0]["marks"] == 2
    assert lab.db.prior_results()[0]["forward_test"] == {"status": "active", "marks": 2, "return": 0.0}     # proposers see forward results
    pipeline.stop(lab, d["id"])
    after = pipeline.status(lab)["forward_tests"]
    assert (after["active"], after["stopped"]) == (0, 1) and pipeline.paper(lab)["steps"] == []          # a stopped test is never stepped


def test_promote_refuses_an_idea_with_nothing_tested_to_freeze(lab):
    hid, _ = lab.db.add_hypothesis(**IDEA)
    out = pipeline.promote(lab, [hid])
    assert out["promoted"] == [] and "no tested parameter set" in out["skipped"][0]["reason"]
    assert pipeline.promote(lab)["skipped"][0]["reason"].startswith("nothing to promote")
    idle = pipeline.paper(lab)                                                          # no deployments: a no-op
    assert idle["active_deployments"] == 0 and idle["steps"] == []


def test_a_forming_bar_never_drives_a_forward_step():
    now = pd.Timestamp("2026-06-10 12:00", tz="UTC")
    index = pd.date_range("2026-06-01", "2026-06-10", freq="D", tz="UTC")              # the last daily bar opened 12 hours ago
    prices = pd.DataFrame({"a": np.arange(len(index), dtype=float) + 1}, index=index)
    data = BacktestInputs(prices, prices * 10, None, {"a": CostModel()}, {"a": 1.0}, 365.0, "1d")
    done = pipeline._completed(data, "1d", now)
    assert done.prices.index[-1] == pd.Timestamp("2026-06-09", tz="UTC") and len(done.volumes) == len(done.prices) == 9
    assert len(pipeline._completed(data, "3d", now).prices) == 10                        # unknown interval: left alone


def test_a_forward_step_waits_for_a_closed_market_and_never_runs_twice_at_once(lab, monkeypatch):
    """Outside the session a stock has no price to fill at but its last close, so the step waits and leaves the bar
    unhandled; a market that never closes is not asked. And while one process is stepping, a second does nothing."""
    quotes = {"closed": {"bid": 99.9, "ask": 100.1, "source": "last_bar"}, "open": {"bid": 99.9, "ask": 100.1, "source": "book"}}

    class Venue:
        def __init__(self, hours, state):
            self.session_hours, self.state = hours, state

        def live_quote(self, symbol):
            return quotes[self.state]

    venues = {"stocks": Venue(6.5, "closed"), "crypto": Venue(24.0, "closed")}
    monkeypatch.setattr(pipeline.adapters, "get", lambda adapter_id: venues[adapter_id])
    assert "waiting for the market to open: stocks:A" in pipeline._waiting_for_market(["crypto:X", "stocks:A"])
    assert pipeline._waiting_for_market(["crypto:X"]) == ""                              # never closes: its quote is not asked for
    venues["stocks"].state = "open"
    assert pipeline._waiting_for_market(["crypto:X", "stocks:A"]) == ""

    hid, _ = lab.db.add_hypothesis(**IDEA)
    lab.db.add_verdict(hid, "promising", "test", n_trials=1)                             # else the risk rules demote it after the step
    venues["stocks"].state = "closed"
    lab.db.add_deployment(hid, account="acct", capital=100_000.0, baseline={}, config={"kind": "builtin", "interval": "1d", "instruments": ["stocks:A"]})
    step = pipeline.paper(lab)["steps"][0]
    assert step["acted"] is False and step["waiting"] is True and "waiting for the market to open" in step["reason"]
    from mqlab.paper import PaperBroker
    assert PaperBroker("acct").state["last_bar"] == {} and lab.db.paper_marks(lab.db.deployments()[0]["id"]) == []   # nothing was marked handled

    with pipeline._one_stepper() as mine:
        assert mine is True
        second = pipeline.paper(lab)                                                     # as the scheduled step would find it mid-research-run
        assert second["steps"] == [] and "another forward step is running" in second["skipped"]
    assert "skipped" not in pipeline.paper(lab)                                          # released: the next one steps again


def test_the_daily_run_calls_no_model_when_the_sandbox_is_down(lab, tmp_path, monkeypatch):
    from mqlab import llm
    from mqlab.experiments import generated
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_FREE_MODELS", "a:works")
    asked = []
    monkeypatch.setattr(llm, "describe", lambda spec=None: asked.append(spec) or {"ok": True})

    def down():
        raise generated.SandboxError("Docker is unavailable")
    monkeypatch.setattr(generated, "ensure_image", down)
    out = pipeline.daily(lab)
    assert out["ok"] is False and out["ran"] is False and "Docker" in out["reason"] and asked == []
    assert "last_success" not in __import__("json").loads((tmp_path / "data" / "research" / "daily.json").read_text(encoding="utf-8"))


def test_ideate_rejects_unknown_proposers_and_universes(lab):
    with pytest.raises(ValueError, match="proposer"):
        pipeline.ideate(lab, "tarot")
    with pytest.raises(ValueError, match="universe"):
        pipeline.ideate(lab, "template", universe="nowhere/nothing")


def test_the_scheduled_run_falls_through_models_runs_every_hour_up_to_the_daily_limit_and_retries_after_a_failure(lab, tmp_path, monkeypatch):
    """Scheduled hourly: every call runs a few ideas until the day's limit is reached; a model whose allowance is used up
    is skipped; when no model answers the run reports failure so the next hour tries again."""
    from mqlab import llm
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_FREE_MODELS", "a:spent,b:works")
    monkeypatch.setenv("MQLAB_RESEARCH_IDEAS_PER_RUN", "2")
    monkeypatch.setenv("MQLAB_RESEARCH_MAX_IDEAS_PER_DAY", "5")
    answers = {"a:spent": {"ok": False, "error": "Free usage limit reached"}, "b:works": {"ok": True}}
    monkeypatch.setattr(llm, "describe", lambda spec=None: answers[spec])
    monkeypatch.setattr("mqlab.experiments.generated.ensure_image", lambda: None)
    calls = []

    def fake_run(lab, proposer, ideas, universe=None, capital=100_000.0, llm=None):
        calls.append((proposer, ideas, llm))
        return {"ideate": {"results": [{"hypothesis_id": 1, "verdict": "negative"}] * ideas, "notes": []}, "promote": {"promoted": []}}

    monkeypatch.setattr(pipeline, "run", fake_run)
    first = pipeline.daily(lab)
    assert first["ok"] and first["ran"] and first["llm"] == "b:works" and first["judged"] == 2
    assert first["asked_for"] == 2 and first["notes"] == []                                 # a round that produced nothing would say why here
    assert first["earlier_attempts"] == [{"llm": "a:spent", "error": "Free usage limit reached"}] and calls == [("code", 2, "b:works")]
    assert (first["judged_today"], first["runs_today"], first["limit_today"]) == (2, 1, 5)
    second, third = pipeline.daily(lab), pipeline.daily(lab)                                # the next two hourly calls
    assert (second["judged_today"], third["judged_today"], third["asked_for"], third["runs_today"]) == (4, 5, 1, 3)    # the last run is cut to fit the limit
    assert third["verdicts_today"] == ["negative"] * 5 and [c[1] for c in calls] == [2, 2, 1]
    full = pipeline.daily(lab)
    assert full["ok"] and full["ran"] is False and "limit is reached: 5 ideas judged in 3 run(s), limit 5" in full["reason"] and len(calls) == 3
    answers["b:works"] = {"ok": False, "error": "HTTP 429"}
    failed = pipeline.daily(lab, force=True)
    assert failed["ok"] is False and [a["llm"] for a in failed["attempts"]] == ["a:spent", "b:works"] and len(calls) == 3
    assert "try again" in failed["reason"] and failed["judged_today"] == 5
    monkeypatch.setattr(pipeline, "RUN_BUDGET_MINUTES", 0.0)                                # the first model used up the run's time
    slow = pipeline.daily(lab, force=True)
    assert [a["llm"] for a in slow["attempts"]] == ["a:spent", "b:works"] and "not tried" in slow["attempts"][1]["error"] and len(calls) == 3
    monkeypatch.setattr(pipeline, "RUN_BUDGET_MINUTES", 60.0)
    state = __import__("json").loads((tmp_path / "data" / "research" / "daily.json").read_text(encoding="utf-8"))
    state.update(day="2000-01-01", last_success="2000-01-01")                              # a new UTC day starts from zero
    (tmp_path / "data" / "research" / "daily.json").write_text(__import__("json").dumps(state), encoding="utf-8")
    answers["b:works"] = {"ok": True}
    fresh = pipeline.daily(lab)
    assert fresh["ran"] and (fresh["judged_today"], fresh["runs_today"], fresh["verdicts_today"]) == (2, 1, ["negative"] * 2)
    with pipeline._one_at_a_time(tmp_path / "data" / "research" / "run.lock") as mine:      # a run is still going (the hourly task, or one by hand)
        busy = pipeline.daily(lab)
    assert mine and busy["ran"] is False and "still going" in busy["reason"] and len(calls) == 4


def test_a_model_that_says_it_would_bill_is_left_alone_until_the_next_utc_day(lab, tmp_path, monkeypatch):
    """The owner's OpenCode balance is empty: 'billed from your balance' is a refusal. That model is not called again
    (not even the probe) that UTC day, other models still run, the memory survives the state being rewritten on success,
    and the model is asked again on the next day."""
    import json
    from mqlab import llm
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_FREE_MODELS", "oc:free,b:works")
    monkeypatch.setenv("MQLAB_RESEARCH_IDEAS_PER_RUN", "1")
    monkeypatch.setenv("MQLAB_RESEARCH_MAX_IDEAS_PER_DAY", "50")
    monkeypatch.setattr("mqlab.experiments.generated.ensure_image", lambda: None)
    probed, ran = [], []
    answers = {"oc:free": {"ok": False, "error": "Insufficient: this would be billed from your balance, which is empty"}, "b:works": {"ok": True}}
    monkeypatch.setattr(llm, "describe", lambda spec=None: probed.append(spec) or answers[spec])

    def fake_run(lab, proposer, ideas, universe=None, capital=100_000.0, llm=None):
        ran.append(llm)
        return {"ideate": {"results": [{"hypothesis_id": 1, "verdict": "negative"}] * ideas, "notes": []}, "promote": {"promoted": []}}
    monkeypatch.setattr(pipeline, "run", fake_run)
    path = tmp_path / "data" / "research" / "daily.json"

    first = pipeline.daily(lab)
    assert first["llm"] == "b:works" and probed == ["oc:free", "b:works"]
    assert "billed from your balance" in first["earlier_attempts"][0]["error"]
    second = pipeline.daily(lab)                                                       # skipped without any call, probe included
    assert probed == ["oc:free", "b:works", "b:works"] and ran == ["b:works", "b:works"]
    skip = second["earlier_attempts"][0]
    assert skip["llm"] == "oc:free" and "error" not in skip
    assert skip["skipped"].startswith("free allowance used up today (said so at ") and skip["skipped"].endswith(" UTC); it is asked again tomorrow")
    assert "oc:free" in json.loads(path.read_text(encoding="utf-8"))["allowance_used_up"]["models"]    # kept through the rewrite

    state = json.loads(path.read_text(encoding="utf-8"))                               # the next UTC day
    state["allowance_used_up"]["day"] = "2000-01-01"
    path.write_text(json.dumps(state), encoding="utf-8")
    answers["oc:free"] = {"ok": True}
    third = pipeline.daily(lab)
    assert third["llm"] == "oc:free" and probed[-1] == "oc:free" and ran[-1] == "oc:free"

    answers["oc:free"] = {"ok": True}                                                  # said by a run's exception, and by a run's notes
    for spec, how in (("exc", "raise"), ("notes", "notes")):
        monkeypatch.setenv("MQLAB_RESEARCH_FREE_MODELS", f"{spec}:m,b:works")
        answers[f"{spec}:m"] = {"ok": True}

        def runner(lab, proposer, ideas, universe=None, capital=100_000.0, llm=None, how=how, spec=spec):
            if llm == f"{spec}:m":
                if how == "raise":
                    raise RuntimeError("it will be billed from your balance")
                return {"ideate": {"results": [], "notes": ["error: billed from your balance"]}, "promote": {"promoted": []}}
            return fake_run(lab, proposer, ideas, universe, capital, llm)
        monkeypatch.setattr(pipeline, "run", runner)
        pipeline.daily(lab)
        before = len(probed)
        out = pipeline.daily(lab)
        assert out["llm"] == "b:works" and f"{spec}:m" not in probed[before:] and out["earlier_attempts"][0]["skipped"]


def test_only_universes_inside_the_horizon_and_testable_today_are_open(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "intraday")
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "true")
    everything = {"x/day": {"instruments": ["x:A"], "interval": "1d"}, "x/hour": {"instruments": ["x:A"], "interval": "1h"},
                  "x/dead": {"instruments": ["x:B"], "interval": "15m"}}
    monkeypatch.setattr(pipeline.workflow, "available_universes", lambda adapter_ids=None: everything)
    probes = []
    monkeypatch.setattr(pipeline, "probe_universe", lambda lab, u: (probes.append(u["instruments"][0]), "" if u["instruments"] == ["x:A"] else "no live two-sided quote for x:B")[1])
    open_, left_out = pipeline.research_universes(lab)
    assert list(open_) == ["x/hour"] and probes == ["x:A", "x:B"]                         # the daily universe is never even probed
    reasons = {x["universe"]: x["reason"] for x in left_out}
    assert "outside the 'intraday' horizon" in reasons["x/day"] and reasons["x/dead"].startswith("not testable end to end today: no live")
    pipeline.research_universes(lab)
    assert len(probes) == 2                                                               # remembered, not probed again
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "daily")
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "false")
    assert list(pipeline.research_universes(lab)[0]) == ["x/day"]
    with pytest.raises(ValueError, match="unknown or unavailable"):
        pipeline.ideate(lab, "template", universe="x/nowhere")


@pytest.mark.live
def test_one_real_idea_goes_through_every_stage(lab, monkeypatch):
    """Real Binance history and live order-book quotes; the fills are simulated and nothing is sent anywhere."""
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "any")       # this walk-through uses a daily universe, whatever lab.toml says today
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "false")
    proposed = pipeline.ideate(lab, "template", n=1, universe="binance_spot/btc_eth")
    assert len(proposed["proposed"]) == 1 and lab.db.untested()
    hid = proposed["proposed"][0]
    tested = pipeline.test(lab)
    assert tested["tested"] == 1 and tested["results"][0]["verdict"] in ("promising", "negative", "inconclusive")
    assert not lab.db.untested() and pipeline.test(lab)["tested"] == 0                   # nothing left to test
    assert pipeline.promote(lab)["promoted"] == [] or tested["results"][0]["verdict"] == "promising"   # automatic promotion needs 'promising'
    if not lab.db.latest_verdict(hid)["best_experiment_id"]:
        pytest.skip("the idea never traded, so there is no rule to deploy")
    by_hand = pipeline.promote(lab, [hid], capital=50_000.0) if not lab.db.deployments() else {"promoted": lab.db.deployments()}
    assert len(by_hand["promoted"]) == 1
    step = pipeline.paper(lab)["steps"][0]
    assert step["acted"] is True and step["equity"] > 49_000 and "error" not in step
    again = pipeline.paper(lab)["steps"][0]
    assert again["acted"] is False and "already handled" in again["reason"]             # one action per completed bar
    review = pipeline.status(lab)["forward_tests"]["deployments"][0]
    assert review["marks"] == 1 and review["state"] == "too_early" and review["last_bar"] == step["bar"]
