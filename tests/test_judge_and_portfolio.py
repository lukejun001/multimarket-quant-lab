"""The hardened judge, the portfolio arithmetic, the risk rules and the LLM layer's parsing, on synthetic data where
the right answer is known. Nothing here touches the network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, llm, pipeline, portfolio
from mqlab.engines.base import BacktestResult
from mqlab.experiments import proposers, workflow
from mqlab.experiments.workflow import Trial
from mqlab.metrics import summarize

INDEX = pd.date_range("2020-01-01", periods=1001, tz="UTC")
SPEC = {"instruments": ["x:A"], "strategy": "made_up", "grid": {}, "interval": "1d", "start": "2020-01-01", "end": "2022-09-27"}
IDEA = {"source": "template", "family": "trend", "market_type": "test", "title": "judge test", "rationale": "", "spec": SPEC}


def _result(returns: np.ndarray, n_trades: int = 50) -> BacktestResult:
    r = pd.Series(np.concatenate([[0.0], returns]), index=INDEX)
    return BacktestResult(engine="vector", fidelity="bars", equity=(1 + r).cumprod(), returns=r, metrics=summarize(r.iloc[1:], 252.0), costs={},
                          n_trades=n_trades, weights=pd.DataFrame(index=INDEX), turnover=r * 0,
                          meta={"periods_per_year": 252.0, "capital": 1.0, "lag": 1, "liquidity_constrained": False, "funding_applied": False})


def _judge(tmp_path, candidates: dict[str, np.ndarray], benchmark: np.ndarray, title: str = "judge test"):
    lab = Lab(db_path=str(tmp_path / f"{abs(hash(title))}.sqlite"))
    trials = [Trial("buy_and_hold", {}, result=_result(benchmark))] + [Trial("made_up", {"p": k}, result=_result(v)) for k, v in candidates.items()]
    out = workflow.judge_trials(lab.db, {**IDEA, "title": title}, trials)
    rows = lab.db.experiments(out["hypothesis_id"])
    lab.db.close()
    return out, rows


def test_sample_plan_locks_the_last_fifteen_percent_and_walks_forward_in_four_blocks():
    edges, dev_end = workflow.sample_plan(1000, workflow.DEFAULT_THRESHOLDS)
    assert dev_end == 850 and edges == [340, 467, 595, 722, 850]


def test_walk_forward_only_ever_chooses_on_the_past():
    """A is the better rule until bar 200, B afterwards. At the first decision point (bar 340) A is still ahead on
    the data so far, so the first block must hold A's returns even though, with hindsight, A loses there. B is chosen
    only from the second block on, once its lead is visible in the data before that block."""
    a = np.where(np.arange(1000) < 200, 0.002, -0.002) + np.tile([0.001, -0.001], 500)
    b = -a + np.tile([0.002, -0.002], 500)
    mk = lambda v, p: {"returns": pd.Series(v, index=INDEX[1:]), "ppy": 252.0, "params": {"p": p}}  # noqa: E731
    oos, picks = workflow.walk_forward([mk(a, "A"), mk(b, "B")], [340, 467, 595, 722, 850])
    assert [p["p"] for p in picks] == ["A", "B", "B", "B"]
    assert len(oos) == 510 and oos.iloc[0] == a[340] and oos.iloc[127] == b[467] and oos.iloc[:127].sum() < 0


def test_a_real_edge_is_promising_and_the_holdout_stays_out_of_the_verdict(tmp_path):
    rng = np.random.default_rng(1)
    bench = rng.normal(0.0, 0.01, 1000)
    out, rows = _judge(tmp_path, {k: 0.002 + rng.normal(0, 0.004, 1000) for k in "abc"}, bench)
    assert out["verdict"] == "promising" and out["metrics"]["share_of_parameter_sets_profitable_oos"] == 1.0
    assert rows[1]["meta"]["holdout"]["n_periods"] == 150 and rows[1]["metrics_train"]["n_periods"] == 850
    assert "holdout" in out["metrics"] and isinstance(out["metrics"]["holdout"], str)       # a sentence, never the numbers


def test_market_exposure_is_not_an_edge(tmp_path):
    rng = np.random.default_rng(2)
    bench = 0.002 + rng.normal(0.0, 0.006, 1000)                                             # a strongly rising market
    out, _ = _judge(tmp_path, {k: bench * 0.9 + rng.normal(-0.0002, 0.0005, 1000) for k in "abc"}, bench, "beta only")
    assert out["verdict"] == "inconclusive" and "market exposure" in out["reason"]
    assert out["metrics"]["beta_to_buy_and_hold"] == pytest.approx(0.9, abs=0.05)


def test_one_lucky_parameter_among_losers_is_fragile(tmp_path):
    rng = np.random.default_rng(3)
    losers = {k: -0.0005 + rng.normal(0, 0.004, 1000) for k in "bcde"}
    out, _ = _judge(tmp_path, {"a": 0.003 + rng.normal(0, 0.004, 1000), **losers}, rng.normal(0, 0.01, 1000), "fragile")
    assert out["verdict"] == "inconclusive" and "fragile" in out["reason"] and out["metrics"]["share_of_parameter_sets_profitable_oos"] == 0.2


def test_a_rule_that_stops_working_is_negative_walk_forward(tmp_path):
    decay = np.where(np.arange(1000) < 340, 0.004, -0.001) + np.random.default_rng(4).normal(0, 0.003, 1000)
    out, _ = _judge(tmp_path, {"a": decay}, np.zeros(1000) + 1e-4, "decayed")
    assert out["verdict"] == "negative" and "walk-forward" in out["reason"]


# ---- portfolio ---------------------------------------------------------------------------------------------------------
def test_correlated_ideas_share_one_slot_and_the_book_is_scaled_to_its_volatility_target():
    rng = np.random.default_rng(5)
    days = pd.date_range("2024-01-01", periods=600, tz="UTC")
    carry = rng.normal(0.0004, 0.004, 600)
    frame = pd.DataFrame({"carry1": carry, "carry2": carry + rng.normal(0, 0.0004, 600), "carry3": carry + rng.normal(0, 0.0004, 600),
                          "trend": rng.normal(0.0004, 0.004, 600)}, index=days)
    book = portfolio.weights(frame, target_vol=0.02, max_weight=0.6, cluster_corr=0.7)
    w = book["weights"]
    assert book["clusters"]["carry1"] == book["clusters"]["carry2"] == book["clusters"]["carry3"] != book["clusters"]["trend"]
    assert w["trend"] == pytest.approx(w["carry1"] + w["carry2"] + w["carry3"], rel=0.15)   # three spellings of one bet get one slot between them
    assert book["scale"] < 1 and book["book_volatility_after_scaling"] == pytest.approx(0.02, rel=1e-6)
    assert sum(w.values()) == pytest.approx(book["scale"]) and book["cash"] == pytest.approx(1 - book["scale"])


def test_no_idea_exceeds_the_cap_and_the_book_is_never_levered():
    rng = np.random.default_rng(6)
    days = pd.date_range("2024-01-01", periods=400, tz="UTC")
    frame = pd.DataFrame({"quiet": rng.normal(0, 0.0005, 400), "loud": rng.normal(0, 0.02, 400), "dead": np.zeros(400)}, index=days)
    book = portfolio.weights(frame, target_vol=5.0, max_weight=0.35)
    assert book["weights"]["quiet"] == pytest.approx(0.35) and book["weights"]["dead"] == 0.0     # capped; an idea that never moved gets nothing
    assert book["scale"] == 1.0 and sum(book["weights"].values()) <= 1.0 + 1e-12                  # a quiet book is not scaled UP to the target


def test_drawdown_and_the_kill_rule(tmp_path, monkeypatch):
    assert portfolio.drawdown([100, 110, 99, 105]) == pytest.approx(-0.1) and portfolio.drawdown([100, 101, 102]) == 0.0
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    hid, _ = lab.db.add_hypothesis(**IDEA)
    lab.db.add_verdict(hid, "promising", "test", n_trials=1)
    for account, path in (("calm", [99_000, 98_500]), ("crashed", [97_000, 91_000])):
        did = lab.db.add_deployment(hid, account=account, capital=100_000.0, config={"risk_scale": 1.0}, baseline={"max_drawdown": -0.04})
        for day, equity in enumerate(path):
            lab.db.add_paper_mark(did, bar=f"2026-01-0{day + 1}", equity=equity, cash=equity, positions={}, n_fills=0, fees=0.0)
    out = portfolio.risk_check(lab)                       # limit = 1.5 x 4 % = 6 %: -1.5 % survives, -9 % does not
    assert [s["reason"][:16] for s in out["stopped"]] == ["forward drawdown"] and len(out["within_limits"]) == 1
    states = {d["account"]: d["status"] for d in lab.db.deployments(status=None)}
    assert states == {"calm": "active", "crashed": "stopped"}
    book = portfolio.book(lab)
    assert book["capital"] == 200_000.0 and book["equity"] == 189_500.0 and book["drawdown"] == pytest.approx(-0.0525)
    lab.db.add_verdict(hid, "inconclusive", "re-tested and failed", n_trials=2)        # the idea no longer passes the judge
    by_hand = lab.db.add_deployment(hid, account="mine", capital=1.0, config={}, baseline={}, note="promoted by hand: latest verdict was 'inconclusive'")
    again = portfolio.risk_check(lab)
    assert [s["reason"][:7] for s in again["stopped"]] == ["demoted"] and [w["deployment_id"] for w in again["within_limits"]] == [by_hand]
    lab.db.close()


def test_a_failed_holdout_blocks_automatic_promotion_once_and_for_all(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    spec = {**SPEC, "instruments": ["binance_spot:BTCUSDT"], "strategy": "ts_momentum"}
    hid, _ = lab.db.add_hypothesis(**{**IDEA, "spec": spec})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 60, "allow_short": False},
                                instruments=spec["instruments"], interval="1d", start=spec["start"], end=spec["end"], status="ok",
                                metrics_test={"sharpe": 2.0, "volatility": 0.2, "sharpe_per_period": 0.1, "n_periods": 500},
                                meta={"periods_per_year": 365.0, "holdout": {"n_periods": 150, "sharpe": -1.2, "total_return": -0.08}})
    lab.db.add_verdict(hid, "promising", "looked good", best_experiment_id=eid, n_trials=1)
    monkeypatch.setattr(pipeline, "engine_check", lambda *a, **k: {"checked": False, "reason": "not under test"})
    first = pipeline.promote(lab)
    assert first["promoted"] == [] and "locked holdout" in first["skipped"][0]["reason"] and "-8.0%" in first["skipped"][0]["reason"]
    assert pipeline.promote(lab)["skipped"][0]["reason"].startswith("nothing to promote")               # recorded: not asked again
    st = pipeline.status(lab)
    assert st["forward_tests"]["active"] == 0 and len(st["rejected_at_promotion"]) == 1
    assert lab.db.prior_results()[0]["forward_test"]["status"] == "rejected at promotion"
    lab.db.close()


# ---- LLM layer and proposer plumbing --------------------------------------------------------------------------------
def test_llm_specs_parse_and_json_is_found_inside_prose():
    assert llm.parse("opencode:opencode-go/deepseek-v4-pro") == ("opencode", "opencode-go/deepseek-v4-pro")
    assert llm.parse("claude") == ("claude", "") and llm.parse("nvidia:nvidia/some-model") == ("nvidia", "nvidia/some-model")
    assert llm.extract_json('Sure! ```json\n{"code": "x = {1: 2}"}\n``` hope that helps') == {"code": "x = {1: 2}"}
    assert llm.extract_json("noise [1, 2] more") == [1, 2]
    with pytest.raises(llm.LLMError, match="no JSON"):
        llm.extract_json("no braces here")
    with pytest.raises(llm.LLMError, match="MQLAB_LLM_MADEUP_BASE_URL"):
        llm.complete("hi", spec="madeup:model")
    with pytest.raises(llm.LLMError, match="provider/model"):
        llm.complete("hi", spec="opencode:justamodel")


def test_any_model_can_drive_the_code_proposer_and_repeats_are_refused(tmp_path, monkeypatch):
    """A scripted 'model' stands in for the LLM. It first names a universe that does not exist, then re-proposes an idea
    the lab has already tried (and, asked, admits it is the same mechanism), then proposes something new and writes its
    code. The proposer has to refuse the first two, tell the model why, and only spend a backtest on the third."""
    universes = {"u/one": {"instruments": ["x:A", "x:B"], "interval": "1h", "start": "2020-01-01", "end": "2021-01-01", "market_type": "test", "has_funding": False}}
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    old, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="test", title="Momentum on A and B",
                                   rationale="buy what went up over the last sixty bars", spec={"instruments": ["x:A", "x:B"], "interval": "1h", "strategy": "ts_momentum"})
    lab.db.add_verdict(old, "negative", "lost after costs", n_trials=1)
    replies = iter(['{"title": "T", "reason": "r", "universe": "nowhere", "instruments": ["x:A"]}',
                    '{"title": "Trend persistence in A and B", "reason": "recent winners keep winning for some hours", "universe": "u/one", "instruments": ["x:A", "x:B"]}',
                    '{"novel": false, "repeats": %d, "why": "both buy recent winners on the same two instruments"}' % old,
                    'Here you go: {"title": "Relative value of A against B", "reason": "the spread between them reverts after a shock", "universe": "u/one", "instruments": ["x:A", "x:B"]}',
                    '{"novel": true, "repeats": null, "why": "a spread trade, not a directional one"}',
                    '{"code": "PARAM_GRID = {}\\ndef signal(prices, volumes, funding, params, features=None): return prices * 0"}'])
    prompts = []
    monkeypatch.setitem(llm.PROVIDERS, "scripted", lambda model, prompt, system, timeout: (prompts.append((system, prompt)), next(replies))[1])
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "intraday")
    captured = {}

    def fake_run_generated(lab, hypothesis, code, revise, **kw):
        captured.update(hypothesis=hypothesis, code=code)
        return {"hypothesis_id": 2, "title": hypothesis["title"], "verdict": "negative", "reason": "lost", "metrics": {"best_test_sharpe": -1.0}}

    monkeypatch.setattr("mqlab.experiments.generated.run_generated", fake_run_generated)
    results, notes = proposers.propose_code(lab, universes, n=1, llm_spec="scripted:any-model")
    lab.db.close()
    assert len(results) == 1 and len(notes) == 2 and "universe must be one of" in notes[0]
    assert f"same mechanism as idea {old}" in notes[1] and "lost after costs" in notes[1]         # refused, naming the earlier idea and how it ended
    spec = captured["hypothesis"]["spec"]
    assert captured["hypothesis"]["title"] == "Relative value of A against B" and spec["proposed_by"] == "scripted:any-model"
    assert spec["closest_earlier_ideas"][0]["hypothesis_id"] == old                              # what it was compared with is kept
    assert captured["code"].startswith("PARAM_GRID")
    assert "SIGNAL CONTRACT" in prompts[0][0] and "WHERE TO LOOK" in prompts[0][0] and "HORIZON: DAY TRADING" in prompts[0][0]
    assert "not usable" in prompts[1][1] and f"same mechanism as idea {old}" in prompts[3][1]      # each refusal went back to the model
    assert "checking a trading-research proposal for novelty" in prompts[2][0]


def test_wording_check_finds_the_closest_earlier_idea_and_refuses_a_near_copy(tmp_path):
    from mqlab.experiments import novelty
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    a, _ = lab.db.add_hypothesis(source="llm", family="arbitrage", market_type="crypto", title="Hedged BTC cash-and-carry when funding is rich",
                                 rationale="long spot and short the perpetual to collect the funding premium paid by leveraged longs",
                                 spec={"instruments": ["s:BTC", "p:BTC"], "interval": "1d"})
    lab.db.add_hypothesis(source="llm", family="trend", market_type="etf", title="Sector rotation", rationale="buy the strongest sectors",
                          spec={"instruments": ["e:XLK", "e:XLE"], "interval": "1d"})
    ideas = novelty.earlier_ideas(lab.db)
    close = novelty.nearest(ideas, novelty.describe("BTC basis trade", "collect perpetual funding premium with spot long and perpetual short", ["s:BTC", "p:BTC"]))
    assert close[0]["hypothesis_id"] == a and close[0]["similarity"] > close[1]["similarity"]
    with pytest.raises(ValueError, match=f"repeats idea {a}"):                                    # the same words: refused without asking any model
        novelty.check(lab.db, "Hedged BTC cash-and-carry when funding is rich", "long spot and short the perpetual to collect the funding premium paid by leveraged longs",
                      ["s:BTC", "p:BTC"], "1d")
    assert novelty.check(lab.db, "Opening range breakout", "the first bars of the session set a range", ["e:SPY"], "15m")["closest"]
    assert novelty.same_strategy_tried(lab.db, "ts_momentum", ["s:BTC"], "1d") is None
    lab.db.close()


def test_the_horizon_setting_decides_which_bars_and_how_long_a_position_may_last(monkeypatch):
    from mqlab import settings
    assert settings.horizon_allows("1h", "intraday") and settings.horizon_allows("15m", "intraday") and not settings.horizon_allows("1d", "intraday")
    assert settings.horizon_allows("1d", "daily") and not settings.horizon_allows("1h", "daily") and settings.horizon_allows("1M", "any")
    assert settings.max_holding_bars("1h", "intraday") == 24 and settings.max_holding_bars("15m", "intraday") == 96
    assert settings.max_holding_bars("1d", "intraday") is None and settings.max_holding_bars("1h", "any") is None
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "daily")
    assert settings.get("research", "horizon") == "daily"                                         # one run can override lab.toml
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "forever")
    with pytest.raises(ValueError, match="horizon"):
        settings.load()


def test_a_slow_rule_on_intraday_bars_is_not_a_day_trading_idea(tmp_path):
    rng = np.random.default_rng(8)
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    spec = {**SPEC, "interval": "1h"}

    def trial(name, params, returns, turnover_per_bar):
        res = _result(returns)
        res.metrics.update(annual_turnover=turnover_per_bar * 252.0, avg_gross_exposure=1.0)
        return Trial(name, params, result=res)

    edge = {k: 0.002 + rng.normal(0, 0.004, 1000) for k in "abc"}
    slow = [Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000)))] + [trial("made_up", {"p": k}, v, 0.01) for k, v in edge.items()]
    out = workflow.judge_trials(lab.db, {**IDEA, "title": "slow", "spec": spec}, slow, {"max_holding_bars": 24})
    assert out["verdict"] == "inconclusive" and "not a day-trading rule" in out["reason"] and out["metrics"]["average_holding_bars"] == pytest.approx(200)
    fast = [Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000)))] + [trial("made_up", {"p": k}, v, 0.5) for k, v in edge.items()]
    out = workflow.judge_trials(lab.db, {**IDEA, "title": "fast", "spec": {**spec, "grid": {"x": [1]}}}, fast, {"max_holding_bars": 24})
    assert out["verdict"] == "promising" and out["metrics"]["average_holding_bars"] == pytest.approx(4)
    lab.db.close()
