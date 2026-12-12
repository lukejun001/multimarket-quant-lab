"""The judge's counting, sample plan, labels and exposure check, on small synthetic data where the right answer is
known. Nothing here touches the network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab
from mqlab.engines.base import BacktestResult
from mqlab.experiments import workflow
from mqlab.experiments.workflow import Trial
from mqlab.metrics import summarize

INDEX = pd.date_range("2020-01-01", periods=1001, tz="UTC")


def _result(returns: np.ndarray, n_trades: int = 50) -> BacktestResult:
    index = INDEX[:len(returns) + 1]
    r = pd.Series(np.concatenate([[0.0], returns]), index=index)
    return BacktestResult(engine="vector", fidelity="bars", equity=(1 + r).cumprod(), returns=r, metrics=summarize(r.iloc[1:], 252.0), costs={},
                          n_trades=n_trades, weights=pd.DataFrame(index=index), turnover=r * 0,
                          meta={"periods_per_year": 252.0, "capital": 1.0, "lag": 1, "liquidity_constrained": False, "funding_applied": False})


def _idea(title: str, instruments: list[str], key: int = 0) -> dict:
    spec = {"instruments": instruments, "strategy": "made_up", "grid": {"k": [key]}, "interval": "1d", "start": "2020-01-01", "end": "2022-09-27"}
    return {"source": "template", "family": "trend", "market_type": "test", "title": title, "rationale": "", "spec": spec}


def _ok(params: dict, returns: np.ndarray) -> Trial:
    return Trial("made_up", params, result=_result(returns))


@pytest.fixture
def lab(tmp_path):
    lab = Lab(db_path=str(tmp_path / "judge.sqlite"))
    yield lab
    lab.db.close()


# ---- 1. ideas, not experiment rows -------------------------------------------------------------------------------------
def test_the_luck_adjustment_counts_other_backtested_ideas_on_the_same_assets_not_experiment_rows(lab):
    rng = np.random.default_rng(10)
    noise = lambda: rng.normal(0.0, 0.01, 1000)                                    # noqa: E731
    bench = Trial("buy_and_hold", {}, result=_result(noise()))
    workflow.judge_trials(lab.db, _idea("a grid of three", ["x:A"], 1), [bench] + [_ok({"p": p}, noise()) for p in range(3)])
    workflow.judge_trials(lab.db, _idea("rejected before any backtest", ["x:A"], 2),
                          [bench, Trial("made_up", {}, error="look-ahead", status="rejected"), Trial("made_up", {}, error="too costly", status="rejected")])
    workflow.judge_trials(lab.db, _idea("every run failed", ["x:A"], 3), [Trial("made_up", {"p": 1}, error="boom", status="error")])
    workflow.judge_trials(lab.db, _idea("other asset", ["x:B"], 4), [bench, _ok({}, noise())])
    workflow.judge_trials(lab.db, _idea("a pair that includes A", ["x:A", "x:B"], 5), [bench, _ok({}, noise())])
    assert workflow._prior_trials(lab.db, ["x:A"]) == 2                            # the grid (once) and the pair; not rejections, errors or benchmarks
    assert workflow._prior_trials(lab.db, ["x:B"]) == 2 and workflow._prior_trials(lab.db, ["x:C"]) == 0

    new = _idea("new idea on A", ["x:A"], 6)
    out = workflow.judge_trials(lab.db, new, [bench] + [_ok({"p": p}, noise()) for p in range(4)])
    assert out["n_trials"] == 3 and out["metrics"]["earlier_trials_sharing_an_instrument"] == 2 and out["metrics"]["trial_unit"] == "ideas"
    assert out["metrics"]["trials_this_hypothesis"] == 4
    again = workflow.judge_trials(lab.db, new, [bench] + [_ok({"p": p}, noise()) for p in range(4)])    # a re-test of the same idea
    assert again["hypothesis_id"] == out["hypothesis_id"] and again["n_trials"] == 3                   # does not count itself
    assert lab.db.latest_verdict(out["hypothesis_id"])["n_trials"] == 3


def test_the_reason_names_the_number_of_ideas_when_the_luck_test_fails(lab):
    rng = np.random.default_rng(11)
    bench = Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000)))
    for k in range(30):                                                             # thirty earlier ideas on the same asset
        workflow.judge_trials(lab.db, _idea(f"earlier {k}", ["x:A"], 100 + k), [bench, _ok({}, rng.normal(0, 0.01, 1000))])
    weak = 0.0006 + rng.normal(0, 0.01, 1000)                                       # positive, far from enough after 31 ideas
    out = workflow.judge_trials(lab.db, _idea("weak", ["x:A"]), [bench, _ok({}, weak)])
    assert out["verdict"] == "inconclusive" and out["n_trials"] == 31
    assert "is below 0.95 after 31 ideas on the same assets (not distinguishable from luck)" in out["reason"]


# ---- 2. the sample plan ------------------------------------------------------------------------------------------------
def test_a_grid_trains_on_forty_percent_of_the_development_sample_but_never_more_than_three_years():
    th = workflow.DEFAULT_THRESHOLDS
    assert th["max_first_train_years"] == 3.0 and th["single_setting_warmup_years"] == 1.0
    edges, dev_end = workflow.sample_plan(1000, th, 252.0)                          # short: 40 % (340) is under three years (756)
    assert dev_end == 850 and edges == [340, 467, 595, 722, 850]
    edges, dev_end = workflow.sample_plan(5000, th, 252.0)                          # long: 40 % would be 1700 periods
    assert dev_end == 4250 and edges[0] == 756 and len(edges) == 5 and edges[-1] == 4250


def test_a_single_setting_needs_only_a_year_of_warm_up():
    th = workflow.DEFAULT_THRESHOLDS
    assert workflow.sample_plan(1000, th, 252.0, single_setting=True)[0][0] == 252
    assert workflow.sample_plan(5000, th, 252.0, single_setting=True)[0][0] == 252
    edges, dev_end = workflow.sample_plan(300, th, 252.0, single_setting=True)      # very short: 40 % is already under a year
    assert dev_end == 255 and edges[0] == 102 and len(edges) == 5


def test_without_periods_per_year_the_plan_and_the_holdout_boundary_are_unchanged():
    edges, dev_end = workflow.sample_plan(5000, workflow.DEFAULT_THRESHOLDS)        # the call pipeline.frozen_backtest makes
    assert dev_end == 4250 and edges[0] == 1700


def test_every_stored_test_metric_and_the_walk_forward_use_the_final_plan(lab):
    rng = np.random.default_rng(12)
    bench = Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000)))
    single = workflow.judge_trials(lab.db, _idea("single", ["x:A"], 1), [bench, Trial("made_up", {}, error="no", status="rejected"),
                                                                           _ok({}, 0.001 + rng.normal(0, 0.005, 1000))])
    rows = lab.db.experiments(single["hypothesis_id"])
    assert single["metrics"]["single_setting"] and single["metrics"]["first_train_periods"] == 252
    assert [e["metrics_test"].get("n_periods") for e in rows] == [598, None, 598] and single["metrics"]["oos_periods"] == 598
    grid = workflow.judge_trials(lab.db, _idea("grid", ["x:A"], 2), [bench] + [_ok({"p": p}, 0.001 + rng.normal(0, 0.005, 1000)) for p in range(2)])
    rows = lab.db.experiments(grid["hypothesis_id"])
    assert not grid["metrics"]["single_setting"] and [e["metrics_test"]["n_periods"] for e in rows] == [510, 510, 510]
    assert grid["metrics"]["oos_periods"] == 510


# ---- 3. labels ---------------------------------------------------------------------------------------------------------
def test_a_positive_walk_forward_is_not_called_negative_because_the_development_sample_lost(lab):
    rng = np.random.default_rng(13)
    # loses heavily in the warm-up year, earns afterwards: the development Sharpe is negative, the walk-forward positive
    returns = np.where(np.arange(1000) < 252, -0.006, 0.002) + rng.normal(0, 0.004, 1000)
    out = workflow.judge_trials(lab.db, _idea("late bloomer", ["x:A"]), [Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000))),
                                                                        _ok({}, returns)])
    assert out["metrics"]["best_train_sharpe"] < 0 < out["metrics"]["best_test_sharpe"]
    assert out["verdict"] != "negative" and "development sample" not in out["reason"]


def test_a_negative_walk_forward_is_negative_whatever_the_development_sample_says(lab):
    rng = np.random.default_rng(14)
    returns = np.where(np.arange(1000) < 252, 0.01, -0.001) + rng.normal(0, 0.003, 1000)
    out = workflow.judge_trials(lab.db, _idea("faded", ["x:A"]), [Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000))),
                                                                  _ok({}, returns)])
    assert out["metrics"]["best_train_sharpe"] > 0 > out["metrics"]["best_test_sharpe"]
    assert out["verdict"] == "negative" and "lost money walk-forward" in out["reason"]


# ---- 4. exposure in a small book ---------------------------------------------------------------------------------------
def _pair():
    rng = np.random.default_rng(15)
    a = 0.002 + rng.normal(0, 0.005, 1000)                                          # small caps that rose faster ...
    b = rng.normal(0, 0.005, 1000)                                                  # ... than large caps
    tilt = a - b + rng.normal(-0.0001, 0.0005, 1000)                                # always long A, short B, minus a little cost
    legs = pd.DataFrame({"x:IWM": a, "x:SPY": b}, index=INDEX[1:])
    trials = [Trial("buy_and_hold", {}, result=_result((a + b) / 2)), _ok({}, tilt)]
    return trials, legs


def test_a_fixed_tilt_in_a_pair_is_exposure_when_each_leg_is_regressed_on(lab):
    trials, legs = _pair()
    basket = workflow.judge_trials(lab.db, _idea("tilt, basket", ["x:IWM", "x:SPY"], 1), trials)
    assert basket["metrics"]["exposure_regressed_on"] == "basket" and basket["metrics"]["sharpe_after_removing_market_exposure"] > 1.0
    assert basket["verdict"] == "promising" and "nothing is left" not in basket["reason"]     # the basket regression misses it
    legged = workflow.judge_trials(lab.db, _idea("tilt, per leg", ["x:IWM", "x:SPY"], 2), trials, None, lambda: legs)
    m = legged["metrics"]
    assert m["exposure_regressed_on"] == "per_instrument" and m["sharpe_after_removing_market_exposure"] <= 0
    assert m["beta_to_each_instrument"]["x:IWM"] == pytest.approx(1.0, abs=0.05) and m["beta_to_each_instrument"]["x:SPY"] == pytest.approx(-1.0, abs=0.05)
    assert legged["verdict"] == "inconclusive" and "nothing is left after removing market exposure (betas to each instrument" in legged["reason"]


def test_the_basket_regression_is_kept_when_the_returns_are_missing_or_the_book_is_wide(lab):
    trials, legs = _pair()

    def broken():
        raise ValueError("no cached panel")
    out = workflow.judge_trials(lab.db, _idea("no panel", ["x:IWM", "x:SPY"], 3), trials, None, broken)
    assert out["metrics"]["exposure_regressed_on"] == "basket" and out["metrics"]["beta_to_each_instrument"] is None
    oos = pd.Series(legs["x:IWM"] - legs["x:SPY"], index=INDEX[1:])
    wide = pd.concat([legs] + [legs.rename(columns=lambda c, k=k: f"{c}{k}") for k in range(5)], axis=1)     # twelve instruments
    assert workflow._exposure(oos, 252.0, None, wide, 10)[3] is None
    assert workflow._exposure(oos, 252.0, None, legs, 10)[3] == "per_instrument"


# ---- 5. the Sharpe a new idea needs --------------------------------------------------------------------------------------
def test_the_sharpe_needed_falls_with_longer_history_and_rises_with_more_ideas(lab):
    short = {"instruments": ["yahoo:SPY"], "interval": "1d", "start": "2021-01-01", "end": "2024-01-01"}
    long = {**short, "start": "2008-01-01"}
    first = workflow.needed_sharpe(lab.db, short)
    assert first["ideas_counted"] == 1 and first["luck_bar_sharpe"] == 0.0                # nobody has tried SPY yet: no luck bar
    assert first["sharpe_needed"] == pytest.approx(1.645 / first["out_of_sample_years"] ** 0.5, rel=0.01)
    assert workflow.needed_sharpe(lab.db, long)["sharpe_needed"] < first["sharpe_needed"]
    assert workflow.needed_sharpe(lab.db, short, single_setting=False)["out_of_sample_years"] < first["out_of_sample_years"]
    for k in range(20):                                                                    # twenty ideas backtested on SPY, from two sources
        hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="etf", title=f"spy {k}", rationale="", spec={"k": k})
        lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="made_up", params={}, interval="1d", start=None, end=None,
                              instruments=["alpaca:SPY" if k % 2 else "yahoo:SPY"], status="ok")
    later = workflow.needed_sharpe(lab.db, short)
    assert later["ideas_counted"] == 21 and later["luck_bar_sharpe"] > 0
    assert later["sharpe_needed"] > first["sharpe_needed"]
    assert workflow.needed_sharpe(lab.db, long)["sharpe_needed"] < later["sharpe_needed"]
