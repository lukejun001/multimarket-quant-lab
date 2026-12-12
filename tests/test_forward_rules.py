"""Two ways a lab that looks at many things can invent a winner, and the rules that close them (offline, synthetic data):
replications are corrected for how many have ever been run and cannot upgrade on the dates an idea was judged on;
a forward test can be called "working" only at pre-set checkpoints, at a stricter threshold than a fixed look."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, pipeline
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel

LUCK = "positive walk-forward (Sharpe 2.00) but deflated Sharpe 0.10 is below 0.95 after 7 trials (not distinguishable from luck)"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    yield lab
    lab.db.close()


# ---- replication ---------------------------------------------------------------------------------------------------
def _idea(lab, title="rule"):
    hid, _ = lab.db.add_hypothesis(source="pilot", family="trend", market_type="etf", title=title, rationale="r",
                                   spec={"instruments": ["x:A"], "strategy": "ts_momentum", "grid": {"lookback": [5]}, "interval": "1d", "start": "2025-01-01",
                                         "end": "2026-01-01", "title": title})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 5}, instruments=["x:A"], interval="1d",
                                start="2025-01-01", end="2026-01-01", status="ok", meta={})
    lab.db.add_verdict(hid, "inconclusive", LUCK, best_experiment_id=eid, n_trials=7, details={"best_test_sharpe": 2.0})
    return hid


def _rig(lab, monkeypatch, first_day, t=None):
    """Data that starts on `first_day`, and a rule that always knows tomorrow; `t` forces the t-statistic if given."""
    rng = np.random.default_rng(3)
    index = pd.date_range(first_day, periods=400, freq="D", tz="UTC")
    steps = rng.normal(0.0, 0.01, 400)
    prices = pd.DataFrame({"x:A": 100.0 * np.cumprod(1.0 + steps)}, index=index)
    data = BacktestInputs(prices, None, None, {"x:A": CostModel()}, {"x:A": 1.0}, 365.0, "1d")
    monkeypatch.setattr(lab, "backtest_inputs", lambda *a, **k: data)
    knows_tomorrow = pd.DataFrame({"x:A": np.sign(np.roll(steps, -2))}, index=index)
    monkeypatch.setattr(pipeline, "_frozen_weights", lambda lab_, config, d: knows_tomorrow)
    if t is not None:
        monkeypatch.setattr(pipeline, "_t_stat", lambda returns: (t, 300))
    return knows_tomorrow


def _earlier_replications(lab, hid, how_many):
    for _ in range(how_many):
        lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={}, instruments=["x:A"], interval="1d",
                              start="2019-01-01", end="2019-06-01", status="ok", meta={"replication": True})


def test_the_t_statistic_a_replication_needs_rises_with_the_number_of_earlier_replications():
    needs = [pipeline.replication_needed_t(k) for k in (0, 2, 10, 70, 500)]
    assert needs == sorted(needs) and needs[0] < needs[2] < needs[3] < needs[4]
    assert needs[0] >= 2.0                                                    # never easier than the fixed bar it replaces
    assert pipeline.replication_needed_t(2) == pytest.approx(2.128, abs=0.001)         # K = 3: z for 0.05 / 3
    assert pipeline.replication_needed_t(70) == pytest.approx(3.19, abs=0.02)          # K = 71


def test_a_replication_records_how_many_were_counted_and_the_t_it_needed(lab, monkeypatch):
    _rig(lab, monkeypatch, "2020-01-01")
    hid = _idea(lab)
    _earlier_replications(lab, hid, 9)
    out = pipeline.replicate(lab, hid, "2020-01-01", "2021-02-04")
    assert out["replications_run_before_this_one"] == 9 and out["replications_counted"] == 10
    assert out["needed_t_stat"] == pytest.approx(pipeline.replication_needed_t(9)) and out["needed_t_stat"] > 2.5
    saved = lab.db.latest_verdict(hid)["details"]["replication"]
    assert saved["replications_counted"] == 10 and saved["needed_t_stat"] == pytest.approx(out["needed_t_stat"])
    assert "corrected for 10 replications" in out["reason"]


def test_a_replication_that_clears_the_bar_upgrades_but_one_that_clears_only_the_old_bar_does_not(lab, monkeypatch):
    _rig(lab, monkeypatch, "2020-01-01", t=3.0)
    fresh = pipeline.replicate(lab, _idea(lab, "fresh"), "2020-01-01", "2021-02-04")
    assert fresh["replicated"] and fresh["verdict"] == "promising"                 # K = 1: bar 2.0, t = 3.0

    crowded = _idea(lab, "crowded")
    _earlier_replications(lab, crowded, 60)                                        # K = 62: bar about 3.2
    out = pipeline.replicate(lab, crowded, "2020-01-01", "2021-02-04")
    assert out["needed_t_stat"] > 3.0 and not out["replicated"] and out["verdict"] == "inconclusive"
    assert "not conclusive" in out["reason"]


def test_a_replication_on_the_dates_the_idea_was_judged_on_cannot_upgrade_it(lab, monkeypatch):
    _rig(lab, monkeypatch, "2025-03-01")                                           # inside 2025-01-01 .. 2026-01-01; the rule is perfect
    hid = _idea(lab)
    out = pipeline.replicate(lab, hid, instruments=["x:B"])
    assert out["replicated"] and out["independent_dates"] is False                 # run and recorded, and it would clear any bar
    assert out["verdict_before"] == out["verdict"] == "inconclusive"
    assert "supporting only: same dates as the original" in out["reason"]
    assert lab.db.latest_verdict(hid)["verdict"] == "inconclusive"
    assert lab.db.experiments(hid)[-1]["meta"]["replication"] is True


def test_a_replication_on_other_instruments_and_other_dates_can_upgrade_it(lab, monkeypatch):
    _rig(lab, monkeypatch, "2020-01-01")
    out = pipeline.replicate(lab, _idea(lab), instruments=["x:B"])
    assert out["independent_dates"] is True and out["replicated"] and out["verdict"] == "promising"


def test_a_failed_replication_on_the_same_dates_still_downgrades(lab, monkeypatch):
    wrong = -_rig(lab, monkeypatch, "2025-03-01")
    monkeypatch.setattr(pipeline, "_frozen_weights", lambda lab_, config, d: wrong)
    out = pipeline.replicate(lab, _idea(lab), instruments=["x:B"])
    assert out["verdict"] == "negative" and out["reason"].startswith("did not replicate")


# ---- forward test ----------------------------------------------------------------------------------------------------
BASELINE = {"mean_per_period": 0.0, "std_per_period": 0.01, "periods_per_year": 365.0, "test_sharpe": 1.9}


def _returns_with_t(n, t, std=0.01):
    """n returns whose t-statistic (mean over standard error) is exactly t."""
    x = np.random.default_rng(11).normal(size=n)
    x = (x - x.mean()) / x.std(ddof=1) * std
    return x + t * std / math.sqrt(n)


def _forward_test(lab, returns, step_days=1.0, baseline=BASELINE):
    """A forward test created at 2026-01-01 with one mark every `step_days`; mark i is at day i * step_days."""
    hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="crypto_spot", title="offline idea", rationale="t",
                                   spec={"instruments": ["a:X"], "strategy": "ts_momentum", "grid": {"lookback": [60]}, "interval": "1d"})
    did = lab.db.add_deployment(hid, account=f"acct{len(lab.db.deployments(status=None)) + 1}", capital=100_000.0, config={}, baseline=baseline)
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    lab.db.conn.execute("UPDATE deployments SET created_at = ? WHERE id = ?", (start.strftime("%Y-%m-%dT%H:%M:%SZ"), did))
    equity = 100_000.0
    for i, r in enumerate(returns):
        equity *= 1.0 + float(r)
        lab.db.add_paper_mark(did, bar=f"bar{i:05d}", equity=equity, cash=equity, positions={}, n_fills=0, fees=0.0)
        lab.db.conn.execute("UPDATE paper_marks SET ts = ? WHERE deployment_id = ? AND bar = ?",
                            ((start + pd.Timedelta(days=i * step_days)).strftime("%Y-%m-%dT%H:%M:%SZ"), did, f"bar{i:05d}"))
    lab.db.conn.commit()
    return lab.db.deployments()[-1]


def test_the_forward_threshold_is_the_five_percent_level_split_over_three_looks():
    assert pipeline.FORWARD_CHECKPOINT_DAYS == (182, 365, 730)
    assert pipeline.FORWARD_NEEDED_T == pytest.approx(2.128, abs=0.001) and pipeline.FORWARD_NEEDED_T > 2.0


def test_a_forward_test_with_a_high_t_statistic_is_not_working_before_day_182(lab):
    out = pipeline.review(lab, _forward_test(lab, _returns_with_t(150, 4.0)))      # marks on days 0..149
    assert out["forward_t_stat"] == pytest.approx(4.0) and out["state"] == "too_early"
    assert "182" in out["reason"] and "2026-07-02" in out["reason"]                # names the next checkpoint and its date


def test_a_forward_test_is_working_at_a_checkpoint_when_it_clears_the_stricter_threshold(lab):
    out = pipeline.review(lab, _forward_test(lab, _returns_with_t(183, 2.5)))      # the 183rd mark is day 182
    assert out["state"] == "working" and out["checkpoint_days"] == 182 and out["checkpoint_t_stat"] == pytest.approx(2.5)
    assert "next look: day 365" in out["reason"]


def test_a_t_statistic_between_two_and_the_corrected_threshold_is_not_working_at_a_checkpoint(lab):
    out = pipeline.review(lab, _forward_test(lab, _returns_with_t(183, 2.05)))     # would have been "working" under the old fixed 2
    assert out["state"] == "tracking" and 2.0 < out["forward_t_stat"] < pipeline.FORWARD_NEEDED_T


def test_marks_after_a_checkpoint_do_not_reopen_the_look_and_the_next_checkpoint_decides(lab):
    good = list(_returns_with_t(183, 2.5))
    rng = np.random.default_rng(5)
    later = list(rng.normal(0.0, 0.01, 60))                                       # days 183..242: the t-statistic of everything drifts
    out = pipeline.review(lab, _forward_test(lab, good + later))
    assert out["state"] == "working" and out["checkpoint_t_stat"] == pytest.approx(2.5) and out["marks"] == 243
    quiet = pipeline.review(lab, _forward_test(lab, list(_returns_with_t(183, 1.0)) + later))
    assert quiet["state"] == "tracking"


def test_checkpoints_are_read_once_on_the_first_mark_after_them_even_when_marks_are_frequent(lab):
    # a mark every 6 hours: the first mark at or after day 182 is mark 728, so the look reads 729 returns
    out = pipeline.review(lab, _forward_test(lab, _returns_with_t(729, 3.0), step_days=0.25))
    assert out["state"] == "working" and out["checkpoint_t_stat"] == pytest.approx(3.0)
    early = pipeline.review(lab, _forward_test(lab, _returns_with_t(728, 3.0), step_days=0.25))   # last mark is day 181.75
    assert early["state"] == "too_early"


def test_stopping_a_forward_test_for_losses_is_unchanged_by_checkpoints(lab):
    losing = list(np.random.default_rng(7).normal(-0.01, 0.01, 40))               # day 39, far before any checkpoint
    assert pipeline.review(lab, _forward_test(lab, losing, baseline={**BASELINE, "mean_per_period": 0.001}))["state"] == "underperforming"
    lab.db.conn.execute("DELETE FROM paper_marks")
    lab.db.conn.execute("DELETE FROM deployments")
    at_checkpoint = list(np.random.default_rng(7).normal(-0.01, 0.01, 190))
    out = pipeline.review(lab, _forward_test(lab, at_checkpoint, baseline={**BASELINE, "mean_per_period": 0.001}))
    assert out["state"] == "underperforming" and out["z_vs_backtest"] < -2


def test_the_monitor_describes_the_checkpoint_rule(lab, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "data_dir", lambda: tmp_path)
    pipeline.monitor(lab)
    text = (tmp_path / "monitor" / "forward_tests.md").read_text(encoding="utf-8")
    assert "182, 365 or 730-day checkpoint" in text and "positive at 2 standard errors" not in text
