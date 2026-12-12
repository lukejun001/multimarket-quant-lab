"""Exercise the generated signal contract, sandbox protocol, and shared judge."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel
from mqlab.engines.vector import run_weights
from mqlab.experiments import generated, workflow
from mqlab.experiments.signal_contract import cap_weights, parameter_sets, validate_weights


@pytest.fixture
def inputs():
    index = pd.date_range("2020-01-01", periods=240, tz="UTC")
    prices = pd.DataFrame({"asset": 100 + np.arange(len(index)) / 10}, index=index)
    return BacktestInputs(prices, None, None, {"asset": CostModel()}, {"asset": 1.0}, 252, "1d")


@pytest.mark.parametrize("grid", [[], {1: [2]}, {"a": (1, 2)}, {"a": []}, {"a": [1, 2, 3], "b": [1, 2, 3]},
                                 {"a": [float("nan")]}, {"a": [(1, 2)]}])
def test_invalid_grids_fail(grid):
    with pytest.raises(ValueError):
        parameter_sets(grid)


def test_empty_grid_runs_once_and_eight_combinations_are_allowed():
    assert parameter_sets({}) == [{}]
    assert len(parameter_sets({"x": [1, 2, 3, 4], "y": [True, False]})) == 8


def test_weights_require_numeric_values_and_exact_labels(inputs):
    prices = inputs.prices
    for weights in (prices.to_numpy(), prices.iloc[::-1], prices.rename(columns={"asset": "other"}),
                    prices.astype(str), prices.astype(complex), prices * np.inf):
        with pytest.raises(ValueError):
            validate_weights(weights, prices)
    assert np.isnan(validate_weights(prices * np.nan, prices)).all()


def test_leverage_cap_preserves_holds_and_relative_exposures():
    values = np.array([[2.0, -1.0, np.nan], [0.2, 0.3, -0.1], [1e308, -1e308, np.nan], [np.nan] * 3])
    expect = [[2 / 3, -1 / 3, np.nan], [0.2, 0.3, -0.1], [0.5, -0.5, np.nan], [np.nan] * 3]
    np.testing.assert_allclose(cap_weights(values), expect)


def test_nan_holds_consume_the_leverage_budget():
    index = pd.date_range("2020-01-01", periods=3, tz="UTC")
    prices = pd.DataFrame(100.0, index=index, columns=["a", "b"])
    weights = pd.DataFrame([[0.75, 0.0], [np.nan, 1.0], [np.nan, np.nan]], index=index, columns=prices.columns)
    result = run_weights(prices, weights, CostModel(), gross_target_limit=1.0)
    np.testing.assert_allclose(result.weights.iloc[-1], [0.75, 0.25])


@pytest.mark.parametrize("periods", [-1, 1])
def test_checked_signals_rejects_future_shift_but_accepts_causal_shift(inputs, monkeypatch, periods):
    def sandbox(_source, data, count):
        weights = data.prices.iloc[:count].shift(periods)
        return [{"params": {}, "weights": validate_weights(weights, data.prices.iloc[:count])}]

    monkeypatch.setattr(generated, "sandbox", sandbox)
    trial, = generated.checked_signals("", inputs)
    if periods == -1:
        assert trial["error"].startswith("look-ahead:")
    else:
        assert "error" not in trial


def test_generated_retries_count_and_both_paths_use_shared_judge(inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(generated, "EXPERIMENTS_DIR", tmp_path)
    lab = Lab(str(tmp_path / "test.sqlite"))
    monkeypatch.setattr(lab, "backtest_inputs", lambda *_args, **_kwargs: inputs)
    original_judge = workflow.judge_trials
    calls = []

    def judge(db, hypothesis, *args):
        calls.append(hypothesis["source"])
        return original_judge(db, hypothesis, *args)

    monkeypatch.setattr(workflow, "judge_trials", judge)
    base = {"title": "Test", "rationale": "Test", "family": "trend", "market_type": "spot"}
    spec = {"instruments": ["asset"], "interval": "1d", "start": None, "end": None}
    builtin = workflow.run_hypothesis(lab, {**base, "source": "template",
                                          "spec": {**spec, "strategy": "ts_momentum", "grid": {"lookback": [20]}}})

    def sandbox(code, data, count):
        if code == "future":
            return [{"params": {}, "weights": data.prices.iloc[:count].shift(-1).to_numpy()}]
        in_and_out = ((np.arange(count) // 5) % 2).astype(float)            # causal, and it trades often enough to be judged
        return [{"params": {}, "weights": np.repeat(in_and_out[:, None], data.prices.shape[1], axis=1)}]

    def revise(reason):
        assert "look-ahead" in reason
        assert any(r["status"] == "rejected" for r in lab.db.experiments())
        return "causal"

    monkeypatch.setattr(generated, "sandbox", sandbox)
    gen = generated.run_generated(lab, {**base, "source": "rdagent",
                                       "spec": {**spec, "strategy": "generated", "has_funding": False}}, "future", revise)
    assert calls == ["template", "rdagent"]
    assert gen["metrics"]["benchmark_full_sharpe"] == builtin["metrics"]["benchmark_full_sharpe"]
    assert gen["metrics"]["thresholds"]["holdout"] == 0.15
    assert gen["metrics"]["trials_this_hypothesis"] == 2
    assert gen["n_trials"] == 2                                     # ideas: the built-in one before it, and this one
    rows = lab.db.experiments(gen["hypothesis_id"])
    assert [e["status"] for e in rows] == ["ok", "rejected", "ok"]
    assert rows[-1]["metrics_test"]["n_periods"] == 122          # 239 returns: 36 held out, 81 initial training, 122 walk-forward
    assert rows[-1]["meta"]["holdout"]["n_periods"] == 36          # stored with the trial ...
    assert not any(isinstance(v, dict) and "n_periods" in v for v in gen["metrics"].values())   # ... but no holdout numbers reach a proposer
    assert len(list((tmp_path / "generated").glob("*.py"))) == 2
    next_result = workflow.run_hypothesis(lab, {**base, "source": "template",
                                              "spec": {**spec, "strategy": "ts_momentum", "grid": {"lookback": [30]}}})
    assert next_result["metrics"]["earlier_trials_sharing_an_instrument"] == 2 and next_result["metrics"]["trial_unit"] == "ideas"
    assert "code_sha256" in lab.db.export_jsonl(tmp_path / "ledger.jsonl").read_text()
    lab.db.close()


def _docker() -> bool:
    if os.environ.get("MQLAB_OFFLINE") == "1":
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.live
@pytest.mark.skipif(not _docker(), reason="Docker is not running here")
def test_real_sandbox_accepts_a_causal_signal_and_rejects_look_ahead():
    """The real thing: the sandbox image (built on first use), no network, on this host's Docker."""
    prices = pd.DataFrame({"asset": np.arange(12.0) + 1}, index=pd.date_range("2025-01-01", periods=12, tz="UTC"))
    data = BacktestInputs(prices, None, None, {}, {}, 252, "1d")
    code = "PARAM_GRID = {{}}\ndef signal(prices, volumes, funding, params): return prices.shift({})"
    assert "error" not in generated.checked_signals(code.format(1), data)[0]
    assert generated.checked_signals(code.format(-1), data)[0]["error"].startswith("look-ahead:")
    blocked = ("PARAM_GRID = {}\nimport urllib.request\ndef signal(prices, volumes, funding, params):\n"
               "    urllib.request.urlopen('https://example.com', timeout=5)\n    return prices * 0")
    assert "error" in generated.checked_signals(blocked, data)[0]          # no network inside the sandbox


def test_a_signal_that_hardly_trades_goes_back_to_its_author_once_without_its_results(inputs, monkeypatch, tmp_path):
    """Two of the first four ideas a free model wrote traded fewer than ten times: nothing to judge. The author is now
    told how often the rule traded (never what it earned) and may fix it; the revised runs count as more trials."""
    monkeypatch.setattr(generated, "EXPERIMENTS_DIR", tmp_path)
    lab = Lab(str(tmp_path / "test.sqlite"))
    monkeypatch.setattr(lab, "backtest_inputs", lambda *_args, **_kwargs: inputs)

    def sandbox(code, data, count):
        pattern = np.ones(count) if code == "always in" else ((np.arange(count) // 5) % 2).astype(float)
        return [{"params": {}, "weights": np.repeat(pattern[:, None], data.prices.shape[1], axis=1)}]

    told = []

    def revise(reason):
        told.append(reason)
        return "in and out"

    monkeypatch.setattr(generated, "sandbox", sandbox)
    hypothesis = {"title": "Quiet", "rationale": "Test", "family": "generated", "market_type": "spot", "source": "llm-code",
                  "spec": {"instruments": ["asset"], "interval": "1d", "start": None, "end": None, "strategy": "generated", "has_funding": False}}
    out = generated.run_generated(lab, hypothesis, "always in", revise)
    assert len(told) == 1 and "changes position only 1 times" in told[0] and "cannot judge fewer than 10 trades" in told[0]
    assert "sharpe" not in told[0].lower() and "return" not in told[0].lower().replace("returns are fractions", "")     # nothing about what it earned
    rows = lab.db.experiments(out["hypothesis_id"])
    # since 2026-12-04 the quiet attempt is caught from its weights and never backtested; it still counts as a trial
    assert [e["status"] for e in rows] == ["ok", "rejected", "ok"] and rows[1]["meta"]["stopped_before_backtest"] and rows[2]["n_trades"] >= 10
    assert out["metrics"]["trials_this_hypothesis"] == 2 and "no parameter set traded" not in out["reason"]
    told.clear()
    quiet = generated.run_generated(lab, {**hypothesis, "title": "Still quiet"}, "always in", lambda reason: told.append(reason) or "always in")
    assert len(told) == 2 and "no parameter set traded at least 10 times" in quiet["reason"]                              # three attempts, then it stands


def test_the_sandbox_base_image_is_pinned_by_digest():
    """The base image can't drift between builds; the Dockerfile says how to bump the digest."""
    root = Path(__file__).resolve().parents[1]
    text = (root / "integrations" / "sandbox" / "Dockerfile").read_text(encoding="utf-8")
    from_line = next(line for line in text.splitlines() if line.startswith("FROM "))
    match = re.fullmatch(r"FROM python:3\.12-slim@sha256:[0-9a-f]{64}", from_line.strip())
    assert match, from_line
    assert "To bump it" in text

