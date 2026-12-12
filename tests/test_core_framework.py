"""Framework rules: schemas, statistics, the experiment database, the registry's honesty rules, and the trading ban."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters, metrics, registry, safety, strategies
from mqlab.adapters import base as adapter_base
from mqlab.costs import CostModel
from mqlab.experiments import ExperimentDB
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index, validate_frame


def bars(n=5):
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC", name="ts")
    return pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}, index=idx)


# ---- schemas ---------------------------------------------------------------------------------------------------
def test_validate_frame_accepts_canonical_bars_and_sorts_and_dedupes():
    df = pd.concat([bars(3).iloc[::-1], bars(1)])
    out = validate_frame(df, DataKind.BARS)
    assert out.index.is_monotonic_increasing and len(out) == 3 and out.index.name == "ts"


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.drop(columns="volume"), "missing required columns"),
    (lambda d: d.tz_localize(None), "tz-aware"),
    (lambda d: d.assign(high=1.0), "do not bound"),
    (lambda d: d.assign(low=-1.0, close=-0.5, open=-0.5, high=0.0), "non-positive"),
])
def test_validate_frame_rejects_bad_bars(mutate, message):
    with pytest.raises(ValueError, match=message):
        validate_frame(mutate(bars()), DataKind.BARS)


def test_to_utc_index_from_epoch_milliseconds():
    idx = to_utc_index([1704067200000], unit="ms")
    assert str(idx[0]) == "2024-01-01 00:00:00+00:00" and idx.name == "ts"


# ---- statistics ------------------------------------------------------------------------------------------------
def test_sharpe_matches_definition():
    r = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01])
    assert metrics.sharpe(r, 252) == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))


def test_max_drawdown():
    assert metrics.max_drawdown(pd.Series([100.0, 120.0, 90.0, 130.0])) == pytest.approx(-0.25)


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, 750)
    r = pd.Series((x - x.mean()) / x.std(ddof=1) * 0.01 + 0.001)     # exactly 0.10 Sharpe per period over 750 periods
    psr = metrics.probabilistic_sharpe(r, 0.0)
    few = metrics.deflated_sharpe(r, n_trials=2, sr_variance_per_period=0.002)
    many = metrics.deflated_sharpe(r, n_trials=500, sr_variance_per_period=0.002)
    assert 0.5 < psr <= 1.0 and many < few <= psr
    assert metrics.expected_max_sharpe(500, 0.002) > metrics.expected_max_sharpe(5, 0.002) > 0


def test_summarize_is_json_safe_on_flat_returns():
    out = metrics.summarize(pd.Series([0.0] * 10), 252)
    json.dumps(out)
    assert out["sharpe"] == 0.0 and out["max_drawdown"] == 0.0


# ---- strategies ------------------------------------------------------------------------------------------------
def closes(n=300, cols=("A", "B", "C", "D")):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-03", periods=n, freq="B", tz="UTC", name="ts")
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (n, len(cols))), axis=0)), index=idx, columns=list(cols))


@pytest.mark.parametrize("name", sorted(n for n, s in strategies.STRATEGIES.items() if not s.needs))
def test_every_strategy_returns_bounded_finite_weights_and_never_peeks(name):
    spec = strategies.STRATEGIES[name]
    px = closes(cols=("A", "B") if spec.max_instruments == 2 else ("A", "B", "C", "D"))
    w = strategies.run(name, px, {"periods_per_year": 252.0})
    assert list(w.columns) == list(px.columns) and not np.isinf(w.to_numpy()).any()
    assert w.isna().to_numpy().any() == (name == "buy_and_hold")    # only the hold-and-drift benchmark may leave gaps (NaN = hold)
    assert w.abs().sum(axis=1).max() <= 2.0 + 1e-9
    cut = 200  # weights up to `cut` must not change when the future is removed
    w_past = strategies.run(name, px.iloc[:cut], {"periods_per_year": 252.0})
    pd.testing.assert_frame_equal(w.iloc[:cut], w_past, check_freq=False)


def test_basis_carry_is_price_neutral_and_earns_the_funding():
    from mqlab.costs import ZERO, CostModel
    from mqlab.engines.vector import run_weights
    px = closes(n=120, cols=("SPOT",))
    px["PERP"] = px["SPOT"]                                              # the perpetual tracks spot exactly
    funding = pd.DataFrame({"SPOT": 0.0, "PERP": 0.0003}, index=px.index)  # longs pay 3 bp a bar, every bar
    w = strategies.run("basis_carry", px, {"funding": funding, "periods_per_year": 365.0}, lookback=7, threshold_bps_per_day=1.0)
    assert (w["SPOT"] == -w["PERP"]).all() and w["SPOT"].iloc[10:].eq(0.5).all() and w["SPOT"].iloc[:6].eq(0.0).all()
    res = run_weights(px, w, {"SPOT": ZERO, "PERP": CostModel(has_funding=True)}, funding=funding, capital=1000.0, lag=1)
    held = int((res.weights["PERP"] < 0).sum()) - 1                      # bars on which the short earned funding
    assert res.costs["funding"] < 0                                      # negative cost = income
    assert res.equity.iloc[-1] == pytest.approx(1000.0 * (1 + 0.5 * 0.0003) ** held, rel=2e-3)   # funding only: price moves cancel
    assert res.returns.std() < 0.0005


def test_strategy_parameters_outside_the_grid_are_rejected():
    with pytest.raises(ValueError, match="not one of the allowed"):
        strategies.validate_params("ts_momentum", {"lookback": 7})
    with pytest.raises(ValueError, match="unknown parameter"):
        strategies.validate_params("ts_momentum", {"code": "import os"})
    with pytest.raises(ValueError, match="unknown strategy"):
        strategies.validate_params("exec", {})


# ---- experiment database ---------------------------------------------------------------------------------------
def test_database_keeps_negative_results_and_exports_them(tmp_path):
    db = ExperimentDB(tmp_path / "x.sqlite")
    spec = {"strategy": "ts_momentum", "instruments": ["t:A"], "grid": {"lookback": [20, 60]}}
    hid, created = db.add_hypothesis(source="template", family="trend", market_type="equity", title="T", rationale="R", spec=spec)
    assert created and db.add_hypothesis(source="template", family="trend", market_type="equity", title="T", rationale="R", spec=spec) == (hid, False)
    eid = db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 20}, instruments=["t:A"],
                            interval="1d", start="2020", end="2021", status="ok", metrics_full={"sharpe": -0.3, "bad": float("nan")}, n_trades=4)
    db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 60}, instruments=["t:A"],
                      interval="1d", start="2020", end="2021", status="error", error="boom")
    db.add_verdict(hid, "negative", "test Sharpe below zero", best_experiment_id=eid, n_trials=2, deflated_sharpe=0.02)
    assert db.tested(spec) and db.counts() == {"hypotheses": 1, "experiments": 2, "failed_experiments": 1, "verdicts": {"negative": 1}}
    assert db.prior_results()[0]["verdict"] == "negative"
    line = json.loads(db.export_jsonl(tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["verdict"]["verdict"] == "negative" and len(line["experiments"]) == 2 and line["experiments"][0]["metrics_full"]["bad"] is None
    with pytest.raises(ValueError):
        db.add_verdict(hid, "amazing", "no")


# ---- registry honesty rules ------------------------------------------------------------------------------------
class _Fake(adapters.MarketAdapter):
    id, name, market_types = "fake_test", "Fake", (MarketType.EQUITY, MarketType.FUTURE)
    limitations = {MarketType.FUTURE: "continuous contract only"}
    verify_spec = ({"symbol": "A", "min_rows": 3},)

    def list_instruments(self, **f):
        return [self.instrument("A")]

    def instrument(self, symbol):
        return Instrument(self.id, symbol, MarketType.EQUITY)

    def fetch(self, symbol, kind, start, end, interval):
        return bars()

    def cost_model(self, instrument):
        return CostModel(fee_bps=1.0)


@pytest.fixture
def fake_adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(adapter_base, "_ADAPTERS", {"fake_test": _Fake})
    monkeypatch.setattr(adapter_base, "_INSTANCES", {})
    monkeypatch.setattr(adapter_base, "_loaded", True)
    monkeypatch.setattr(adapter_base, "_IMPORT_ERRORS", {})
    monkeypatch.setattr(registry, "DECLARED_FILE", tmp_path / "declared.yaml")
    monkeypatch.setattr(registry, "VERIFICATION_DIR", tmp_path / "verification")
    monkeypatch.setattr(registry, "REGISTRY_DIR", tmp_path)
    (tmp_path / "exists.txt").write_text("x", encoding="utf-8")
    return tmp_path


def status(cov, entry_id):
    return next((e["status"], e["reason"]) for e in cov["entries"] if e["id"] == entry_id)


def test_registry_never_calls_unverified_code_supported(fake_adapter):
    assert status(registry.build(write=False), "fake_test/equity")[0] == "unsupported"


def test_registry_status_is_derived_from_real_verification_records(fake_adapter, monkeypatch):
    record = _Fake().verify().to_dict()
    assert record["ok"] and record["checks"][0]["rows"] == 5
    registry.save_verification("fake_test", {"data": record, "example": {"ok": True, "engines": ["vector"]}})
    s, reason = status(registry.build(write=False), "fake_test/equity")
    assert s == "partial" and "no reproducible example" in reason and "no test file" in reason      # files do not exist
    monkeypatch.setattr(registry, "example_path", lambda a: fake_adapter / "exists.txt")             # pretend both files exist
    monkeypatch.setattr(registry, "test_path", lambda a: fake_adapter / "exists.txt")
    cov = registry.build(write=False)
    assert status(cov, "fake_test/equity") == ("operational", "")
    assert status(cov, "fake_test/future") == ("partial", "continuous contract only")               # a declared limitation caps the status
    registry.save_verification("fake_test", {"data": {**record, "ok": False, "checks": [{"symbol": "A", "kind": "bars", "ok": False, "error": "HTTP 451"}]},
                                             "example": {}})
    s, reason = status(registry.build(write=False), "fake_test/equity")
    assert s == "blocked" and "HTTP 451" in reason


def test_registry_reports_missing_credentials_as_blocked(fake_adapter, monkeypatch):
    monkeypatch.setattr(_Fake, "env_keys", ("MQLAB_TEST_NO_SUCH_KEY",))
    monkeypatch.delenv("MQLAB_TEST_NO_SUCH_KEY", raising=False)
    s, reason = status(registry.build(write=False), "fake_test/equity")
    assert s == "blocked" and "MQLAB_TEST_NO_SUCH_KEY" in reason
    assert _Fake().verify().ok is False


def test_declared_entries_cannot_claim_support(fake_adapter):
    (fake_adapter / "declared.yaml").write_text("- {id: x/option, market_type: option, name: X, status: operational, reason: trust me}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only 'blocked' or 'unsupported'"):
        registry.build(write=False)
    (fake_adapter / "declared.yaml").write_text("- {id: x/option, market_type: option, name: X, status: blocked, reason: paid OPRA data}\n", encoding="utf-8")
    assert status(registry.build(write=False), "x/option") == ("blocked", "paid OPRA data")


# ---- trading ban -----------------------------------------------------------------------------------------------
def test_live_trading_is_disabled_and_no_adapter_can_place_orders():
    assert safety.LIVE_TRADING_ENABLED is False
    with pytest.raises(safety.LiveTradingDisabled):
        safety.assert_no_live_trading()
    for adapter_id in adapters.adapter_ids():
        exposed = [m for m in safety.FORBIDDEN_ADAPTER_METHODS if hasattr(adapters.get(adapter_id), m)]
        assert not exposed, f"{adapter_id} exposes order/transfer methods: {exposed}"
