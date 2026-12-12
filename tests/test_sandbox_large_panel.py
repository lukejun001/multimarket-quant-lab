"""The sandbox's binary ("npy") transport, made for panels of ten million cells (a point-in-time S&P 500 universe:
1,251 columns x ~7,800 daily bars, ~60 % NaN). Offline: a fake `docker run` executes the container's own entry script
in this process on the staged /input directory, so both transports, the host-side validation and the clean-up run
without Docker. One Docker-marked test at the end runs the real container."""
from __future__ import annotations

import builtins
import io
import json
import os
from pathlib import Path
import pickle
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

from mqlab import settings  # noqa: F401  (imported first: the package sets up its paths)
from mqlab.api import BacktestInputs
from mqlab.experiments import generated

COLUMNS = 1300
ROOT = Path(generated.__file__).resolve().parents[3]
NPY_ENTRY = ROOT / "integrations" / "sandbox" / "signal_sandbox_npy.py"
JSON_ENTRY = Path(generated.__file__).resolve().parent / "signal_sandbox.py"


def panel(rows: int = 120, columns: int = COLUMNS, seed: int = 7) -> BacktestInputs:
    """Index members come and go: each column has prices only inside its own window (about 60 % of cells NaN), a few
    non-finite cells and negative zeros to be sure they travel exactly."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2020-01-01 21:00", periods=rows, freq="B", tz="UTC", name="ts")
    names = [f"crsp:{10000 + int(k)}" for k in rng.permutation(columns)]            # not in sorted order
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (rows, columns)), axis=0))
    start = rng.integers(0, rows, columns)
    stop = np.minimum(rows, start + rng.integers(rows // 4, rows, columns))
    rows_ix = np.arange(rows)[:, None]
    window = (rows_ix >= start) & (rows_ix < stop)
    close[~window] = np.nan
    close[3, 1] = -0.0
    close[4, 2] = np.inf                                   # the JSON transport turns this into a missing value; so must npy
    volume = np.where(window, rng.integers(1, 10**7, (rows, columns)).astype(float), np.nan)
    prices = pd.DataFrame(close, index=index, columns=names)
    features = {"open": prices * 1.001, "high": prices * 1.01, "low": prices * 0.99,
                "calendar": pd.DataFrame({"day_of_week": index.day_of_week.astype(float)}, index=index),
                "context": pd.DataFrame({"vix": rng.normal(20, 3, rows)}, index=index)}
    return BacktestInputs(prices, pd.DataFrame(volume, index=index, columns=names), None, {}, {}, 252, "1d", features)


class FakeDocker:
    """Stands in for subprocess.Popen on the `docker run ...` command: runs the entry script named in it, in this
    process, on the staged directory, and serves its stdout. Records what it was given."""
    runs: list[dict] = []

    def __init__(self, command, stdout=None, stderr=None):
        source = next(arg for arg in command if arg.startswith("type=bind")).split("source=")[1].split(",")[0]
        entry = Path(next(arg for arg in command if arg.startswith("/input/")))
        stage = Path(source)
        self.seen = {"files": sorted(p.name for p in stage.iterdir()), "command": command}
        FakeDocker.runs.append(self.seen)
        self.stdout = io.BytesIO(run_entry(stage / entry.name, stage))
        self.returncode = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        pass


def run_entry(script: Path, stage: Path) -> bytes:
    """Run a container entry script as `python <script> /input/panel.json` would, with /input mapped to `stage`."""
    real_run_path, argv, stdout, real_open = runpy.run_path, sys.argv, sys.stdout, builtins.open
    sink = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")

    def run_path(path, *args, **kwargs):
        return real_run_path(str(stage / "generated.py") if path == "/input/generated.py" else path, *args, **kwargs)

    runpy.run_path = run_path
    builtins.open = lambda file, *args, **kwargs: real_open(os.devnull if file == "/dev/null" else file, *args, **kwargs)   # no /dev/null on Windows
    sys.argv = [str(script), str(stage / "panel.json")]
    sys.stdout = sink
    sys.path.insert(0, str(stage))
    for name in ("signal_contract",):
        sys.modules.pop(name, None)
    try:
        real_run_path(str(script), run_name="__main__")
        sink.flush()
        return sink.buffer.getvalue()
    finally:
        runpy.run_path, sys.argv, sys.stdout, builtins.open = real_run_path, argv, stdout, real_open
        sys.path.remove(str(stage))
        sys.modules.pop("signal_contract", None)


@pytest.fixture
def offline_docker(monkeypatch, tmp_path):
    monkeypatch.setattr(generated, "ensure_image", lambda: None)
    monkeypatch.setattr(generated.subprocess, "Popen", FakeDocker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    FakeDocker.runs = []
    return tmp_path


# The entry script prints the old JSON to sys.stdout (text); the new one writes bytes to sys.stdout.buffer. The fake gives
# both a TextIOWrapper over one BytesIO, which serves each.

DUMP = """
import pickle
PARAM_GRID = {{"k": [1, 2]}}
def signal(prices, volumes, funding, params, features):
    pickle.dump((prices, volumes, funding, features), open(r"{path}", "wb"))
    return prices.rank(axis=1).sub(prices.rank(axis=1).mean(axis=1), axis=0) * params["k"]
"""


def test_both_transports_give_bit_identical_weights_and_the_code_sees_identical_inputs(offline_docker):
    data = panel()
    seen = {}
    weights = {}
    for transport in ("json", "npy"):
        path = offline_docker / f"seen-{transport}.pkl"
        weights[transport] = generated.sandbox(DUMP.format(path=path), data, len(data.prices), transport=transport)
        seen[transport] = pickle.loads(path.read_bytes())
    for old, new in zip(weights["json"], weights["npy"]):
        assert old["params"] == new["params"] and "error" not in old and "error" not in new
        assert old["weights"].dtype == new["weights"].dtype == np.float64 and old["weights"].shape == new["weights"].shape == data.prices.shape
        assert np.array_equal(old["weights"].view("u8"), new["weights"].view("u8"))             # every bit, NaN positions included
        assert new["weights"].flags.writeable
    assert np.isnan(weights["npy"][0]["weights"]).mean() > 0.5                                   # the panel really is NaN-heavy
    old_in, new_in = seen["json"], seen["npy"]
    assert [type(x) for x in old_in] == [type(x) for x in new_in]
    for a, b in zip(old_in[:3], new_in[:3]):
        if a is None:
            assert b is None
            continue
        pd.testing.assert_frame_equal(a, b, check_exact=True, check_freq=True)
        assert str(b.index.tz) == "UTC" and b.index.name == "ts" and list(b.columns) == list(data.prices.columns)
        assert all(dtype == np.float64 for dtype in b.dtypes)
        assert np.array_equal(a.to_numpy().view("u8"), b.to_numpy().view("u8"))
    assert old_in[2] is None and new_in[2] is None                                                # no funding was sent
    assert sorted(old_in[3]) == sorted(new_in[3]) == ["calendar", "context", "high", "low", "open"]
    for name in old_in[3]:
        pd.testing.assert_frame_equal(old_in[3][name], new_in[3][name], check_exact=True)
    assert np.isnan(new_in[0].iloc[4, 2]) and np.signbit(new_in[0].iloc[3, 1])                    # inf became missing, -0.0 stayed -0.0


def test_the_binary_transport_runs_the_look_ahead_check_and_leaves_nothing_behind(offline_docker):
    data = panel(rows=60, columns=40)
    ok = "PARAM_GRID = {}\ndef signal(prices, volumes, funding, params): return prices.shift(1).rank(axis=1)"
    bad = "PARAM_GRID = {}\ndef signal(prices, volumes, funding, params): return prices.shift(-1).rank(axis=1)"
    assert "error" not in generated.checked_signals(ok, data)[0]
    assert generated.checked_signals(bad, data)[0]["error"].startswith("look-ahead:")
    assert len(FakeDocker.runs) == 7 + 2 and all("signal_sandbox_npy.py" in " ".join(r["command"]) for r in FakeDocker.runs)
    assert list(offline_docker.glob("mqlab-signal-*")) == []                                       # every staging directory is gone


def test_what_is_staged_and_mounted(offline_docker):
    data = panel(rows=30, columns=20)
    generated.sandbox("PARAM_GRID = {}\ndef signal(prices, volumes, funding, params): return prices * 0", data, 30)
    seen = FakeDocker.runs[0]
    # nothing named by the code but the always-sent inputs: prices, volumes, open, high, low, calendar, context
    assert seen["files"] == sorted(["generated.py", "panel.json", "index.npy", "prices.npy", "volumes.npy", "signal_contract.py", "signal_sandbox_npy.py",
                                    *(f"feature-{k}.npy" for k in range(5))])
    command = seen["command"]
    assert command[command.index("--network") + 1] == "none" and "--read-only" in command
    assert [a for a in command if a.startswith("type=bind")] == [a for a in command if a.endswith(",target=/input,readonly")]
    assert sum(a == "--mount" for a in command) == 1                                              # one mount, read-only


def test_panel_json_describes_the_files_and_the_inputs_not_named_are_not_sent(offline_docker, monkeypatch):
    data = panel(rows=30, columns=20)
    data.features["sec_revenue"] = data.prices * 2
    captured = {}
    real = generated._stage_npy
    monkeypatch.setattr(generated, "_stage_npy", lambda stage, prices, d: captured.update(meta=real(stage, prices, d)) or captured["meta"])
    generated.sandbox("PARAM_GRID = {}\ndef signal(prices, volumes, funding, params, features): return prices * 0", data, 30)
    assert "sec_revenue" not in captured["meta"]["features"]
    generated.sandbox("PARAM_GRID = {}\ndef signal(prices, volumes, funding, params, features): return features['sec_revenue'] * 0", data, 30)
    assert "sec_revenue" in captured["meta"]["features"]
    meta = captured["meta"]
    assert meta["format"] == "npy-1" and meta["funding"] is None and meta["index_name"] == "ts" and len(meta["columns"]) == 20


# ---- the host never trusts the container's bytes ------------------------------------------------------------------------
def reply(header: dict, *blocks: np.ndarray, raw: bytes = b"") -> bytes:
    return json.dumps(header).encode() + b"\n" + b"".join(np.ascontiguousarray(b, dtype="<f8").tobytes() for b in blocks) + raw


@pytest.fixture
def prices() -> pd.DataFrame:
    return pd.DataFrame(np.ones((4, 3)), index=pd.date_range("2024-01-01", periods=4, tz="UTC"), columns=list("abc"))


def test_a_well_formed_reply_is_accepted(prices):
    w = np.arange(12.0).reshape(4, 3)
    w[1, 1] = np.nan
    out = generated._parse_npy(reply({"trials": [{"params": {"k": 1}, "weights": True}, {"params": {"k": 2}, "error": "x" * 900}]}, w), prices)
    assert out[0]["params"] == {"k": 1} and np.array_equal(out[0]["weights"], w, equal_nan=True) and len(out[1]["error"]) == 500


@pytest.mark.parametrize("raw", [
    b"",                                                                                       # no header at all
    b"not json\n",
    reply({"trials": []}),                                                                     # no trials
    reply({"trials": [{"params": {}, "weights": True}] * 9}, *[np.zeros((4, 3))] * 9),         # too many
    reply({"trials": [{"params": {}, "weights": True}]}, np.zeros((4, 3)))[:-8],               # truncated
    reply({"trials": [{"params": {}, "weights": True}]}, np.zeros((4, 3)), raw=b"\0" * 8),     # trailing bytes
    reply({"trials": [{"params": {}, "weights": True}]}, np.zeros((3, 3))),                    # wrong shape
    reply({"trials": [{"params": {}, "weights": True}]}),                                      # weights announced, none sent
    reply({"trials": [{"params": {}}]}),                                                       # neither error nor weights
    reply({"trials": [{"params": [], "weights": True}]}, np.zeros((4, 3))),                    # params not a dict
    reply({"trials": [{"params": {}, "weights": "yes"}]}, np.zeros((4, 3))),
    reply({"trials": [{"params": {}, "weights": True}]}, np.full((4, 3), np.inf)),             # infinity
    reply({"trials": [{"params": {}, "weights": True}]}, np.full((4, 3), -np.inf)),
    reply({"trials": ["x"]}),
])
def test_a_malformed_reply_is_an_invalid_response_not_weights(prices, monkeypatch, raw):
    monkeypatch.setattr(generated, "ensure_image", lambda: None)
    with pytest.raises((AttributeError, KeyError, TypeError, json.JSONDecodeError)):
        generated._parse_npy(raw, prices)


def test_the_container_reporting_an_error_is_a_value_error_as_before(prices):
    with pytest.raises(ValueError, match="boom"):
        generated._parse_npy(reply({"error": "boom"}), prices)


def test_sandbox_turns_bad_output_into_a_sandbox_error_and_still_cleans_up(offline_docker, monkeypatch):
    class Garbage(FakeDocker):
        def __init__(self, command, stdout=None, stderr=None):
            super().__init__(command, stdout, stderr)
            self.stdout = io.BytesIO(reply({"trials": [{"params": {}, "weights": True}]}, np.zeros((2, 2))))

    monkeypatch.setattr(generated.subprocess, "Popen", Garbage)
    data = panel(rows=10, columns=5)
    with pytest.raises(generated.SandboxError, match="invalid response"):
        generated.sandbox("PARAM_GRID = {}\ndef signal(prices, volumes, funding, params): return prices", data, 10)
    assert list(offline_docker.glob("mqlab-signal-*")) == []


def test_output_over_the_limit_is_refused_and_an_unknown_transport_is_rejected(offline_docker, monkeypatch):
    data = panel(rows=10, columns=5)
    monkeypatch.setattr(generated, "limits", lambda cells, timeout=45: (10.0, 16, "512m"))
    monkeypatch.setattr(generated, "MAX_BYTES", 16)
    with pytest.raises(generated.SandboxError, match="size limit"):
        generated.sandbox("PARAM_GRID = {}\ndef signal(prices, volumes, funding, params): return prices", data, 10, transport="json")
    with pytest.raises(ValueError, match="transport"):
        generated.sandbox("x", data, 10, transport="pickle")
    assert list(offline_docker.glob("mqlab-signal-*")) == []


def test_a_code_error_travels_in_the_header_and_other_parameter_sets_still_return_weights(offline_docker):
    source = ("PARAM_GRID = {'k': [0, 1]}\ndef signal(prices, volumes, funding, params):\n"
              "    if params['k'] == 0: raise RuntimeError('no good')\n    return prices * 0")
    data = panel(rows=10, columns=5)
    out = generated.sandbox(source, data, 10)
    assert out[0]["error"] == "RuntimeError: no good" and "weights" not in out[0] and out[1]["weights"].shape == (10, 5)


# ---- the real container ----------------------------------------------------------------------------------------------------
def _docker() -> bool:
    if os.environ.get("MQLAB_OFFLINE") == "1":
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.live
@pytest.mark.skipif(not _docker(), reason="Docker is not running here")
def test_real_container_gives_the_same_weights_over_both_transports_on_a_nan_heavy_wide_panel():
    data = panel(rows=90, columns=COLUMNS)
    source = ("PARAM_GRID = {'k': [1, 2]}\n"
              "def signal(prices, volumes, funding, params, features):\n"
              "    r = (prices / prices.shift(20) - 1).rank(axis=1, pct=True)\n"
              "    return (r - 0.5) * params['k'] * (features['open'] / prices).fillna(1.0)\n")
    old = generated.sandbox(source, data, 90, transport="json")
    new = generated.sandbox(source, data, 90, transport="npy")
    assert len(old) == len(new) == 2
    for a, b in zip(old, new):
        assert a["params"] == b["params"] and "error" not in a and "error" not in b
        assert np.array_equal(a["weights"].view("u8"), b["weights"].view("u8"))
    assert "error" not in generated.checked_signals(source, data)[0]
