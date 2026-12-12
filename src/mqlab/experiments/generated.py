"""Evaluate RD-Agent Python in disposable, offline containers and judge it with the lab."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd

from mqlab import settings
from mqlab.api import BacktestInputs, Lab
from mqlab.experiments import behaviour, workflow
from mqlab.experiments.signal_contract import cap_weights, check_prefix
from mqlab.experiments.workflow import Trial, backtest_trial
from mqlab.paths import EXPERIMENTS_DIR, REPO_ROOT
from mqlab.strategies import run

IMAGE = "mqlab-sandbox:1"      # built from integrations/sandbox/Dockerfile
MAX_BYTES = 32 * 1024 * 1024
#: The limits above and below were set for panels of up to this many price cells (rows x instruments). A larger panel
#: (ten years of 15-minute bars, or dozens of stocks) gets proportionally more time and output, and more memory.
BASE_CELLS = 50_000
#: Above this many cells (the 502-stock panel is 1.4 million; a point-in-time index since 1996 is 9.7 million) the container
#: gets 4g: the code holds the sent frames twice (its own copies) plus every temporary it makes, ~90 bytes per cell for a
#: plain momentum rule, and a rule must stay under half its cap with room for a less tidy one.
HUGE_CELLS = 3_000_000


def limits(cells: int, timeout: float = 45) -> tuple[float, int, str]:
    """(seconds, output bytes, container memory) allowed for a panel of `cells` price cells."""
    scale = max(1.0, cells / BASE_CELLS)
    return min(timeout * scale, 900.0), int(MAX_BYTES * min(scale, 16.0)), "512m" if scale <= 1.0 else "2g" if cells <= HUGE_CELLS else "4g"
STRATEGY = "generated"


class SandboxError(RuntimeError):
    """The sandbox could not return a usable result."""


_image_ready = False


def ensure_image() -> None:
    """Build the sandbox image once if this machine does not have it (the only step that needs the network)."""
    global _image_ready
    if _image_ready:
        return
    try:
        if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=60).returncode != 0:
            built = subprocess.run(["docker", "build", "--quiet", "--tag", IMAGE, str(REPO_ROOT / "integrations" / "sandbox")],
                                   capture_output=True, text=True, timeout=1800)
            if built.returncode != 0:
                raise SandboxError(f"could not build {IMAGE}: {built.stderr.strip()[-300:]}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError("Docker is unavailable") from exc
    _image_ready = True


#: Inputs every signal is sent. The others (the per-instrument inputs of mqlab/instrument_inputs.py: up to three dozen
#: frames, each as large as the price panel) are sent only to code whose text names their key.
ALWAYS_SENT = ("open", "high", "low", "context", "calendar")


def sent_features(source: str, features: dict[str, pd.DataFrame] | None) -> dict[str, pd.DataFrame] | None:
    if features is None:
        return None
    return {name: frame for name, frame in features.items() if name in ALWAYS_SENT or name in source}


#: How the panels reach the container. "npy" (default): one little-endian float64 .npy file per frame in the staged,
#: read-only /input directory, and the weights come back as raw bytes after a one-line JSON header
#: (integrations/sandbox/signal_sandbox_npy.py). "json": every frame as nested JSON lists in panel.json and the weights as
#: JSON (experiments/signal_sandbox.py), the original transport; the two give bit-identical weights, and JSON stays
#: selectable (`sandbox(..., transport="json")`) as the reference the binary one is tested against.
TRANSPORT = "npy"
SANDBOX_DIR = REPO_ROOT / "integrations" / "sandbox"


def _json_payload(prices: pd.DataFrame, data: BacktestInputs) -> dict:
    def rows(frame: pd.DataFrame | None, columns=None) -> list | None:
        if frame is None:
            return None
        values = frame.reindex(index=prices.index, columns=prices.columns if columns is None else columns).to_numpy(dtype=float)
        return np.where(np.isfinite(values), values, None).tolist()

    return {"index": prices.index.as_unit("ns").asi8.tolist(), "index_name": prices.index.name,
            "columns": list(prices.columns), "prices": rows(prices), "volumes": rows(data.volumes), "funding": rows(data.funding),
            "features": None if data.features is None else {name: {"columns": list(frame.columns), "rows": rows(frame, list(frame.columns))}
                                                             for name, frame in data.features.items()}}


def _stage_npy(stage: Path, prices: pd.DataFrame, data: BacktestInputs) -> dict:
    """Write each frame as its own .npy file (float64, NaN for missing or non-finite, on the price index) and return the
    small JSON description of them. One frame at a time, so the host never holds more than one extra copy of a panel."""
    def save(name: str, frame: pd.DataFrame | None, columns=None) -> str | None:
        if frame is None:
            return None
        values = frame.reindex(index=prices.index, columns=prices.columns if columns is None else columns).to_numpy(dtype=float)
        np.save(stage / name, np.ascontiguousarray(np.where(np.isfinite(values), values, np.nan), dtype="<f8"), allow_pickle=False)
        return name

    np.save(stage / "index.npy", np.ascontiguousarray(prices.index.as_unit("ns").asi8, dtype="<i8"), allow_pickle=False)
    meta = {"format": "npy-1", "index": "index.npy", "index_name": prices.index.name, "columns": list(prices.columns),
            "prices": save("prices.npy", prices), "volumes": save("volumes.npy", data.volumes), "funding": save("funding.npy", data.funding),
            "features": None}
    if data.features is not None:
        meta["features"] = {name: {"columns": list(frame.columns), "file": save(f"feature-{k}.npy", frame, list(frame.columns))}
                            for k, (name, frame) in enumerate(data.features.items())}
    return meta


def _parse_json(raw: bytes, prices: pd.DataFrame) -> list[dict]:
    result = json.loads(raw)
    if isinstance(result.get("error"), str):
        raise ValueError(result["error"][:500])
    trials = result["trials"]
    if not isinstance(trials, list) or not 1 <= len(trials) <= 8:
        raise TypeError("wrong number of trials")
    # Validate the wire format independently before using any sandbox output.
    for trial in trials:
        if not isinstance(trial["params"], dict):
            raise TypeError("invalid params")
        json.dumps(trial["params"], allow_nan=False)
        if "error" in trial:
            trial["error"] = str(trial["error"])[:500]
            continue
        matrix = trial["weights"]
        if len(matrix) != len(prices) or any(
            len(row) != len(prices.columns) or any(v is not None and type(v) not in (int, float) for v in row)
            for row in matrix
        ):
            raise TypeError("invalid weight matrix")
        values = np.asarray(matrix, dtype=float)
        if np.isinf(values).any() or any(isinstance(v, float) and np.isnan(v) for row in matrix for v in row):
            raise TypeError("non-finite weights on the wire")
        trial["weights"] = values
    return trials


def _parse_npy(raw: bytes, prices: pd.DataFrame) -> list[dict]:
    """The JSON header line, then one rows x columns little-endian float64 block per trial that has weights (NaN = hold)."""
    end = raw.find(b"\n")
    if end < 0:
        raise TypeError("no header")
    result = json.loads(raw[:end])
    if isinstance(result.get("error"), str):
        raise ValueError(result["error"][:500])
    trials = result["trials"]
    if not isinstance(trials, list) or not 1 <= len(trials) <= 8:
        raise TypeError("wrong number of trials")
    shape = prices.shape
    cells = shape[0] * shape[1]
    ok = [t for t in trials if isinstance(t, dict) and "error" not in t]
    if len(raw) - (end + 1) != len(ok) * cells * 8:
        raise TypeError("invalid weight matrix")
    offset = end + 1
    for trial in trials:
        if not isinstance(trial["params"], dict):
            raise TypeError("invalid params")
        json.dumps(trial["params"], allow_nan=False)
        if "error" in trial:
            trial["error"] = str(trial["error"])[:500]
            trial.pop("weights", None)
            continue
        if trial.get("weights") is not True:
            raise TypeError("invalid weight matrix")
        values = np.frombuffer(raw, dtype="<f8", count=cells, offset=offset).reshape(shape).astype(float)   # a private, writable copy
        offset += cells * 8
        if np.isinf(values).any():
            raise TypeError("non-finite weights on the wire")
        trial["weights"] = values
    return trials


def sandbox(source: str, data: BacktestInputs, count: int, timeout: float = 45, transport: str | None = None) -> list[dict]:
    """Send only the requested slice and accept bounded data back from Docker (see TRANSPORT)."""
    transport = transport or TRANSPORT
    if transport not in ("npy", "json"):
        raise ValueError(f"unknown sandbox transport {transport!r}")
    ensure_image()
    data = data.head(count)
    data.features = sent_features(source, data.features)
    prices = data.prices
    timeout, max_bytes, memory = limits(prices.size, timeout)
    if transport == "npy":
        max_bytes = max(max_bytes, 8 * 8 * prices.size + MAX_BYTES // 32)      # up to eight parameter sets of raw float64 weights
    path = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="mqlab-signal-") as directory:
        stage = Path(directory)
        stage.chmod(0o755)  # The sandbox runs as an unprivileged UID.
        (stage / "generated.py").write_text(source, encoding="utf-8")
        if transport == "json":
            (stage / "panel.json").write_text(json.dumps(_json_payload(prices, data), allow_nan=False), encoding="utf-8")
            entry, files = "signal_sandbox.py", [path / "signal_sandbox.py", path / "signal_contract.py"]
        else:
            (stage / "panel.json").write_text(json.dumps(_stage_npy(stage, prices, data), allow_nan=False), encoding="utf-8")
            entry, files = "signal_sandbox_npy.py", [SANDBOX_DIR / "signal_sandbox_npy.py", path / "signal_contract.py"]
        for file in files:
            (stage / file.name).write_bytes(file.read_bytes())
        for file in stage.iterdir():
            file.chmod(0o644)
        name = f"mqlab-signal-{uuid4().hex}"
        # Docker can add client-configured proxy variables to containers. They may contain credentials.
        proxy_env = [arg for key in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
                     for arg in ("--env", f"{key}=", "--env", f"{key.lower()}=")]
        command = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none",
                   "--memory", memory, "--memory-swap", memory, "--cpus", "1", "--pids-limit", "48",
                   "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--log-driver", "none",
                   "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=32m", "--env", "OPENBLAS_NUM_THREADS=1",
                   "--env", "OMP_NUM_THREADS=1", *proxy_env, "--mount", f"type=bind,source={stage},target=/input,readonly",
                   "--entrypoint", "python", IMAGE, "-B", f"/input/{entry}", "/input/panel.json"]
        deadline = monotonic() + timeout
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    output = pool.submit(proc.stdout.read, max_bytes + 1)
                    try:
                        raw = output.result(timeout=max(0, deadline - monotonic()))
                        if len(raw) > max_bytes:
                            raise SandboxError("sandbox output exceeded the size limit")
                        status = proc.wait(timeout=max(0, deadline - monotonic()))
                    except (TimeoutError, subprocess.TimeoutExpired) as exc:
                        raise SandboxError(f"sandbox timed out after {timeout:g}s") from exc
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, timeout=10, check=False)
        except OSError as exc:
            raise SandboxError("Docker is unavailable") from exc
    if status != 0:
        raise SandboxError(f"sandbox exited with status {status}")
    try:
        return (_parse_npy if transport == "npy" else _parse_json)(raw, prices)
    except (AttributeError, KeyError, TypeError, OverflowError, json.JSONDecodeError) as exc:
        raise SandboxError("sandbox returned an invalid response") from exc


def checked_signals(source: str, data: BacktestInputs) -> list[dict]:
    """Compare raw weights before capping, using a fresh container for each history."""
    n = len(data.prices)
    if n < 3:
        raise ValueError("at least three price rows are required for the look-ahead check")
    full = sandbox(source, data, n)
    cuts = {max(1, min(n - 1, int(n * f))) for f in (0.2, 0.4, 0.6, 0.7, 0.9)} | {n - 1}
    for cut in sorted(cuts):
        if all("error" in t for t in full):
            break
        try:
            prefix = sandbox(source, data, cut)
            if [t["params"] for t in full] != [t["params"] for t in prefix]:
                raise ValueError("PARAM_GRID changed on truncated history")
        except (SandboxError, ValueError) as exc:
            for trial in full:
                trial.setdefault("error", f"truncated history ({cut} rows): {exc}")
            break
        for trial, short in zip(full, prefix):
            if "error" in trial:
                continue
            try:
                if "error" in short:
                    raise ValueError(f"signal failed on truncated history ({cut} rows): {short['error']}")
                check_prefix(trial["weights"], short["weights"])
            except ValueError as exc:
                trial["error"] = str(exc)
    return full


def archive(source: str) -> dict:
    """Keep the exact code for every attempt under its content hash."""
    content = source.encode("utf-8")
    digest = sha256(content).hexdigest()
    directory = EXPERIMENTS_DIR / "generated"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.py"
    if not path.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(content)
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return {"code_sha256": digest, "code_path": f"experiments/generated/{path.name}"}


def run_generated(lab: Lab, hypothesis: dict, source: str | None, revise: Callable[[str], str],
                  *, attempts: int = 3, leverage: float = 1.0, coding_error: str = "",
                  review: Callable[[str, str], str | None] | None = None) -> dict:
    """Record each attempt before sending its errors back to the coder, then run the shared judge.

    `revise(error)` returns a new file after an attempt was rejected. `review(code, description)`, when given, is called
    once with a description of what the code does (see `behaviour`) and returns a corrected file, or None when the code
    already does what the hypothesis says."""
    spec = hypothesis["spec"]
    if not np.isfinite(leverage) or leverage <= 0:
        raise ValueError("gross leverage limit must be finite and positive")

    def trials() -> Iterator[Trial]:
        code = source
        error = coding_error
        data, reviewed = None, False
        for attempt in range(1, attempts + 1):
            meta = {"attempt": attempt, "gross_target_limit": leverage}
            try:
                if code is None and attempt == 1:
                    raise ValueError(error)
                if code is None:
                    code = revise(error)
                meta.update(archive(code))
            except Exception as exc:
                error, code = str(exc), None
                yield Trial(STRATEGY, {}, error=error, status="error", meta=meta)
                continue
            if data is None:
                try:
                    data = lab.backtest_inputs(spec["instruments"], spec["start"], spec["end"], spec["interval"],
                                               needs_funding=spec["has_funding"], features=True)
                except Exception as exc:
                    error = f"market data unavailable: {type(exc).__name__}: {exc}"
                    yield Trial(STRATEGY, {}, error=error, status="error", meta=meta)
                    return
                benchmark = "buy_and_hold"
                yield backtest_trial(benchmark, {}, lambda: data.run(run(benchmark, data.prices, {}), benchmark, {}))
            try:
                candidates = checked_signals(code, data)
            except (SandboxError, ValueError) as exc:
                error = str(exc)
                yield Trial(STRATEGY, {}, error=error, status="error" if isinstance(exc, SandboxError) else "rejected", meta=meta)
                code = None
                continue
            errors = [t["error"] for t in candidates if "error" in t]
            if errors:
                error = "; ".join(dict.fromkeys(errors))[:1500]
                for t in candidates:
                    yield Trial(STRATEGY, t["params"], error=t.get("error", "another parameter set violated the signal contract"),
                                status="rejected", meta=meta)
                code = None
                continue
            # Before any backtest: what the code does (trades, holding period, cost of its turnover, time of day), from its
            # weights alone. Code that cannot be judged, or that spends more on trading than lab.toml allows, goes back to its
            # author here; it is never backtested, so its author learns nothing about results (the judge counts it as one trial).
            frames = [pd.DataFrame(cap_weights(t["weights"], leverage), index=data.prices.index, columns=data.prices.columns) for t in candidates]
            reports = [behaviour.describe(frame, data, t["params"]) for frame, t in zip(frames, candidates)]
            if attempt < attempts:
                stop = behaviour.problem(reports, int(workflow.DEFAULT_THRESHOLDS["min_trades"]), float(settings.get("research", "max_cost_per_year")))
                revised = None
                if not stop and review is not None and not reviewed:
                    reviewed = True                                  # once per idea: the author compares the description with the hypothesis
                    try:
                        revised = review(code, behaviour.text(reports, len(data.prices.columns), spec["interval"]))
                    except Exception:
                        revised = None                               # a failed review is not a reason to drop code that runs
                    if revised is not None and revised.strip() == code.strip():
                        revised = None
                if stop or revised is not None:
                    error = stop or "its author, shown what the code does, found that it did not match the hypothesis and rewrote it"
                    yield Trial(STRATEGY, {}, error=error, status="rejected", meta={**meta, "behaviour": reports[:8], "stopped_before_backtest": True})
                    code = revised
                    continue
            errors, most_trades, most_active = [], 0, 0
            for t, weights, report in zip(candidates, frames, reports):
                most_active = max(most_active, int((weights.fillna(0.0).abs().sum(axis=1) > 0).sum()))
                trial = backtest_trial(STRATEGY, t["params"],
                                       lambda: data.run(weights, STRATEGY, t["params"], gross_target_limit=leverage), {**meta, "behaviour": report})
                if trial.error:
                    errors.append(trial.error)
                elif trial.result is not None:
                    most_trades = max(most_trades, int(trial.result.n_trades))
                yield trial
            if len(errors) < len(candidates):
                needed = int(workflow.DEFAULT_THRESHOLDS["min_trades"])
                if most_trades >= needed or attempt == attempts:
                    return
                # It ran, but there is nothing to judge. The author is told how often it traded and nothing about what it
                # earned, so the revision cannot be steered by results. The revised file's runs count as further trials.
                error = (f"the signal ran, but its busiest parameter set traded only {most_trades} times in {len(data.prices)} bars and the lab cannot "
                         f"judge fewer than {needed} trades. Its weights were non-zero on {most_active} of those bars. The entry condition is almost never "
                         "true on this data. Check the logic and the units (returns are fractions, not percent or basis points; context values "
                         "are levels), and do not look for gaps between sessions in the calendar's us_session column: a US stock or ETF panel "
                         "has rows only inside the session, so use session_first_bar and session_last_bar. Make the rule act as often as the "
                         "hypothesis intends, without changing the idea.")
                code = None
                continue
            error = "; ".join(dict.fromkeys(errors))[:1500]
            code = None

    # positional: callers may wrap the judge; the instrument returns are read from the same cached panel when needed
    return workflow.judge_trials(lab.db, hypothesis, trials(), None, workflow.instrument_returns(lab, spec))
