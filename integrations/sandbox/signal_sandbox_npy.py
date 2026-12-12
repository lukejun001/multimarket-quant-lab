"""Container entry point, binary transport ("npy-1"). Only this process imports generated Python.

Same job as experiments/signal_sandbox.py (JSON transport) and the same results to the last bit, but the panels arrive as
.npy files and the weights leave as raw bytes, so a panel of ten million cells needs no Python list of floats on either
side. Copied next to generated.py into the read-only /input mount by experiments/generated.py; the image only has to
provide Python, pandas and NumPy.

Input  /input/panel.json: {"format": "npy-1", "index": "<file>", "index_name": ..., "columns": [...],
                           "prices": "<file>", "volumes": "<file>" | null, "funding": "<file>" | null,
                           "features": null | {name: {"columns": [...], "file": "<file>"}}}
       each file is a little-endian float64 C-order .npy (int64 for the index) beside it; NaN means missing.
Output stdout: one line of JSON {"trials": [{"params": {...}, "error": "..."} | {"params": {...}, "weights": true}]} or
       {"error": "..."}, then, for each trial that has "weights", rows x columns little-endian float64 (NaN = hold) in order.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd

from signal_contract import parameter_sets, validate_weights


def load(directory: Path, name: str) -> np.ndarray:
    return np.load(directory / name, allow_pickle=False)


def evaluate() -> tuple[list[dict], list[np.ndarray]]:
    meta_path = Path(sys.argv[1])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != "npy-1":
        raise ValueError("unknown panel format")
    directory = meta_path.parent
    index = pd.to_datetime(load(directory, meta["index"]), unit="ns", utc=True).rename(meta["index_name"])

    def frame(key: str) -> pd.DataFrame | None:
        name = meta[key]
        return None if name is None else pd.DataFrame(load(directory, name), index=index, columns=meta["columns"])

    prices, volumes, funding = frame("prices"), frame("volumes"), frame("funding")
    features = None
    if meta.get("features") is not None:
        features = {name: pd.DataFrame(load(directory, block["file"]), index=index, columns=block["columns"])
                    for name, block in meta["features"].items()}
    strategy = runpy.run_path("/input/generated.py")
    params = parameter_sets(strategy.get("PARAM_GRID"))
    signal = strategy.get("signal")
    if not callable(signal):
        raise ValueError("generated file must define signal(prices, volumes, funding, params)")
    # A signal written before `features` existed takes four arguments and keeps working unchanged.
    takes_features = len(inspect.signature(signal).parameters) >= 5
    results, matrices = [], []
    for p in params:
        try:
            args = [prices.copy(), None if volumes is None else volumes.copy(), None if funding is None else funding.copy(), copy.deepcopy(p)]
            if takes_features:
                args.append(None if features is None else {k: v.copy() for k, v in features.items()})
            weights = signal(*args)
            values = validate_weights(weights, prices)
            results.append({"params": p, "weights": True})
            matrices.append(values)
        except Exception as exc:
            results.append({"params": p, "error": f"{type(exc).__name__}: {exc}"[:500]})
    return results, matrices


if __name__ == "__main__":
    real_stdout = sys.stdout.buffer
    with open("/dev/null", "w") as discard, contextlib.redirect_stdout(discard), contextlib.redirect_stderr(discard):
        try:
            trials, matrices = evaluate()
            header = {"trials": trials}
        except Exception as exc:
            header, matrices = {"error": f"{type(exc).__name__}: {exc}"[:500]}, []
    real_stdout.write(json.dumps(header, allow_nan=False).encode("utf-8") + b"\n")
    for values in matrices:
        real_stdout.write(memoryview(np.ascontiguousarray(values, dtype="<f8")).cast("B"))
    real_stdout.flush()
