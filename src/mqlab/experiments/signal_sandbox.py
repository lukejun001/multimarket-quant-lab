"""Container entry point. Only this process imports generated Python."""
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


def evaluate() -> list[dict]:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    index = pd.to_datetime(payload["index"], unit="ns", utc=True).rename(payload["index_name"])

    def frame(key: str) -> pd.DataFrame | None:
        rows = payload[key]
        return None if rows is None else pd.DataFrame(rows, index=index, columns=payload["columns"], dtype=float)

    prices, volumes, funding = frame("prices"), frame("volumes"), frame("funding")
    features = None
    if payload.get("features") is not None:
        features = {name: pd.DataFrame(block["rows"], index=index, columns=block["columns"], dtype=float)
                    for name, block in payload["features"].items()}
    strategy = runpy.run_path("/input/generated.py")
    params = parameter_sets(strategy.get("PARAM_GRID"))
    signal = strategy.get("signal")
    if not callable(signal):
        raise ValueError("generated file must define signal(prices, volumes, funding, params)")
    # A signal written before `features` existed takes four arguments and keeps working unchanged.
    takes_features = len(inspect.signature(signal).parameters) >= 5
    results = []
    for p in params:
        try:
            args = [prices.copy(), None if volumes is None else volumes.copy(), None if funding is None else funding.copy(), copy.deepcopy(p)]
            if takes_features:
                args.append(None if features is None else {k: v.copy() for k, v in features.items()})
            weights = signal(*args)
            values = validate_weights(weights, prices)
            results.append({"params": p, "weights": np.where(np.isnan(values), None, values).tolist()})
        except Exception as exc:
            results.append({"params": p, "error": f"{type(exc).__name__}: {exc}"[:500]})
    return results


if __name__ == "__main__":
    with open("/dev/null", "w") as discard, contextlib.redirect_stdout(discard), contextlib.redirect_stderr(discard):
        try:
            result = {"trials": evaluate()}
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"[:500]}
    print(json.dumps(result, allow_nan=False))
