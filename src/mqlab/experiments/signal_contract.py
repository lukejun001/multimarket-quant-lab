"""The small, trusted part of the signal protocol shared with the sandbox."""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd


def parameter_sets(grid: object) -> list[dict]:
    if not isinstance(grid, dict) or any(
        not isinstance(key, str) or not isinstance(values, list) or not values for key, values in grid.items()
    ):
        raise ValueError("PARAM_GRID must map strings to nonempty lists")
    if math.prod(map(len, grid.values())) > 8:
        raise ValueError("PARAM_GRID may have at most 8 combinations")
    keys = sorted(grid)
    params = [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]
    # Round-tripping verifies the values have the same meaning in Docker, the host, and the ledger.
    if json.loads(json.dumps(params, allow_nan=False)) != params:
        raise ValueError("PARAM_GRID values must round-trip through JSON")
    return params


def validate_weights(weights: object, prices: pd.DataFrame) -> np.ndarray:
    if not isinstance(weights, pd.DataFrame) or not weights.index.equals(prices.index) or not weights.columns.equals(prices.columns):
        raise ValueError("signal must return a DataFrame with exactly the input index and columns in order")
    if any(dtype.kind not in "biuf" for dtype in weights.dtypes):
        raise ValueError("weights must be real numeric values or NaN")
    values = weights.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("weights contain infinity")
    return values


def cap_weights(values: np.ndarray, limit: float = 1.0) -> np.ndarray:
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("gross leverage limit must be finite and positive")
    # Normalize by the largest component first so even very large finite inputs cannot overflow the gross sum.
    scale = np.maximum(np.max(np.nan_to_num(np.abs(values), nan=0.0), axis=1, keepdims=True), 1.0)
    scaled = values / scale
    gross = np.nansum(np.abs(scaled), axis=1, keepdims=True)
    with np.errstate(divide="ignore", over="ignore"):
        return scaled * np.minimum(scale, limit / gross)


def check_prefix(full: np.ndarray, prefix: np.ndarray) -> None:
    if not np.allclose(full[:len(prefix)], prefix, rtol=1e-9, atol=1e-12, equal_nan=True):
        raise ValueError(f"look-ahead: weights changed when history was truncated to {len(prefix)} rows")
