import numpy as np
import pandas as pd

PARAM_GRID = {
    "dollar_move_pct": [0.4, 0.7],
    "sign_only": [True, False],
}

_EXPORT = {"XLK", "XLI", "XLB", "XLE", "XLY"}
_DOMESTIC = {"XLP", "XLU", "XLV", "XLF"}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if features is None or not isinstance(features, dict):
        return out
    ctx = features.get("context")
    if ctx is None or not hasattr(ctx, "columns") or "dollar_index" not in ctx.columns:
        return out

    threshold = float(params["dollar_move_pct"])
    sign_only = bool(params.get("sign_only", True))

    dxy = pd.to_numeric(ctx["dollar_index"], errors="coerce").astype(float)
    if not dxy.index.equals(prices.index):
        dxy = (
            dxy.reindex(dxy.index.union(prices.index))
            .sort_index()
            .ffill()
            .reindex(prices.index)
        )
    move_pct = (dxy / dxy.shift(1) - 1.0) * 100.0
    move_pct = move_pct.replace([np.inf, -np.inf], np.nan)

    cols = list(prices.columns)
    close = prices.to_numpy(dtype=float)
    exp_idx = [i for i, c in enumerate(cols) if c in _EXPORT]
    dom_idx = [i for i, c in enumerate(cols) if c in _DOMESTIC]
    if not exp_idx or not dom_idx:
        return out

    move_arr = move_pct.to_numpy(dtype=float)
    fire = np.isfinite(move_arr) & (np.abs(move_arr) > threshold)

    last_target = None
    for t in np.flatnonzero(fire):
        m = float(move_arr[t])
        finite = np.isfinite(close[t])
        e_idx = [i for i in exp_idx if finite[i]]
        d_idx = [i for i in dom_idx if finite[i]]
        if not e_idx or not d_idx:
            continue
        if sign_only:
            gross = 1.0
        else:
            gross = min(1.0, abs(m) / (2.0 * threshold))
        leg = 0.5 * gross
        target = np.full(len(cols), np.nan)
        target[finite] = 0.0
        if m > 0.0:
            for i in d_idx:
                target[i] = leg / len(d_idx)
            for i in e_idx:
                target[i] = -leg / len(e_idx)
        else:
            for i in e_idx:
                target[i] = leg / len(e_idx)
            for i in d_idx:
                target[i] = -leg / len(d_idx)
        if last_target is not None and np.allclose(
            target, last_target, rtol=0.0, atol=1e-9, equal_nan=True
        ):
            continue
        out.iloc[t] = target
        last_target = target
    return out
