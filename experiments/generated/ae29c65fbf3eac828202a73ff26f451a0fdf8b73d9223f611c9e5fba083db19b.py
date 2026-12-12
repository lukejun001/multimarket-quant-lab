import numpy as np
import pandas as pd

PARAM_GRID = {
    "skip": [126, 147],
    "quantile": [0.1, 0.2],
}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    n_bars = len(prices)
    if n_bars == 0:
        return out

    skip = int(params["skip"])
    lookback = 252
    q = float(params["quantile"])

    months = prices.index.month.to_numpy()
    new_month = np.zeros(n_bars, dtype=bool)
    if n_bars > 1:
        new_month[1:] = months[1:] != months[:-1]

    p = prices.to_numpy(dtype=float, copy=False)
    n_cols = p.shape[1]

    for t in np.flatnonzero(new_month):
        if t < lookback:
            continue

        current = p[t]
        past_skip = p[t - skip]
        past_lookback = p[t - lookback]

        current_ok = np.isfinite(current) & (current > 0.0)
        valid = (
            current_ok
            & np.isfinite(past_skip)
            & (past_skip > 0.0)
            & np.isfinite(past_lookback)
            & (past_lookback > 0.0)
        )

        valid_idx = np.flatnonzero(valid)
        if valid_idx.size < 2:
            continue

        scores = past_skip[valid_idx] / past_lookback[valid_idx] - 1.0
        finite = np.isfinite(scores)
        valid_idx = valid_idx[finite]
        scores = scores[finite]
        n = valid_idx.size
        if n < 2:
            continue

        k = int(np.floor(n * q))
        if k < 1:
            k = 1
        k = min(k, n // 2)
        if k < 1:
            continue

        order = np.argsort(scores, kind="mergesort")
        loser_pos = order[:k]
        winner_pos = order[-k:]

        row = np.full(n_cols, np.nan, dtype=float)
        row[np.flatnonzero(current_ok)] = 0.0
        row[valid_idx[winner_pos]] = 0.5 / k
        row[valid_idx[loser_pos]] = -0.5 / k
        out.iloc[t] = row

    return out
