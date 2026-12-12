import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [252], "n_side": [3, 5]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) == 0 or prices.shape[1] == 0:
        return out

    lookback = int(params["lookback"])
    n_side = int(params["n_side"])
    n_cols = prices.shape[1]
    if n_side < 1 or 2 * n_side > n_cols:
        return out

    px = prices.astype(float)
    rolling_max = px.rolling(window=lookback, min_periods=lookback).max()
    proximity = px / rolling_max

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    for t in np.flatnonzero(new_month):
        row = proximity.iloc[t].to_numpy(dtype=float)
        if not np.isfinite(row).all():
            continue
        order = np.argsort(row, kind="mergesort")
        weights = np.zeros(n_cols, dtype=float)
        weights[order[:n_side]] = -1.0 / n_side
        weights[order[-n_side:]] = 1.0 / n_side
        out.iloc[t] = weights

    return out
