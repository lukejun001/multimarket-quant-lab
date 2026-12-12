import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [63, 126],
    "quantile": [0.2, 0.3],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if prices.empty or volumes is None:
        return out

    px = prices.to_numpy(dtype=float)
    vol = volumes.to_numpy(dtype=float)
    n_rows, n_cols = px.shape

    ret = np.full((n_rows, n_cols), np.nan, dtype=float)
    if n_rows > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            ret[1:] = px[1:] / px[:-1] - 1.0
    ret[~np.isfinite(ret)] = np.nan

    with np.errstate(divide="ignore", invalid="ignore"):
        dollar_volume = px * vol
        illiq = np.abs(ret) / dollar_volume
    illiq[~np.isfinite(illiq)] = np.nan

    illiq = pd.DataFrame(illiq, index=prices.index, columns=prices.columns)
    lookback = int(params["lookback"])
    illiq_ma = illiq.rolling(window=lookback, min_periods=lookback).mean()
    illiq_arr = illiq_ma.to_numpy(dtype=float)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]
    q = float(params["quantile"])

    for t in np.flatnonzero(new_month):
        row_ill = illiq_arr[t]
        row_px = px[t]
        valid = np.isfinite(row_px) & np.isfinite(row_ill)
        n = int(valid.sum())
        if n < 10:
            continue

        ids = np.flatnonzero(valid)
        vals = row_ill[ids]
        order = np.argsort(vals, kind="mergesort")

        k = int(np.floor(q * n))
        if k < 2:
            k = 2
        if k > n // 2:
            k = n // 2
        if k < 1:
            continue

        short_ids = ids[order[:k]]
        long_ids = ids[order[-k:]]

        out.iloc[t] = 0.0
        out.iloc[t, short_ids] = -0.5 / k
        out.iloc[t, long_ids] = 0.5 / k

    return out
