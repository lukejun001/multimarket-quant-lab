import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [10, 21, 42],
    "tail_frac": [0.1, 0.2],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    lookback = int(params["lookback"])
    tail_frac = float(params["tail_frac"])

    if len(prices.index) <= lookback:
        return out

    px = prices.astype(float)
    trailing = px / px.shift(lookback) - 1.0
    trailing_arr = trailing.to_numpy(dtype=float)
    px_arr = px.to_numpy(dtype=float)

    months = pd.DatetimeIndex(prices.index).month
    new_month = np.zeros(len(months), dtype=bool)
    new_month[1:] = months[1:] != months[:-1]

    for t in np.flatnonzero(new_month):
        rets = trailing_arr[t]
        valid = np.isfinite(rets) & np.isfinite(px_arr[t])
        n = int(valid.sum())
        if n < 20:
            continue

        idx = np.flatnonzero(valid)
        vals = rets[idx]

        k = int(np.floor(n * tail_frac))
        if k < 1:
            continue
        k = min(k, n // 2)

        order = np.argsort(vals, kind="mergesort")
        losers = idx[order[:k]]
        winners = idx[order[-k:]]

        row = np.zeros(px_arr.shape[1], dtype=float)
        row[losers] = 0.5 / k
        row[winners] = -0.5 / k
        out.iloc[t] = row

    return out
