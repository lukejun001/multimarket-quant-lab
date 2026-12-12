import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [252], "frac": [0.10, 0.20]}


def signal(prices, volumes, funding, params, features):
    lookback = int(params["lookback"])
    frac = float(params["frac"])

    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    n = len(prices)
    if n == 0:
        return out

    # Proximity to the trailing 52-week high: close / max(close over last `lookback` bars).
    # min_periods == lookback requires `lookback` valid closes in the window, and the
    # window ends at the current bar, so nothing later leaks in.
    roll_max = prices.rolling(window=lookback, min_periods=lookback).max()
    prox = prices / roll_max

    months = prices.index.month.to_numpy()
    new_month = np.empty(n, dtype=bool)
    new_month[0] = True
    new_month[1:] = months[1:] != months[:-1]

    prox_vals = prox.to_numpy(dtype=float)
    price_vals = prices.to_numpy(dtype=float)
    ncols = prices.shape[1]

    for t in np.flatnonzero(new_month):
        p = prox_vals[t]
        price_row = price_vals[t]

        # Only names with a price today and a full trailing window are eligible.
        valid = np.isfinite(p) & np.isfinite(price_row)
        nvalid = int(valid.sum())
        if nvalid < 2:
            continue

        k = int(np.floor(frac * nvalid))
        if k < 1:
            k = 1
        if 2 * k > nvalid:
            k = nvalid // 2
        if k < 1:
            continue

        valid_idx = np.flatnonzero(valid)
        scores = p[valid_idx]
        order = np.argsort(scores, kind="mergesort")
        short_idx = valid_idx[order[:k]]
        long_idx = valid_idx[order[-k:]]

        w = np.zeros(ncols, dtype=float)
        w[long_idx] = 0.5 / k    # +0.5 gross on the nearest-to-high names
        w[short_idx] = -0.5 / k  # -0.5 gross on the farthest-from-high names

        # Explicit targets only on the monthly rebalance bar; NaN elsewhere holds.
        out.iloc[t] = w

    return out
