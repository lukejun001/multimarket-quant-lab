import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [756, 1260], "n_legs": [1, 2]}


def signal(prices, volumes, funding, params, features):
    lookback = int(params["lookback"])
    n_legs = int(params["n_legs"])

    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    logp = np.log(prices.where(prices > 0))
    mean = logp.rolling(lookback, min_periods=lookback).mean()
    std = logp.rolling(lookback, min_periods=lookback).std()
    z = (logp - mean) / std

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    for t in np.flatnonzero(new_month):
        row = z.iloc[t].to_numpy(dtype=float)
        valid = np.isfinite(row)
        if int(valid.sum()) < 4:
            continue
        idx = np.flatnonzero(valid)
        order = idx[np.argsort(row[idx], kind="mergesort")]
        longs = order[:n_legs]
        shorts = order[-n_legs:]
        w = 1.0 / (2.0 * n_legs)
        out.iloc[t] = 0.0
        out.iloc[t, longs] = w
        out.iloc[t, shorts] = -w

    return out
