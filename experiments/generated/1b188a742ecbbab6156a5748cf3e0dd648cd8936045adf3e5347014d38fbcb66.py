import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns,
        dtype=float,
    )

    if len(prices.index) < 2 or prices.shape[1] == 0:
        return out

    close_21 = prices.shift(21)
    close_252 = prices.shift(252)
    momentum = close_21 / close_252 - 1.0

    eligible = (
        np.isfinite(prices)
        & np.isfinite(close_21)
        & np.isfinite(close_252)
        & close_252.ne(0)
        & np.isfinite(momentum)
    )

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    for t in np.flatnonzero(new_month):
        valid = eligible.iloc[t].to_numpy(dtype=bool)
        candidates = np.flatnonzero(valid)
        n = candidates.size

        if n < 100:
            continue

        k = n // 10
        values = momentum.iloc[t].to_numpy(dtype=float)[candidates]
        ranked = candidates[np.argsort(values, kind="mergesort")]

        target = np.zeros(prices.shape[1], dtype=float)
        target[ranked[:k]] = -0.5 / k
        target[ranked[-k:]] = 0.5 / k
        out.iloc[t] = target

    return out
