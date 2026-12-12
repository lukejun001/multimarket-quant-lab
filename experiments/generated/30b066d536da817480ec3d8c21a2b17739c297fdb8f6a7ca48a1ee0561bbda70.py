import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if features is None:
        return out

    assets = features.get("sec_total_assets")
    if assets is None:
        return out

    assets = assets.reindex(index=prices.index, columns=prices.columns)
    assets_prev = assets.shift(252)
    growth = assets / assets_prev - 1.0

    price_arr = prices.to_numpy(dtype=float)
    assets_arr = assets.to_numpy(dtype=float)
    prev_arr = assets_prev.to_numpy(dtype=float)
    growth_arr = growth.to_numpy(dtype=float)

    valid = (
        np.isfinite(price_arr)
        & (price_arr > 0.0)
        & np.isfinite(assets_arr)
        & (assets_arr > 0.0)
        & np.isfinite(prev_arr)
        & (prev_arr > 0.0)
        & np.isfinite(growth_arr)
    )

    months = prices.index.month.to_numpy()
    new_month = np.r_[True, months[1:] != months[:-1]]

    for t in np.flatnonzero(new_month):
        cols = np.flatnonzero(valid[t])
        if cols.size < 2:
            continue

        g = growth_arr[t, cols]
        order = np.argsort(g, kind="mergesort")
        n = cols.size
        k = n // 10
        if k < 1:
            k = 1
        if k > n // 2:
            k = n // 2

        longs = cols[order[:k]]
        shorts = cols[order[-k:]]

        out.iloc[t] = 0.0
        out.iloc[t, longs] = 0.5 / k
        out.iloc[t, shorts] = -0.5 / k

    return out
