import numpy as np
import pandas as pd

PARAM_GRID = {"fast": [21, 63]}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if volumes is None or len(prices.index) == 0:
        return out

    F = int(params["fast"])

    vol = volumes.reindex(index=prices.index, columns=prices.columns).astype(float)

    vol_short = vol.rolling(F, min_periods=F).mean()
    vol_long = vol.rolling(126, min_periods=126).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        avol = vol_short / vol_long
    avol = avol.where((vol_short > 0) & (vol_long > 0))

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    price_ok = prices.notna().to_numpy(dtype=bool)
    avol_np = avol.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        out.iloc[t] = 0.0

        a = avol_np[t]
        valid = np.isfinite(a) & price_ok[t]
        n = int(valid.sum())
        if n < 2:
            continue

        k = max(1, int(np.floor(0.2 * n)))
        if 2 * k > n:
            k = n // 2
        if k < 1:
            continue

        idx = np.flatnonzero(valid)
        order = idx[np.argsort(a[idx], kind="mergesort")]

        row = np.zeros(prices.shape[1], dtype=float)
        w = 0.5 / k
        row[order[-k:]] = w
        row[order[:k]] = -w
        out.iloc[t] = row

    return out
