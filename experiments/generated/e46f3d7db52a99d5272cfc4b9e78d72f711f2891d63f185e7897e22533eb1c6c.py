import numpy as np
import pandas as pd

PARAM_GRID = {}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out

    open_px = features.get("open", None)
    if open_px is None:
        return out

    open_px = open_px.reindex(index=prices.index, columns=prices.columns)
    prev_close = prices.shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = open_px / prev_close
        ratio = ratio.where((ratio > 0) & (ratio < np.inf))
        r_on = np.log(ratio)

    overnight = r_on.rolling(window=21, min_periods=21).sum()

    months = prices.index.month.to_numpy()
    decide = np.r_[False, months[1:] != months[:-1]]

    for t in np.flatnonzero(decide):
        price_row = prices.iloc[t].to_numpy(dtype=float)
        score_row = overnight.iloc[t].to_numpy(dtype=float)

        priced = np.isfinite(price_row)
        valid = priced & np.isfinite(score_row)
        n = int(valid.sum())

        current = np.flatnonzero(priced)
        if current.size:
            out.iloc[t, current] = 0.0

        if n < 2:
            continue

        idx = np.flatnonzero(valid)
        order = np.argsort(score_row[idx], kind="mergesort")
        q = max(1, n // 5)

        long_idx = idx[order[:q]]
        short_idx = idx[order[-q:]]

        out.iloc[t, long_idx] = 0.5 / q
        out.iloc[t, short_idx] = -0.5 / q

    return out
