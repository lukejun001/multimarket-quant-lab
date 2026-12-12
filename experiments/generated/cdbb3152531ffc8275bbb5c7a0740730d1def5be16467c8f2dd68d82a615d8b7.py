import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None or "earnings_day" not in features:
        return out

    earnings = features["earnings_day"].reindex(index=prices.index, columns=prices.columns)

    rets = prices.pct_change()
    med = rets.median(axis=1)
    abn = rets.sub(med, axis=0)

    reaction = abn.where(earnings == 1)
    score = reaction.ffill()

    idx = prices.index
    years = idx.year.to_numpy()
    months = idx.month.to_numpy()
    new_month = np.r_[True, (years[1:] != years[:-1]) | (months[1:] != months[:-1])]

    price_arr = prices.to_numpy(dtype=float)
    score_arr = score.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        live = np.flatnonzero(np.isfinite(price_arr[t]))
        if live.size:
            out.iloc[t, live.tolist()] = 0.0

        scores = score_arr[t]
        valid = np.isfinite(price_arr[t]) & np.isfinite(scores)
        n_valid = int(valid.sum())
        if n_valid < 20:
            continue

        vals = scores[valid]
        cols = np.flatnonzero(valid)
        k = max(1, int(np.floor(n_valid * 0.1)))

        order = np.argsort(vals, kind="mergesort")
        short_cols = cols[order[:k]]
        long_cols = cols[order[-k:]]

        out.iloc[t, long_cols.tolist()] = 0.5 / float(k)
        out.iloc[t, short_cols.tolist()] = -0.5 / float(k)

    return out
