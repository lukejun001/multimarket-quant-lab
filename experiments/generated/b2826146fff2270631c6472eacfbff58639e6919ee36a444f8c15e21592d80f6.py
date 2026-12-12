import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [126, 252], "skip": [5]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if len(prices) == 0:
        return out

    lookback = int(params["lookback"])
    skip = max(int(params.get("skip", 5)), 1)
    days = prices.index.normalize()
    daily = prices.groupby(days).last().sort_index()
    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]
    n_cols = prices.shape[1]

    for t in np.flatnonzero(new_month):
        out.iloc[t] = 0.0
        current_day = prices.index[t].normalize()
        hist = daily.loc[daily.index < current_day]
        need = lookback + skip
        if len(hist) < need:
            continue

        window = hist.iloc[-need:]
        w = window.to_numpy(dtype=float)
        end_pos = need - skip
        valid = prices.iloc[t].notna().to_numpy().copy()
        valid &= np.isfinite(w[:end_pos + 1]).all(axis=0)
        idx = np.flatnonzero(valid)
        if len(idx) < 3:
            continue

        pret = w[end_pos, idx] / w[0, idx] - 1.0
        rets = w[1:end_pos + 1, :] / w[:end_pos, :] - 1.0
        pos = np.sum(rets > 0.0, axis=0)
        neg = np.sum(rets < 0.0, axis=0)
        id_full = np.full(n_cols, np.nan, dtype=float)
        id_full[idx] = np.sign(pret) * ((neg[idx] - pos[idx]) / float(lookback))

        order = idx[np.argsort(pret, kind="stable")]
        n = len(order)
        k = max(1, int(np.ceil(n / 3.0)))
        k = min(k, n // 2)
        if k < 1:
            continue

        top = order[-k:]
        bottom = order[:k]
        top = top[np.argsort(id_full[top], kind="stable")]
        bottom = bottom[np.argsort(id_full[bottom], kind="stable")]

        n_long = max(1, int(np.ceil(len(top) / 2.0)))
        n_short = max(1, int(np.ceil(len(bottom) / 2.0)))
        longs = top[:n_long]
        shorts = bottom[:n_short]

        row = np.zeros(n_cols, dtype=float)
        if len(longs):
            row[longs] = 0.5 / len(longs)
        if len(shorts):
            row[shorts] = -0.5 / len(shorts)
        out.iloc[t] = row

    return out
