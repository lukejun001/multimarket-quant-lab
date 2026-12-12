import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [180, 252],
    "halflife": [63, 126],
}


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    n = len(idx)
    m = len(cols)
    out = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)
    if n == 0 or m == 0:
        return out

    lookback = int(params["lookback"])
    halflife = float(params["halflife"])
    if lookback < 2 or halflife <= 0.0:
        return out

    P = prices.to_numpy(dtype=float)
    if volumes is not None:
        V = volumes.reindex(index=idx, columns=cols).to_numpy(dtype=float)
        valid = np.isfinite(P) & (P > 0.0) & np.isfinite(V) & (V >= 0.0)
        Vq = np.where(valid, V, 0.0)
        VP = np.where(valid, V * P, 0.0)
    else:
        V = None
        valid = np.isfinite(P) & (P > 0.0)
        Vq = valid.astype(float)
        VP = np.where(valid, P, 0.0)

    validf = valid.astype(float)
    csum = np.cumsum(validf, axis=0)

    num = np.empty((n, m), dtype=float)
    den = np.empty((n, m), dtype=float)
    r = 0.5 ** (1.0 / halflife)
    rL = r ** lookback
    sn = np.zeros(m)
    sd = np.zeros(m)
    for t in range(n):
        xn = VP[t]
        xd = Vq[t]
        if t >= lookback:
            sn = xn + r * sn - rL * VP[t - lookback]
            sd = xd + r * sd - rL * Vq[t - lookback]
        else:
            sn = xn + r * sn
            sd = xd + r * sd
        num[t] = sn
        den[t] = sd

    with np.errstate(divide="ignore", invalid="ignore"):
        rp_raw = num / den

    months = idx.month.to_numpy()
    if n > 1:
        new_month = np.r_[False, months[1:] != months[:-1]]
    else:
        new_month = np.zeros(n, dtype=bool)

    min_names = 10

    for t in np.flatnonzero(new_month):
        if t < 1:
            continue
        p = P[t]
        live = np.isfinite(p) & (p > 0.0)
        if V is not None:
            live &= np.isfinite(V[t]) & (V[t] >= 0.0)
        if live.sum() < min_names:
            continue

        rp_row = rp_raw[t - 1]
        hist_row = csum[t - 1]
        cand = (live & (den[t - 1] > 0.0) & (hist_row >= 60.0)
                & np.isfinite(rp_row) & (rp_row > 0.0))
        n_cand = int(cand.sum())
        if n_cand < min_names:
            continue

        cgo = (p[cand] - rp_row[cand]) / p[cand]
        good = np.isfinite(cgo)
        if int(good.sum()) < min_names:
            continue
        cand_idx = np.flatnonzero(cand)[good]
        cgo = cgo[good]
        n_cand = cgo.size

        k = int(np.floor(n_cand * 0.1))
        if k < 1:
            k = 1
        if 2 * k > n_cand:
            k = max(1, n_cand // 2)

        order = np.argsort(cgo, kind="mergesort")
        long_local = order[n_cand - k:]
        short_local = order[:k]

        row = np.full(m, np.nan)
        row[live] = 0.0
        w = 0.5 / k
        row[cand_idx[long_local]] = w
        row[cand_idx[short_local]] = -w
        out.iloc[t] = row

    return out
