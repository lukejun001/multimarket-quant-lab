import numpy as np
import pandas as pd


PARAM_GRID = {
    "window": [126, 252],
    "tail": [0.1, 0.2],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n_cols = prices.shape[1]
    if len(prices) == 0 or n_cols == 0:
        return out

    window = int(params["window"])
    tail = float(params["tail"])
    minp = max(5, window // 2)

    rets = prices.pct_change(fill_method=None)
    rets = rets.replace([np.inf, -np.inf], np.nan)

    mkt = rets.mean(axis=1, skipna=True)
    mkt2 = mkt.pow(2)

    have = rets.notna()
    m2 = pd.DataFrame(
        np.where(have.to_numpy(), mkt2.to_numpy()[:, None], np.nan),
        index=rets.index,
        columns=rets.columns,
    )

    def roll_sum(frame):
        return frame.rolling(window=window, min_periods=1).sum()

    n = roll_sum(have.astype(float))
    sx = roll_sum(rets)
    sy = roll_sum(m2)
    sxy = roll_sum(rets * m2)

    with np.errstate(invalid="ignore", divide="ignore"):
        cov = (sxy - sx * sy / n) / (n - 1.0)
    cov = cov.where(n >= minp)

    sigma_i = rets.rolling(window=window, min_periods=minp).std()
    sigma_m = mkt.rolling(window=window, min_periods=minp).std()
    denom = sigma_i.mul(sigma_m.pow(2), axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        coskew = cov / denom.replace(0.0, np.nan)
    coskew = coskew.replace([np.inf, -np.inf], np.nan)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    cs = coskew.to_numpy(dtype=float)
    px = prices.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        tradable = np.isfinite(px[t]) & (px[t] > 0.0)
        eligible = tradable & np.isfinite(cs[t])
        n_valid = int(eligible.sum())
        if n_valid < 10:
            continue

        n_side = int(np.floor(tail * n_valid))
        if n_side < 3:
            n_side = 3
        if 2 * n_side >= n_valid:
            continue

        idx = np.flatnonzero(eligible)
        order = np.argsort(cs[t, idx], kind="mergesort")
        ranked = idx[order]

        longs = ranked[:n_side]
        shorts = ranked[-n_side:]

        target = np.full(n_cols, np.nan, dtype=float)
        target[tradable] = 0.0
        target[longs] = 0.5 / n_side
        target[shorts] = -0.5 / n_side

        gross = np.abs(target[tradable]).sum()
        if gross > 1.0:
            target[tradable] *= (1.0 - 1e-12) / gross

        out.iloc[t] = target

    return out
