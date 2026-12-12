import numpy as np
import pandas as pd

PARAM_GRID = {"window": [126, 252]}

N_LAGS = 4


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    out = pd.DataFrame(np.nan, index=idx, columns=cols)

    n = len(idx)
    if n < 10:
        return out

    P = prices.to_numpy(dtype=float)
    R = prices.pct_change().to_numpy(dtype=float)
    m = P.shape[1]

    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
    new_month = np.zeros(n, dtype=bool)
    new_month[0] = True
    new_month[1:] = (months[1:] != months[:-1]) | (years[1:] != years[:-1])

    window = int(params["window"])
    lag = N_LAGS

    for t in np.flatnonzero(new_month):
        lo = t - window + 1
        if lo < 1:
            continue

        y_all = R[lo:t + 1, :]
        wlen = y_all.shape[0]
        if wlen <= lag + 5:
            continue

        finite_ret = np.isfinite(y_all)
        cnt = finite_ret.sum(axis=1)
        tot = np.where(finite_ret, y_all, 0.0).sum(axis=1)
        mkt = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

        ks = np.arange(lag, wlen)
        if len(ks) < 20:
            continue

        Xfull = np.empty((len(ks), 2 + lag), dtype=float)
        Xfull[:, 0] = 1.0
        Xfull[:, 1] = mkt[ks]
        for l in range(1, lag + 1):
            Xfull[:, 1 + l] = mkt[ks - l]
        Xrest = Xfull[:, :2]

        delays = {}
        min_obs = max(20, window // 2)

        for j in range(m):
            if not np.isfinite(P[t, j]):
                continue
            yj = y_all[:, j]
            yy = yj[ks]
            good = np.isfinite(yy) & np.all(np.isfinite(Xfull), axis=1)
            if int(good.sum()) < min_obs:
                continue

            Xg = Xfull[good]
            Xrg = Xrest[good]
            yg = yy[good]

            sst = float(((yg - yg.mean()) ** 2).sum())
            if sst <= 1e-20:
                continue

            beta_u, *_ = np.linalg.lstsq(Xg, yg, rcond=None)
            res_u = yg - Xg @ beta_u
            ssr_u = float(res_u @ res_u)

            beta_r, *_ = np.linalg.lstsq(Xrg, yg, rcond=None)
            res_r = yg - Xrg @ beta_r
            ssr_r = float(res_r @ res_r)

            r2_u = 1.0 - ssr_u / sst
            r2_r = 1.0 - ssr_r / sst

            if r2_u <= 1e-10:
                d = 0.0
            else:
                d = 1.0 - r2_r / r2_u
            delays[j] = float(np.clip(d, 0.0, 1.0))

        if len(delays) < 4:
            continue

        ranked = sorted(delays, key=lambda j: delays[j])
        k = max(1, len(ranked) // 3)

        out.iloc[t] = 0.0
        for j in ranked[-k:]:
            out.iat[t, j] = 0.5 / k
        for j in ranked[:k]:
            out.iat[t, j] = -0.5 / k

    return out
