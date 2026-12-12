import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [126, 252],
    "frac": [0.2, 0.3],
}


def _beta(x, m):
    if len(x) < 2:
        return np.nan
    vm = m - m.mean()
    var = np.mean(vm * vm)
    if not np.isfinite(var) or var <= 0:
        return np.nan
    vx = x - x.mean()
    return np.mean(vx * vm) / var


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    lookback = int(params["lookback"])
    frac = float(params["frac"])

    if len(prices.index) < 2:
        return out

    rets = prices / prices.shift(1) - 1.0
    market = rets.mean(axis=1, skipna=True)

    months = np.asarray(prices.index.month)
    new_month = np.r_[False, months[1:] != months[:-1]]
    decision_bars = np.flatnonzero(new_month)

    ncol = prices.shape[1]
    price_values = prices.to_numpy(dtype=float)
    market_values = market.to_numpy(dtype=float)
    ret_values = rets.to_numpy(dtype=float)

    for t in decision_bars:
        t = int(t)
        if t + 1 < lookback + 1:
            continue

        start = t - lookback + 1
        m_win = market_values[start:t + 1]

        price_now = price_values[t]
        eligible_positions = []
        scores = []
        full_betas = []

        for j in range(ncol):
            if not np.isfinite(price_now[j]):
                continue

            r = ret_values[start:t + 1, j]
            valid = np.isfinite(r) & np.isfinite(m_win)
            if valid.sum() < 60:
                continue

            md = m_win[valid]
            rd = r[valid]
            down = md < 0
            up = md > 0
            if down.sum() < 30 or up.sum() < 30:
                continue

            bd = _beta(rd[down], md[down])
            bu = _beta(rd[up], md[up])
            bf = _beta(rd, md)
            if not (np.isfinite(bd) and np.isfinite(bu) and np.isfinite(bf)):
                continue

            eligible_positions.append(j)
            scores.append(bd - bu)
            full_betas.append(bf)

        n = len(scores)
        if n < 2:
            continue

        k = int(np.floor(frac * n))
        if k < 1:
            continue
        k = min(k, n // 2)
        if k < 1:
            continue

        s = np.asarray(scores, dtype=float)
        bfull = np.asarray(full_betas, dtype=float)
        order = np.argsort(s, kind="mergesort")

        short_idx = order[:k]
        long_idx = order[-k:]

        lb = float(bfull[long_idx].mean())
        sb = float(bfull[short_idx].mean())

        g_long = 1.0
        if np.isfinite(lb) and np.isfinite(sb) and sb > 1e-8 and lb > 0:
            g_short = lb / sb
        else:
            g_short = 1.0

        gross = g_long + g_short
        if not np.isfinite(gross) or gross <= 0:
            g_long, g_short, gross = 1.0, 1.0, 2.0
        scale = 1.0 / gross
        g_long *= scale
        g_short *= scale

        elig = np.asarray(eligible_positions)
        long_cols = elig[long_idx]
        short_cols = elig[short_idx]

        row = np.full(ncol, np.nan)
        row[np.isfinite(price_now)] = 0.0
        row[long_cols] = g_long / k
        row[short_cols] = -g_short / k

        out.iloc[t] = row

    return out
