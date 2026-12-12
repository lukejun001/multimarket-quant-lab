import numpy as np
import pandas as pd

PARAM_GRID = {"formation": [126, 252], "frac": [0.1]}


def signal(prices, volumes, funding, params, features):
    prices = prices.astype(float)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    if n < 3:
        return out

    rets = prices / prices.shift(1) - 1.0
    rets = rets.replace([np.inf, -np.inf], np.nan)
    R = rets.to_numpy(dtype=float)
    P = prices.to_numpy(dtype=float)

    finite_r = np.isfinite(R)
    cnt = finite_r.sum(axis=1)
    sums = np.where(finite_r, R, 0.0).sum(axis=1)
    rm = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)

    idx = prices.index
    if isinstance(idx, pd.DatetimeIndex):
        month_id = idx.year.to_numpy() * 12 + idx.month.to_numpy()
    else:
        month_id = idx.month.to_numpy()
    new_month = np.r_[False, month_id[1:] != month_id[:-1]]
    decisions = np.flatnonzero(new_month)

    L = int(params["formation"])
    frac = float(params["frac"])
    if L < 4:
        return out

    skip = min(21, max(1, L // 3))
    N = R.shape[1]

    for t in decisions:
        if t - L < 0:
            out.iloc[t] = 0.0
            continue

        win = R[t - L + 1:t + 1, :]
        m = rm[t - L + 1:t + 1]

        tradable = np.isfinite(P[t])

        if not np.isfinite(m).all():
            row = np.full(N, np.nan)
            row[tradable] = 0.0
            out.iloc[t] = row
            continue

        stock_ok = np.isfinite(win).all(axis=0)
        if not stock_ok.any():
            row = np.full(N, np.nan)
            row[tradable] = 0.0
            out.iloc[t] = row
            continue

        W = win[:, stock_ok]
        x = m
        xm = x - x.mean()
        denom = (xm * xm).sum()
        if denom <= 0:
            row = np.full(N, np.nan)
            row[tradable] = 0.0
            out.iloc[t] = row
            continue

        Yc = W - W.mean(axis=0)
        beta = (xm[:, None] * Yc).sum(axis=0) / denom
        resid = Yc - xm[:, None] * beta

        sub = resid[:L - skip, :]
        if sub.shape[0] < 3:
            row = np.full(N, np.nan)
            row[tradable] = 0.0
            out.iloc[t] = row
            continue

        sd = sub.std(axis=0, ddof=1)
        score = np.full(sub.shape[1], np.nan)
        good = np.isfinite(sd) & (sd > 0)
        score[good] = sub[:, good].sum(axis=0) / sd[good]

        score_full = np.full(N, np.nan)
        score_full[stock_ok] = score

        eligible = tradable & np.isfinite(score_full)
        m_el = int(eligible.sum())

        row = np.full(N, np.nan)
        row[tradable] = 0.0

        if m_el < 10:
            out.iloc[t] = row
            continue

        n_side = int(np.floor(frac * m_el))
        if n_side < 1:
            n_side = 1
        if 2 * n_side > m_el:
            n_side = m_el // 2
        if n_side < 1:
            out.iloc[t] = row
            continue

        el_idx = np.flatnonzero(eligible)
        vals = score_full[el_idx]
        order = np.argsort(-vals, kind="stable")
        top = el_idx[order[:n_side]]
        bottom = el_idx[order[-n_side:]]

        w = 0.5 / n_side
        row[top] = w
        row[bottom] = -w
        out.iloc[t] = row

    return out
