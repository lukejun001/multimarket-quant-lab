import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [21, 42],
    "quantile": [0.2, 0.3],
}


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    out = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)

    px = prices.to_numpy(dtype=float)
    n_rows, n_cols = px.shape
    if n_rows < 2 or n_cols == 0:
        return out

    rets = np.full_like(px, np.nan)
    rets[1:] = px[1:] / px[:-1] - 1.0

    months = np.asarray(idx.month)
    new_month = np.zeros(n_rows, dtype=bool)
    new_month[1:] = months[1:] != months[:-1]

    L = int(params["lookback"])
    q = float(params["quantile"])
    theta = 0.1

    for t in np.flatnonzero(new_month):
        end = t + 1
        if end < L:
            continue

        sub_px = px[:end]
        sub_r = rets[:end]
        last_price = sub_px[-1]

        with np.errstate(invalid="ignore"):
            mkt = np.nanmean(sub_r, axis=1)

        rL = sub_r[end - L:end]
        ok = np.isfinite(last_price) & np.all(np.isfinite(rL), axis=0)
        if not np.any(ok):
            continue

        ref_start = max(0, end - 252)
        refwin = sub_r[ref_start:end]
        with np.errstate(invalid="ignore"):
            rref = np.nanmean(refwin, axis=0)

        with np.errstate(invalid="ignore", divide="ignore"):
            sal = np.abs(rL - rref) / (np.abs(rL) + np.abs(rref) + theta)
        sal = np.where(np.isfinite(sal), sal, 0.0)
        wsum = sal.sum(axis=0)
        ST = (sal * rL).sum(axis=0)
        valid_st = np.isfinite(wsum) & (wsum > 0)
        ST = np.where(valid_st, ST / np.where(valid_st, wsum, 1.0), np.nan)

        rawwin = sub_r[max(0, end - 21):end]
        with np.errstate(invalid="ignore"):
            raw = np.prod(np.where(np.isfinite(rawwin), 1.0 + rawwin, np.nan), axis=0) - 1.0

        with np.errstate(invalid="ignore"):
            vol = np.nanstd(refwin, axis=0)

        mkt_w = mkt[ref_start:end]
        beta = np.full(n_cols, np.nan)
        for j in range(n_cols):
            x = refwin[:, j]
            m = np.isfinite(x) & np.isfinite(mkt_w)
            if m.sum() >= 20:
                xv = x[m]
                yv = mkt_w[m]
                xm = xv - xv.mean()
                ym = yv - yv.mean()
                den = (ym * ym).sum()
                if den > 0:
                    beta[j] = (xm * ym).sum() / den

        cand = (
            ok
            & np.isfinite(ST)
            & np.isfinite(raw)
            & np.isfinite(vol)
            & (vol > 0)
            & np.isfinite(beta)
        )
        cand_idx = np.flatnonzero(cand)
        if cand_idx.size < 4:
            continue

        stv = ST[cand_idx]
        rawv = raw[cand_idx]

        X = np.column_stack([np.ones_like(rawv), rawv])
        try:
            coef, *_ = np.linalg.lstsq(X, stv, rcond=None)
            resid = stv - X @ coef
        except Exception:
            resid = stv

        order = np.argsort(resid)
        n = cand_idx.size
        k = int(np.floor(q * n))
        if k < 1:
            k = 1
        if 2 * k > n:
            k = max(1, n // 2)

        long_local = order[:k]
        short_local = order[n - k:]
        sel_local = np.concatenate([long_local, short_local])
        sel_idx = cand_idx[sel_local]

        v = vol[sel_idx]
        inv = 1.0 / v
        w0 = np.zeros(2 * k)
        sL = inv[:k].sum()
        sS = inv[k:].sum()
        if sL <= 0 or sS <= 0:
            continue
        w0[:k] = 0.5 * inv[:k] / sL
        w0[k:] = -0.5 * inv[k:] / sS

        bsel = beta[sel_idx]
        nsel = bsel.size
        S1 = bsel.sum()
        S2 = (bsel * bsel).sum()
        B = (w0 * bsel).sum()
        denom = S2 - S1 * S1 / nsel
        if denom > 1e-12:
            c2 = B / denom
            c1 = -S1 * c2 / nsel
            w = w0 - c1 - c2 * bsel
        else:
            w = w0

        gross = np.abs(w).sum()
        if not np.isfinite(gross) or gross <= 0:
            continue
        w = w / gross

        out.iloc[t] = 0.0
        out.iloc[t, sel_idx] = w

    return out
