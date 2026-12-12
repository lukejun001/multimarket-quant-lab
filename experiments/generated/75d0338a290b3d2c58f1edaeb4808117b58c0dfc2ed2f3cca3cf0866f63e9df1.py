import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback_days": [12, 25],
    "interval_end_pos": [2, 4],
}


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    n = len(idx)
    p = len(cols)
    out = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)
    if n == 0 or p == 0:
        return out

    e = int(params["interval_end_pos"])
    L = int(params["lookback_days"])
    if e < 2 or L < 1:
        return out

    sf = None
    if isinstance(features, dict):
        cal = features.get("calendar")
        ccols = getattr(cal, "columns", None)
        if cal is not None and ccols is not None and "session_first_bar" in ccols:
            s = cal["session_first_bar"]
            if len(s) == n and s.index.equals(idx):
                cand = s.to_numpy(dtype=float)
            else:
                try:
                    cand = s.reindex(idx).to_numpy(dtype=float)
                except Exception:
                    cand = None
            if cand is not None and np.isfinite(cand).any():
                sf = cand

    if sf is not None:
        first = np.isfinite(sf) & (sf > 0.0)
    else:
        try:
            days = idx.normalize()
        except Exception:
            days = pd.Index(pd.to_datetime(idx)).normalize()
        dv = days.to_numpy()
        first = np.empty(n, dtype=bool)
        first[0] = True
        if n > 1:
            first[1:] = dv[1:] != dv[:-1]

    first = first.astype(bool)
    first[0] = True

    pos = np.arange(n) - np.maximum.accumulate(np.where(first, np.arange(n), 0))
    day_id = np.cumsum(first) - 1

    close = prices.to_numpy(dtype=float)
    n_days = int(day_id.max()) + 1

    Ce = np.full((n_days, p), np.nan)
    Cm = np.full((n_days, p), np.nan)
    r_e = np.flatnonzero(pos == e)
    r_m = np.flatnonzero(pos == e - 1)
    if r_e.size:
        Ce[day_id[r_e]] = close[r_e]
    if r_m.size:
        Cm[day_id[r_m]] = close[r_m]
    R = Ce / Cm - 1.0

    valid = np.isfinite(R).any(axis=1)
    iv = np.flatnonzero(valid)
    n_valid = iv.size
    S = np.full((n_days, p), np.nan)
    if n_valid >= L:
        Rv = R[iv]
        roll = pd.DataFrame(Rv).rolling(L, min_periods=L).mean().to_numpy()
        j = np.searchsorted(iv, np.arange(n_days), side="left")
        sel = j >= L
        S[sel] = roll[j[sel] - 1]

    for t in np.flatnonzero(pos == e - 2):
        d = day_id[t]
        row = np.zeros(p, dtype=float)
        s = S[d]
        px = close[t]
        ok = np.isfinite(px) & np.isfinite(s)
        n_ok = int(ok.sum())
        if n_ok >= 2:
            k = min(max(1, n_ok // 5), n_ok // 2)
            oi = np.flatnonzero(ok)
            order = oi[np.argsort(-s[oi], kind="stable")]
            row[order[:k]] = 0.5 / k
            row[order[-k:]] = -0.5 / k
        out.iloc[t, :] = row

    for t in np.flatnonzero(pos == e - 1):
        out.iloc[t, :] = 0.0

    return out
