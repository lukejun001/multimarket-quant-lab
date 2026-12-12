import numpy as np
import pandas as pd

PARAM_GRID = {
    "hi": [0.85, 0.90],
    "lo": [0.10, 0.15],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)

    if not isinstance(features, dict):
        return out

    cot = features.get("cot_noncomm_pct_52w")
    if not isinstance(cot, pd.DataFrame):
        return out

    try:
        pct = cot.reindex(index=prices.index, columns=prices.columns)
        pct = pct.apply(pd.to_numeric, errors="coerce")
        pct_arr = pct.to_numpy(dtype=float, copy=False)
        price_arr = prices.to_numpy(dtype=float, copy=False)
    except Exception:
        return out

    try:
        idx_dow = np.asarray(prices.index.dayofweek, dtype=float)
    except Exception:
        idx_dow = np.full(len(prices), np.nan, dtype=float)

    dow = idx_dow
    cal = features.get("calendar")
    if isinstance(cal, pd.DataFrame) and "day_of_week" in cal.columns:
        try:
            cal_dow = pd.to_numeric(cal["day_of_week"].reindex(prices.index), errors="coerce")
            cal_dow = cal_dow.to_numpy(dtype=float, copy=False)
            dow = np.where(np.isfinite(cal_dow), cal_dow, idx_dow)
        except Exception:
            pass

    decision_bars = np.flatnonzero(dow == 0)
    if decision_bars.size == 0:
        return out

    hi = float(params["hi"])
    lo = float(params["lo"])
    if not (0.0 <= lo < 0.5 < hi <= 1.0):
        return out

    n = prices.shape[1]
    state = np.zeros(n, dtype=np.int8)
    prev = np.zeros(n, dtype=float)
    percent_scale = False

    for t in decision_bars:
        vals = pct_arr[t]
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size and np.max(np.abs(finite_vals)) > 1.0:
            percent_scale = True
        p = vals / 100.0 if percent_scale else vals

        valid_price = np.isfinite(price_arr[t])

        for j in range(n):
            if not valid_price[j]:
                state[j] = 0
                continue

            q = p[j]
            if not np.isfinite(q):
                continue

            s = state[j]
            if s == 0:
                if q <= lo:
                    state[j] = 1
                elif q >= hi:
                    state[j] = -1
            elif s == 1:
                if q >= hi:
                    state[j] = -1
                elif q >= 0.5:
                    state[j] = 0
            else:
                if q <= lo:
                    state[j] = 1
                elif q <= 0.5:
                    state[j] = 0

        longs = (state == 1) & valid_price
        shorts = (state == -1) & valid_price
        w = np.zeros(n, dtype=float)

        nl = int(longs.sum())
        ns = int(shorts.sum())
        if nl:
            w[longs] = 0.5 / nl
        if ns:
            w[shorts] = -0.5 / ns

        if not np.allclose(w, prev, rtol=0.0, atol=1e-12):
            out.iloc[t] = w
            prev = w.copy()

    return out
