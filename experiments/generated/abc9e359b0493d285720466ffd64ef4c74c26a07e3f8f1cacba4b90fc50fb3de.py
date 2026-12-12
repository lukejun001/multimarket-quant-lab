import numpy as np
import pandas as pd

PARAM_GRID = {
    "z": [2.0, 2.5],
    "min_hist": [39, 78],
    "hold_days": [4, 6],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    cols = list(prices.columns)
    n = len(prices)
    if n == 0:
        return out

    def _find(key):
        for c in cols:
            if key in str(c).upper():
                return c
        return None

    spy_c = _find("SPY")
    tlt_c = _find("TLT")
    btc_c = _find("BTC")
    if spy_c is None or tlt_c is None or btc_c is None:
        return out
    spy_j = cols.index(spy_c)
    tlt_j = cols.index(tlt_c)

    dow = None
    if features is not None:
        cal = features.get("calendar")
        if isinstance(cal, pd.DataFrame) and "day_of_week" in cal.columns:
            arr = cal["day_of_week"].reindex(prices.index).to_numpy(dtype=float)
            if not np.isnan(arr).any():
                dow = arr
    if dow is None:
        dow = prices.index.dayofweek.to_numpy(dtype=float)

    btc_px = prices[btc_c].to_numpy(dtype=float)
    spy_px = prices[spy_c].to_numpy(dtype=float)
    tlt_px = prices[tlt_c].to_numpy(dtype=float)

    z = float(params["z"])
    min_hist = int(params["min_hist"])
    hold_days = int(params["hold_days"])

    past = []
    last_fri = -1
    last_sun = -1
    active_exit = -1

    for i in range(n):
        if active_exit == i:
            out.iloc[i, spy_j] = 0.0
            out.iloc[i, tlt_j] = 0.0
            active_exit = -1

        d = dow[i]
        if d == 4:
            last_fri = i
        elif d == 6:
            last_sun = i
        if d != 0 or last_fri < 0:
            continue

        sun = -1
        start = last_sun if last_sun > last_fri else i - 1
        for j in range(start, last_fri, -1):
            v = btc_px[j]
            if np.isfinite(v) and v > 0.0:
                sun = j
                break
        if sun < 0:
            continue
        f0 = btc_px[last_fri]
        s0 = btc_px[sun]
        if not (np.isfinite(f0) and np.isfinite(s0)) or f0 <= 0.0 or s0 <= 0.0:
            continue
        wr = s0 / f0 - 1.0

        if len(past) >= min_hist and np.isfinite(wr):
            sd = float(np.std(np.asarray(past, dtype=float), ddof=1))
            if abs(wr) > z * sd and np.isfinite(spy_px[i]) and np.isfinite(tlt_px[i]):
                s_w = 0.5 if wr > 0 else -0.5
                out.iloc[i, spy_j] = s_w
                out.iloc[i, tlt_j] = -s_w
                ex = i + hold_days
                active_exit = ex if ex < n else -1

        past.append(wr)

    return out
