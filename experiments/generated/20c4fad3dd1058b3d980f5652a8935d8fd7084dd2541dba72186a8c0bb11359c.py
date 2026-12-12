import numpy as np
import pandas as pd

PARAM_GRID = {"vol_mult": [4.0, 6.0], "z_thresh": [2.5]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if volumes is None or prices.shape[0] == 0 or prices.shape[1] == 0:
        return out

    vol_mult = float(params["vol_mult"])
    z_thresh = float(params["z_thresh"])
    vol_window = 20
    z_window = 120

    r = prices.pct_change()
    vol_med = volumes.rolling(vol_window, min_periods=vol_window).median().shift(1)
    spike = volumes >= (vol_mult * vol_med)

    mu = r.rolling(z_window, min_periods=z_window).mean()
    sd = r.rolling(z_window, min_periods=z_window).std()
    r_z = (r - mu) / sd

    r_z_arr = r_z.to_numpy(dtype=float)
    fire = spike.to_numpy(dtype=bool) & np.isfinite(r_z_arr) & (np.abs(r_z_arr) >= z_thresh)

    n = out.shape[0]
    exit_bar = -1
    for t in range(n):
        firing = fire[t]
        if exit_bar == t:
            if not firing.any():
                out.iloc[t] = 0.0
            exit_bar = -1
        if firing.any():
            idx = np.flatnonzero(firing)
            k = idx.size
            signs = np.sign(r_z_arr[t, idx])
            signs[signs == 0.0] = 1.0
            weights = -signs / float(k)
            row = out.iloc[t]
            for j in range(k):
                row.iat[idx[j]] = float(weights[j])
            exit_bar = t + 1 if t + 1 < n else -1

    return out
