import numpy as np
import pandas as pd

PARAM_GRID = {
    "vol_window": [126, 252],
    "q": [0.2, 0.3],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) < 2:
        return out

    vol_window = int(params["vol_window"])
    q = float(params["q"])

    vals = prices.to_numpy(dtype=float)
    rets_vals = np.full(vals.shape, np.nan, dtype=float)
    rets_vals[1:] = vals[1:] / vals[:-1] - 1.0
    rets_vals[~np.isfinite(rets_vals)] = np.nan
    rets = pd.DataFrame(rets_vals, index=prices.index, columns=prices.columns)

    vol = rets.rolling(window=vol_window, min_periods=vol_window).std(ddof=1) * np.sqrt(252.0)

    idx = prices.index
    period = idx.year.to_numpy() * 12 + idx.month.to_numpy()
    rebalance = np.r_[False, period[1:] != period[:-1]]

    if features is not None:
        cal = features.get("calendar")
        if cal is not None and "session_first_bar" in cal.columns:
            sf = cal.reindex(idx)["session_first_bar"].to_numpy(dtype=float)
            if np.isfinite(sf).any():
                rebalance = rebalance & np.isfinite(sf) & (sf > 0)

    valid_price = prices.notna().to_numpy()
    n_cols = prices.shape[1]

    for t in np.flatnonzero(rebalance):
        v = vol.iloc[t].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v > 0.0) & valid_price[t]
        n = int(ok.sum())
        if n < 4:
            continue

        k = int(np.floor(q * n))
        k = max(1, min(k, n // 2))

        cols = np.flatnonzero(ok)
        vols = v[ok]
        order = np.argsort(vols, kind="mergesort")
        low = order[:k]
        high = order[-k:]

        inv_low = 1.0 / vols[low]
        inv_high = 1.0 / vols[high]
        w_low = 0.5 * inv_low / inv_low.sum()
        w_high = -0.5 * inv_high / inv_high.sum()

        row = np.zeros(n_cols, dtype=float)
        row[cols[low]] = w_low
        row[cols[high]] = w_high

        gross = np.abs(row).sum()
        if gross > 1.0:
            row = row / gross

        out.iloc[t] = row

    return out
