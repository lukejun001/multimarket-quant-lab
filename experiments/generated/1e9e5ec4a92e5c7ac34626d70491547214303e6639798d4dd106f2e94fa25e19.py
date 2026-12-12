import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback_days": [21, 63],
    "n_each_side": [1, 2],
}


def signal(prices, volumes, funding, params, features):
    lookback = int(params["lookback_days"])
    n_side = int(params["n_each_side"])

    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    n_cols = prices.shape[1]
    if len(prices) < lookback + 2 or n_cols < 2 * n_side:
        return out

    px = prices.astype(float)

    rets = px / px.shift(1) - 1.0
    rets = rets.replace([np.inf, -np.inf], np.nan)

    mkt = rets.mean(axis=1)

    vol = rets.rolling(window=lookback, min_periods=lookback).std()
    mkt_var = mkt.rolling(window=lookback, min_periods=lookback).var()

    beta = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for col in prices.columns:
        cov = rets[col].rolling(window=lookback, min_periods=lookback).cov(mkt)
        beta[col] = cov / mkt_var

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    vol_arr = vol.to_numpy(dtype=float)
    beta_arr = beta.to_numpy(dtype=float)
    px_arr = px.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        price_row = px_arr[t]
        vol_row = vol_arr[t]
        beta_row = beta_arr[t]

        eligible = np.isfinite(price_row) & np.isfinite(vol_row) & np.isfinite(beta_row)
        idx = np.flatnonzero(eligible)
        if idx.size < 2 * n_side:
            continue

        order = idx[np.argsort(vol_row[idx], kind="stable")]
        low = order[:n_side]
        high = order[-n_side:]

        b_low = float(np.mean(beta_row[low]))
        b_high = float(np.mean(beta_row[high]))
        if not np.isfinite(b_low):
            b_low = 1.0
        if not np.isfinite(b_high):
            b_high = 1.0
        b_low = max(b_low, 1e-3)
        b_high = max(b_high, 1e-3)

        denom = b_low + b_high
        if np.isfinite(denom) and denom > 1e-12:
            w_long = b_high / denom
            w_short = b_low / denom
        else:
            w_long = 0.5
            w_short = 0.5

        row = np.full(n_cols, np.nan)
        row[idx] = 0.0
        row[low] = w_long / n_side
        row[high] = -w_short / n_side
        out.iloc[t] = row

    return out
