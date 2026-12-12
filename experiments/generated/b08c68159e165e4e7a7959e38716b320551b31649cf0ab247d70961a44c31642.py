import numpy as np
import pandas as pd

PARAM_GRID = {
    "short_vol_window": [15, 20],
    "long_vol_window": [90, 120],
    "n_per_side": [2, 3],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if len(prices) == 0 or prices.shape[1] == 0:
        return out

    short_w = int(params["short_vol_window"])
    long_w = int(params["long_vol_window"])
    n_side = int(params["n_per_side"])

    p = prices.astype(float)
    returns = p / p.shift(1) - 1.0
    returns = returns.replace([np.inf, -np.inf], np.nan)

    rv_s = returns.rolling(short_w, min_periods=short_w).std()
    rv_l = returns.rolling(long_w, min_periods=long_w).std()

    with np.errstate(divide="ignore", invalid="ignore"):
        shock_values = np.where(
            (rv_s.to_numpy() > 0) & (rv_l.to_numpy() > 0),
            np.log(rv_s.to_numpy() / rv_l.to_numpy()),
            np.nan,
        )

    shock = pd.DataFrame(
        shock_values,
        index=prices.index,
        columns=prices.columns,
    )

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    n_cols = prices.shape[1]

    for t in np.flatnonzero(new_month):
        row_price = prices.iloc[t].to_numpy(dtype=float)
        row_shock = shock.iloc[t].to_numpy(dtype=float)

        valid_price = np.isfinite(row_price)
        valid = valid_price & np.isfinite(row_shock)

        targets = np.full(n_cols, np.nan, dtype=float)
        targets[valid_price] = 0.0

        valid_idx = np.flatnonzero(valid)
        if valid_idx.size >= 2 * n_side:
            vals = row_shock[valid_idx]
            vals = vals - np.median(vals)
            order = valid_idx[np.argsort(vals, kind="mergesort")]

            weight = 1.0 / (2.0 * n_side)
            targets[order[:n_side]] = -weight
            targets[order[-n_side:]] = weight

        out.iloc[t] = targets

    return out
