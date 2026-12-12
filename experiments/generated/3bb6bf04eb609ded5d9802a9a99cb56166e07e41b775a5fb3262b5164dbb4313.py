import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [21, 63],
    "quantile": [0.10, 0.20],
}


def signal(prices, volumes, funding, params, features):
    window = int(params["lookback"])
    quantile = float(params["quantile"])

    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) < 2:
        return out

    rets = prices / prices.shift(1) - 1.0
    group = rets.mean(axis=1)
    resid = rets.sub(group, axis=0)

    min_obs = max(5, window // 2)
    rv = resid.rolling(window=window, min_periods=min_obs).std()

    periods = prices.index.year.to_numpy() * 12 + prices.index.month.to_numpy()
    new_month = np.r_[False, periods[1:] != periods[:-1]]

    for t in np.flatnonzero(new_month):
        rv_row = rv.iloc[t]
        price_row = prices.iloc[t]
        valid = rv_row.notna() & price_row.notna()
        if not valid.any():
            continue
        vals = rv_row[valid]
        n = len(vals)
        if n < 4:
            continue
        k = int(np.floor(n * quantile))
        if k < 1:
            k = 1
        if 2 * k > n:
            k = n // 2
        if k < 1:
            continue

        order = np.argsort(vals.to_numpy(dtype=float), kind="mergesort")
        long_names = vals.index.take(order[:k])
        short_names = vals.index.take(order[-k:])

        target = pd.Series(0.0, index=prices.columns)
        target.loc[long_names] = 0.5 / k
        target.loc[short_names] = -0.5 / k

        out.iloc[t] = target.where(price_row.notna(), np.nan)

    return out
