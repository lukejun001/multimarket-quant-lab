import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [10, 21],
    "rebalance": [10, 21],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    n_bars, n_cols = prices.shape
    if n_bars == 0 or n_cols == 0:
        return out

    lookback = max(1, int(params["lookback"]))
    rebalance = max(1, int(params["rebalance"]))

    close = prices.astype(float)

    if volumes is None:
        vol = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    else:
        vol = volumes.reindex(index=prices.index, columns=prices.columns).astype(float)

    high = None
    low = None
    if features is not None:
        high = features.get("high")
        low = features.get("low")
    if high is not None and low is not None:
        high = high.reindex(index=prices.index, columns=prices.columns).astype(float)
        low = low.reindex(index=prices.index, columns=prices.columns).astype(float)
    else:
        open_ = None
        if features is not None:
            open_ = features.get("open")
        if open_ is not None:
            open_ = open_.reindex(index=prices.index, columns=prices.columns).astype(float)
            high = pd.DataFrame(
                np.maximum(open_.to_numpy(), close.to_numpy()),
                index=prices.index,
                columns=prices.columns,
            )
            low = pd.DataFrame(
                np.minimum(open_.to_numpy(), close.to_numpy()),
                index=prices.index,
                columns=prices.columns,
            )
        else:
            high = close.copy()
            low = close.copy()

    rng = high - low
    clv_num = (close - low) - (high - close)
    clv = clv_num.div(rng.where(rng > 0.0))
    clv = clv.mask(rng <= 0.0, 0.0)
    clv = clv.mask(close.isna() | high.isna() | low.isna(), np.nan)

    flow = clv * vol
    flow_sum = flow.rolling(lookback, min_periods=lookback).sum()
    vol_sum = vol.rolling(lookback, min_periods=lookback).sum()

    cmf = flow_sum.div(vol_sum.where(vol_sum > 0.0))

    last_target = np.zeros(n_cols, dtype=float)

    for t in range(0, n_bars, rebalance):
        row_price = close.iloc[t].to_numpy(dtype=float)
        row_cmf = cmf.iloc[t].to_numpy(dtype=float)
        eligible = np.isfinite(row_price) & np.isfinite(row_cmf)

        target = np.zeros(n_cols, dtype=float)
        idx = np.flatnonzero(eligible)
        n = idx.size

        if n >= 2:
            k = max(1, n // 3)
            if 2 * k > n:
                k = n // 2
            if k > 0:
                order = idx[np.argsort(row_cmf[idx], kind="mergesort")]
                bottom = order[:k]
                top = order[-k:]
                target[top] = 0.5 / k
                target[bottom] = -0.5 / k

        if not np.allclose(target, last_target, rtol=0.0, atol=1e-15, equal_nan=True):
            out.iloc[t] = target
            last_target = target

    return out
