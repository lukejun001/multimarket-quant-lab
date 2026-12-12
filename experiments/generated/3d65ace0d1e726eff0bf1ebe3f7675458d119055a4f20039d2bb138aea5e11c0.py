import numpy as np
import pandas as pd

PARAM_GRID = {
    "vol_lookback": [60, 120],
    "event_z": [1.5, 2.0],
    "vol_mult": [1.5],
}

_EVENT_WINDOW = 21


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n_rows, n_cols = prices.shape
    if n_rows == 0 or n_cols == 0:
        return out

    lookback = int(params.get("vol_lookback", 60))
    event_z = float(params.get("event_z", 2.0))
    vol_mult = float(params.get("vol_mult", 1.5))

    prev = prices.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.log(prices / prev)
    ret = ret.replace([np.inf, -np.inf], np.nan)

    ret_mean = ret.rolling(lookback, min_periods=lookback).mean().shift(1)
    ret_std = ret.rolling(lookback, min_periods=lookback).std().shift(1)
    ret_std = ret_std.replace(0.0, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        z = (ret - ret_mean) / ret_std
    z = z.replace([np.inf, -np.inf], np.nan)

    if volumes is not None:
        vol = volumes.reindex(index=prices.index, columns=prices.columns).astype(float)
        vol_mean = vol.rolling(lookback, min_periods=lookback).mean().shift(1)
        vol_mean = vol_mean.replace(0.0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            vol_ratio = vol / vol_mean
        vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)
        abnormal = vol_ratio > vol_mult
    else:
        abnormal = pd.DataFrame(True, index=prices.index, columns=prices.columns)

    event = (z.abs() > event_z) & abnormal
    event_score = z.where(event)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    px = prices.to_numpy(dtype=float, na_value=np.nan)

    for t in np.flatnonzero(new_month):
        tradable = np.isfinite(px[t])
        if not tradable.any():
            continue

        row = np.full(n_cols, np.nan)
        row[tradable] = 0.0

        lo = t - (_EVENT_WINDOW - 1)
        if lo < 0:
            lo = 0
        window = event_score.iloc[lo:t + 1]
        scores = window.ffill().iloc[-1].to_numpy(dtype=float)

        valid = tradable & np.isfinite(scores)
        n = int(valid.sum())
        if n >= 2:
            valid_idx = np.flatnonzero(valid)
            s_valid = scores[valid_idx]
            order = np.argsort(-s_valid, kind="stable")
            ranked = valid_idx[order]
            k = max(1, n // 3)
            longs = ranked[:k]
            shorts = ranked[n - k:]
            if np.intersect1d(longs, shorts).size == 0:
                row[longs] = 0.5 / len(longs)
                row[shorts] = -0.5 / len(shorts)

        out.iloc[t] = row

    return out
