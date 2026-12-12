import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [252, 504, 756]}


def _quote_sign(col):
    name = str(col).upper()
    if ("EURUSD" in name) or ("GBPUSD" in name) or ("AUDUSD" in name) or ("NZDUSD" in name):
        return 1.0
    if ("JPY" in name) or ("CAD" in name) or ("CHF" in name):
        return -1.0
    return np.nan


def signal(prices, volumes, funding, params, features):
    lookback = int(params["lookback"])
    cols = prices.columns
    signs = np.array([_quote_sign(c) for c in cols], dtype=float)
    tradable = np.isfinite(signs)

    out = pd.DataFrame(np.nan, index=prices.index, columns=cols)
    if len(prices.index) < 2:
        return out

    px = prices.astype(float)
    strength = pd.DataFrame(np.nan, index=px.index, columns=cols)
    for j, col in enumerate(cols):
        s = signs[j]
        if not np.isfinite(s):
            continue
        if s > 0:
            strength[col] = px[col]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                strength[col] = 1.0 / px[col]

    strength = strength.replace([np.inf, -np.inf], np.nan).ffill()
    log_s = np.log(strength.where(strength > 0))
    mean_log_s = log_s.rolling(window=lookback, min_periods=lookback).mean()
    value = mean_log_s - log_s

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    for t in np.flatnonzero(new_month):
        row_value = value.iloc[t].to_numpy(dtype=float)
        row_px = px.iloc[t].to_numpy(dtype=float)
        eligible = tradable & np.isfinite(row_value) & np.isfinite(row_px) & (row_px > 0)
        idx = np.flatnonzero(eligible)
        if idx.size < 6:
            continue

        ranked = idx[np.argsort(-row_value[idx], kind="stable")]
        long_idx = ranked[:3]
        short_idx = ranked[-3:]

        w = np.zeros(len(cols), dtype=float)
        w[long_idx] = 0.5 / 3.0
        w[short_idx] = -0.5 / 3.0

        target = np.full(len(cols), np.nan, dtype=float)
        target[tradable] = w[tradable] * signs[tradable]

        gross = np.nansum(np.abs(target))
        if gross > 1.0:
            target = target / gross

        out.iloc[t] = target

    return out
