import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [60, 120],
    "band": [0.5, 1.0],
}


def _align(series, index):
    series = pd.Series(series, dtype=float).dropna()
    if series.empty:
        return pd.Series(np.nan, index=index, dtype=float)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    union = series.index.union(index)
    return series.reindex(union).ffill().reindex(index).astype(float)


def _find_col(columns, key):
    key = key.upper()
    for c in columns:
        if str(c).upper() == key:
            return c
    for c in columns:
        if key in str(c).upper():
            return c
    return None


def _credit_state(features, index):
    if not features:
        return None
    ctx = features.get("context")
    if ctx is None or getattr(ctx, "empty", True):
        return None
    if "high_yield_spread" in ctx.columns:
        return _align(ctx["high_yield_spread"], index)
    if "credit_hyg" in ctx.columns:
        hyg = _align(ctx["credit_hyg"], index)
        peak = hyg.rolling(120, min_periods=20).max()
        return 1.0 - hyg / peak
    return None


def signal(prices, volumes, funding, params, features):
    index = prices.index
    columns = prices.columns
    out = pd.DataFrame(np.nan, index=index, columns=columns)

    col_lqd = _find_col(columns, "LQD")
    col_spy = _find_col(columns, "SPY")
    if col_lqd is None or col_spy is None:
        return out

    state = _credit_state(features, index)
    if state is None:
        return out

    lookback = int(params["lookback"])
    band = float(params["band"])

    mean = state.rolling(lookback, min_periods=lookback).mean()
    std = state.rolling(lookback, min_periods=lookback).std()
    z = (state - mean) / std

    rets = prices / prices.shift(1) - 1.0
    vol = rets.rolling(20, min_periods=20).std()

    rebal = None
    cal = features.get("calendar") if features else None
    if cal is not None and "day_of_week" in getattr(cal, "columns", []):
        try:
            dow = cal["day_of_week"].reindex(index)
            if dow.notna().any():
                rebal = dow.to_numpy() == 2
        except Exception:
            rebal = None
    if rebal is None:
        if isinstance(index, pd.DatetimeIndex):
            rebal = np.asarray(index.dayofweek) == 2
        else:
            rebal = np.arange(len(index)) % 5 == 0
    rebal = np.asarray(rebal, dtype=bool)

    lqd_pos = columns.get_loc(col_lqd)
    spy_pos = columns.get_loc(col_spy)

    last_side = 0
    for t in np.flatnonzero(rebal):
        zt = z.iloc[t]
        if not np.isfinite(zt):
            continue

        pl = prices.iat[t, lqd_pos]
        ps = prices.iat[t, spy_pos]
        vl = vol.iat[t, lqd_pos]
        vs = vol.iat[t, spy_pos]
        if not (np.isfinite(pl) and np.isfinite(ps) and np.isfinite(vl) and np.isfinite(vs)):
            continue
        if vl <= 0 or vs <= 0:
            continue

        if zt > band:
            side = 1
        elif zt < -band:
            side = -1
        else:
            side = 0

        if side == last_side:
            continue
        last_side = side

        out.iloc[t] = 0.0
        if side != 0:
            inv_l = 1.0 / vl
            inv_s = 1.0 / vs
            total = inv_l + inv_s
            w_l = inv_l / total
            w_s = inv_s / total
            if side == 1:
                out.iat[t, lqd_pos] = w_l
                out.iat[t, spy_pos] = -w_s
            else:
                out.iat[t, lqd_pos] = -w_l
                out.iat[t, spy_pos] = w_s

    return out
