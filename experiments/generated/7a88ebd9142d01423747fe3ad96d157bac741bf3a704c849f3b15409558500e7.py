import numpy as np
import pandas as pd


PARAM_GRID = {
    "lookback": [10, 20, 40],
    "buffer": [0.0, 0.3],
}


def _find_column(columns, token):
    token = token.upper()
    for c in columns:
        if token in str(c).upper():
            return c
    return None


def _real_yield_feature(features):
    if not isinstance(features, dict):
        return None
    ctx = features.get("context")
    if not isinstance(ctx, pd.DataFrame) or ctx.shape[0] == 0:
        return None
    if "real_yield_10y" in ctx.columns:
        return pd.to_numeric(ctx["real_yield_10y"], errors="coerce")
    if "us10y_yield" in ctx.columns and "breakeven_inflation_10y" in ctx.columns:
        nominal = pd.to_numeric(ctx["us10y_yield"], errors="coerce")
        breakeven = pd.to_numeric(ctx["breakeven_inflation_10y"], errors="coerce")
        return nominal - breakeven
    return None


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)

    if prices.shape[1] == 0 or prices.shape[0] == 0:
        return out

    c_vnq = _find_column(prices.columns, "VNQ")
    c_ief = _find_column(prices.columns, "IEF")
    if c_vnq is None or c_ief is None or c_vnq == c_ief:
        return out

    ry = _real_yield_feature(features)
    if ry is None:
        return out

    ry = ry.dropna().sort_index()
    if ry.shape[0] == 0:
        return out
    ry = ry[~ry.index.duplicated(keep="first")]
    try:
        ry_aligned = ry.reindex(prices.index, method="ffill")
    except (TypeError, ValueError):
        try:
            ry_aligned = (
                ry.reindex(ry.index.union(prices.index))
                .ffill()
                .reindex(prices.index)
            )
        except (TypeError, ValueError):
            return out
    ry_arr = ry_aligned.to_numpy(dtype=float)

    n = prices.shape[0]
    lookback = int(params["lookback"])
    buffer = float(params["buffer"])
    if lookback <= 0 or lookback >= n:
        return out

    d = np.full(n, np.nan, dtype=float)
    d[lookback:] = ry_arr[lookback:] - ry_arr[:-lookback]

    window = max(120, 3 * lookback)
    min_periods = 40
    d_series = pd.Series(d, index=prices.index)
    scale = (
        d_series.rolling(window=window, min_periods=min_periods)
        .std(ddof=0)
        .to_numpy(dtype=float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = d / scale
    z[~np.isfinite(z)] = np.nan

    iso = prices.index.isocalendar()
    year = iso["year"].to_numpy(dtype=np.int64)
    week = iso["week"].to_numpy(dtype=np.int64)
    week_id = year * 100 + week
    week_start = np.empty(n, dtype=bool)
    week_start[0] = True
    week_start[1:] = week_id[1:] != week_id[:-1]

    px_vnq = prices[c_vnq].to_numpy(dtype=float)
    px_ief = prices[c_ief].to_numpy(dtype=float)
    i_vnq = prices.columns.get_loc(c_vnq)
    i_ief = prices.columns.get_loc(c_ief)

    state = 0
    for t in np.flatnonzero(week_start):
        zt = z[t]
        if not np.isfinite(zt):
            continue
        if not (np.isfinite(px_vnq[t]) and np.isfinite(px_ief[t])):
            continue
        if zt < -buffer:
            desired = 1
        elif zt > buffer:
            desired = -1
        else:
            desired = state
        if desired != state:
            out.iloc[t, i_vnq] = 0.5 * desired
            out.iloc[t, i_ief] = -0.5 * desired
            state = desired

    return out
