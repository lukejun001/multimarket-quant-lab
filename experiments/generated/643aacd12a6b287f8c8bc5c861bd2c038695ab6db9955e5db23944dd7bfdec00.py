import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [21, 63, 126]}


def _find_col(columns, needle):
    needle = needle.lower()
    for c in columns:
        if needle == str(c).lower():
            return c
    for c in columns:
        if needle in str(c).lower():
            return c
    return None


def _naive_index(idx):
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        return idx.tz_convert("UTC").tz_localize(None)
    return idx


def _asof_series(series, target_index):
    s = pd.Series(series.to_numpy(dtype=float), index=_naive_index(series.index))
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    if s.empty:
        return pd.Series(np.nan, index=target_index)
    union = s.index.union(target_index)
    return s.reindex(union).ffill().reindex(target_index)


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out
    context = features.get("context")
    if context is None or len(context.columns) == 0:
        return out

    iwm = _find_col(prices.columns, "iwm")
    spy = _find_col(prices.columns, "spy")
    if iwm is None or spy is None:
        return out

    ycol = _find_col(context.columns, "us2y_yield")
    if ycol is None:
        ycol = _find_col(context.columns, "us2y")
    if ycol is None:
        ycol = _find_col(context.columns, "fed_funds")
    if ycol is None:
        ycol = _find_col(context.columns, "us10y_yield")
    if ycol is None:
        return out

    lookback = int(params["lookback"])
    if lookback < 1:
        return out

    prices_idx = _naive_index(prices.index)
    y = _asof_series(context[ycol], prices_idx)
    change = (y - y.shift(lookback)).to_numpy(dtype=float)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    px = prices[[iwm, spy]].to_numpy(dtype=float)
    i_iwm = prices.columns.get_loc(iwm)
    i_spy = prices.columns.get_loc(spy)

    for t in np.flatnonzero(new_month):
        if not np.isfinite(change[t]):
            continue
        if not np.isfinite(px[t]).all():
            continue

        out.iloc[t] = 0.0
        if change[t] < 0.0:
            out.iloc[t, i_iwm] = 0.5
            out.iloc[t, i_spy] = -0.5
        elif change[t] > 0.0:
            out.iloc[t, i_iwm] = -0.5
            out.iloc[t, i_spy] = 0.5

    return out
