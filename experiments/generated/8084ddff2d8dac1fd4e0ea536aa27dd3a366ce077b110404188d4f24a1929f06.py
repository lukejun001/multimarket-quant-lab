import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [252, 504],
    "band": [0.35, 0.40],
}


def _find_col(columns, name):
    target = str(name).upper()
    for c in columns:
        if str(c) == name:
            return c
    for c in columns:
        s = str(c).upper()
        if s == target or s.endswith(":" + target) or s.endswith("/" + target) or s.endswith("." + target):
            return c
    return None


def _align_to_index(series, index):
    s = pd.to_numeric(series, errors="coerce")
    try:
        s = s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass
    try:
        aligned = s.reindex(index, method="ffill")
    except Exception:
        aligned = s.reindex(index).ffill()
    return aligned.to_numpy(dtype=float)


def signal(prices, volumes, funding, params, features):
    index = prices.index
    columns = prices.columns
    n_bars = len(index)
    n_cols = len(columns)

    out = pd.DataFrame(np.nan, index=index, columns=columns, dtype=float)
    if n_bars == 0 or n_cols == 0:
        return out

    params = params or {}
    lookback = int(params.get("lookback", 252))
    band = float(params.get("band", 0.35))
    min_obs = 20

    slope = None
    context = None
    if isinstance(features, dict):
        context = features.get("context")

    if isinstance(context, pd.DataFrame) and context.shape[1] > 0:
        slope_series = None
        if "yield_curve_10y_2y" in context.columns:
            slope_series = context["yield_curve_10y_2y"]
        elif "us10y_yield" in context.columns and "us2y_yield" in context.columns:
            slope_series = (
                pd.to_numeric(context["us10y_yield"], errors="coerce")
                - pd.to_numeric(context["us2y_yield"], errors="coerce")
            )
        if slope_series is not None:
            slope = _align_to_index(slope_series, index)

    try:
        price_values = prices.to_numpy(dtype=float)
    except Exception:
        price_values = prices.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite_price = np.isfinite(price_values)

    tlt_col = _find_col(columns, "TLT")
    ief_col = _find_col(columns, "IEF")
    tlt_pos = columns.get_loc(tlt_col) if tlt_col is not None else -1
    ief_pos = columns.get_loc(ief_col) if ief_col is not None else -1
    if not isinstance(tlt_pos, (int, np.integer)):
        tlt_pos = -1
    if not isinstance(ief_pos, (int, np.integer)):
        ief_pos = -1

    years = index.year.to_numpy().astype(np.int64)
    months = index.month.to_numpy().astype(np.int64)
    month_key = years * 12 + months
    new_month = np.zeros(n_bars, dtype=bool)
    if n_bars > 1:
        new_month[1:] = month_key[1:] != month_key[:-1]

    last = np.zeros(n_cols, dtype=float)

    for t in np.flatnonzero(new_month):
        desired = np.zeros(n_cols, dtype=float)
        alloc = 0.0

        if slope is not None and np.isfinite(slope[t]):
            lo = max(0, t - lookback + 1)
            window = slope[lo:t + 1]
            window = window[np.isfinite(window)]
            n = window.size
            if n >= min_obs:
                cur = slope[t]
                less = np.count_nonzero(window < cur)
                equal = np.count_nonzero(window == cur)
                pct = (less + 0.5 * equal) / float(n)
                if pct >= 1.0 - band:
                    alloc = 1.0
                elif pct <= band:
                    alloc = -1.0

        if alloc > 0:
            tlt_w, ief_w = 0.30, -0.70
        elif alloc < 0:
            tlt_w, ief_w = -0.30, 0.70
        else:
            tlt_w = ief_w = 0.0

        if tlt_pos >= 0 and finite_price[t, tlt_pos]:
            desired[tlt_pos] = tlt_w
        if ief_pos >= 0 and finite_price[t, ief_pos]:
            desired[ief_pos] = ief_w

        gross = np.abs(desired).sum()
        if gross > 1.0:
            desired /= gross

        if not np.allclose(desired, last, atol=1e-12):
            out.iloc[t] = desired
            last = desired.copy()

    return out
