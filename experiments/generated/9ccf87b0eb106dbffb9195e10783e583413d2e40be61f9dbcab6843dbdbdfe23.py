import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [20, 60],
    "credit_q": [0.6, 0.8],
}


def _find_column(columns, name):
    for c in columns:
        s = str(c).upper()
        if s == name or s.endswith(":" + name) or s.endswith("/" + name) or s.endswith("." + name):
            return c
    for c in columns:
        if name in str(c).upper():
            return c
    return None


def _make_naive(idx):
    try:
        if getattr(idx, "tz", None) is not None:
            return idx.tz_convert(None)
        return idx
    except Exception:
        return idx


def _align_to_index(series, target_index):
    if series is None:
        return pd.Series(np.nan, index=target_index, dtype=float)
    s = pd.Series(series, copy=True)
    try:
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s.index = _make_naive(s.index)
        tgt = _make_naive(target_index)
        aligned = s.reindex(tgt, method="ffill")
        aligned.index = target_index
        return pd.Series(aligned.to_numpy(dtype=float), index=target_index)
    except Exception:
        try:
            aligned = s.reindex(target_index)
            return pd.Series(aligned.to_numpy(dtype=float), index=target_index)
        except Exception:
            return pd.Series(np.nan, index=target_index, dtype=float)


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if len(prices) == 0:
        return out

    c_xlf = _find_column(prices.columns, "XLF")
    c_xlu = _find_column(prices.columns, "XLU")
    if c_xlf is None or c_xlu is None or c_xlf == c_xlu:
        return out

    if not features:
        return out
    cal = features.get("calendar")
    ctx = features.get("context")
    if cal is None or ctx is None:
        return out
    if "trading_days_to_month_end" not in getattr(cal, "columns", []):
        return out
    if "yield_curve_10y_2y" not in getattr(ctx, "columns", []):
        return out
    if "high_yield_spread" not in getattr(ctx, "columns", []):
        return out

    lookback = int(params["lookback"])
    credit_q = float(params["credit_q"])

    # Month-end flags: known in advance through the calendar (causal).
    tdme = cal["trading_days_to_month_end"]
    try:
        tdme = tdme.reindex(prices.index)
    except Exception:
        tdme = pd.Series(np.nan, index=prices.index, dtype=float)
    if tdme.notna().sum() == 0:
        tdme = _align_to_index(cal["trading_days_to_month_end"], prices.index)
    month_end = (tdme.fillna(1.0) == 0).to_numpy(dtype=bool)

    # Macro context aligned causally (forward fill only).
    slope = _align_to_index(ctx["yield_curve_10y_2y"], prices.index)
    spread = _align_to_index(ctx["high_yield_spread"], prices.index)

    slope_change = slope - slope.shift(lookback)
    spread_q = spread.rolling(252, min_periods=60).quantile(credit_q)

    d_vals = slope_change.to_numpy(dtype=float)
    sp_vals = spread.to_numpy(dtype=float)
    q_vals = spread_q.to_numpy(dtype=float)

    price_vals = prices.to_numpy(dtype=float)
    j_xlf = int(prices.columns.get_loc(c_xlf))
    j_xlu = int(prices.columns.get_loc(c_xlu))

    for t in np.flatnonzero(month_end):
        if not (np.isfinite(price_vals[t, j_xlf]) and np.isfinite(price_vals[t, j_xlu])):
            continue

        out.iloc[t, j_xlf] = 0.0
        out.iloc[t, j_xlu] = 0.0

        d = d_vals[t]
        sp = sp_vals[t]
        q = q_vals[t]
        if not (np.isfinite(d) and np.isfinite(sp) and np.isfinite(q)):
            continue

        if sp <= q:
            if d > 0.0:
                out.iloc[t, j_xlf] = 0.5
                out.iloc[t, j_xlu] = -0.5
            elif d < 0.0:
                out.iloc[t, j_xlf] = -0.5
                out.iloc[t, j_xlu] = 0.5

    return out
