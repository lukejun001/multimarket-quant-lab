import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [20, 60],
    "smoothing": [1, 5],
}


def _find_col(columns, token):
    token = token.upper()
    for i, c in enumerate(columns):
        if token in str(c).upper():
            return i
    return None


def _asof_align(series, target_index):
    s = series.replace([np.inf, -np.inf], np.nan)
    try:
        aligned = s.reindex(target_index, method="ffill")
        return pd.Series(np.asarray(aligned, dtype=float), index=target_index)
    except Exception:
        pass
    try:
        union = s.index.union(target_index)
        aligned = s.reindex(union).ffill().reindex(target_index)
        return pd.Series(np.asarray(aligned, dtype=float), index=target_index)
    except Exception:
        aligned = s.reindex(target_index)
        return pd.Series(np.asarray(aligned, dtype=float), index=target_index)


def _real_yield(features, target_index):
    if not isinstance(features, dict):
        return None
    ctx = features.get("context")
    if ctx is None:
        return None
    cols = ctx.columns
    if "real_yield_10y" in cols:
        ry = ctx["real_yield_10y"].astype(float)
    elif ("us10y_yield" in cols) and ("breakeven_inflation_10y" in cols):
        ry = ctx["us10y_yield"].astype(float) - ctx["breakeven_inflation_10y"].astype(float)
    else:
        return None
    return _asof_align(ry, target_index)


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) == 0:
        return out

    g_col = _find_col(prices.columns, "GLD")
    b_col = _find_col(prices.columns, "BTC")
    if g_col is None or b_col is None:
        return out

    ry = _real_yield(features, prices.index)
    if ry is None or int(ry.notna().sum()) == 0:
        return out

    L = max(1, int(params["lookback"]))
    S = max(1, int(params["smoothing"]))

    dy = ry.diff(L)
    mom = dy.rolling(S).mean()
    regime = np.sign(mom.to_numpy(dtype=float))

    g = prices.iloc[:, g_col].to_numpy(dtype=float)
    b = prices.iloc[:, b_col].to_numpy(dtype=float)

    held = 0
    for t in range(len(prices)):
        rt = regime[t]
        if not np.isfinite(rt) or rt == 0.0:
            continue
        if not (np.isfinite(g[t]) and np.isfinite(b[t])):
            continue
        sgn = 1 if rt > 0.0 else -1
        if sgn != held:
            out.iat[t, g_col] = 0.5 * sgn
            out.iat[t, b_col] = -0.5 * sgn
            held = sgn

    return out
