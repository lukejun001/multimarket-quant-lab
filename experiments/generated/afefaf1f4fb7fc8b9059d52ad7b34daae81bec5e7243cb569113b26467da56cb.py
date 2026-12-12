import numpy as np
import pandas as pd

PARAM_GRID = {
    "beta_window": [126, 252],
    "shock_window": [21, 63],
}


def _align_context_series(s, index):
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if s.index.equals(index):
        return s
    union = s.index.union(index)
    return s.reindex(union).ffill().reindex(index)


def _rolling_beta(rets, dy, window, min_obs):
    beta = pd.DataFrame(np.nan, index=rets.index, columns=rets.columns, dtype=float)
    y = pd.to_numeric(dy, errors="coerce").astype(float)
    for col in rets.columns:
        x = pd.to_numeric(rets[col], errors="coerce").astype(float)
        mask = x.notna() & y.notna()
        xs = x.where(mask)
        ys = y.where(mask)
        n = mask.astype(float).rolling(window, min_periods=min_obs).sum()
        sx = xs.rolling(window, min_periods=min_obs).sum()
        sy = ys.rolling(window, min_periods=min_obs).sum()
        sxy = (xs * ys).rolling(window, min_periods=min_obs).sum()
        syy = (ys * ys).rolling(window, min_periods=min_obs).sum()
        cov = sxy / n - (sx / n) * (sy / n)
        var = syy / n - (sy / n) ** 2
        var = var.where(var > 1e-12, np.nan)
        beta[col] = cov / var
    return beta


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    ctx = features.get("context") if isinstance(features, dict) else None
    if not isinstance(ctx, pd.DataFrame) or ctx.empty:
        return out

    if "real_yield_10y" in ctx.columns:
        y = _align_context_series(ctx["real_yield_10y"], prices.index)
    elif "us10y_yield" in ctx.columns:
        y = _align_context_series(ctx["us10y_yield"], prices.index)
    else:
        return out
    y = pd.to_numeric(y, errors="coerce").astype(float)

    window = int(params["beta_window"])
    shock_window = int(params["shock_window"])
    min_obs = max(20, window // 3)

    rets = prices.pct_change(fill_method=None)
    dy = y.diff()
    beta = _rolling_beta(rets, dy, window, min_obs)

    months = pd.DatetimeIndex(prices.index).month.to_numpy()
    rebalance = np.r_[False, months[1:] != months[:-1]]
    k_frac = 0.30
    n_cols = prices.shape[1]

    for t in np.flatnonzero(rebalance):
        if t < shock_window:
            continue

        y_now = y.iloc[t]
        y_past = y.iloc[t - shock_window]
        if not (np.isfinite(y_now) and np.isfinite(y_past)):
            continue

        if y_now - y_past <= 0.0:
            out.iloc[t] = 0.0
            continue

        px = prices.iloc[t].to_numpy(dtype=float)
        b = beta.iloc[t].to_numpy(dtype=float)
        valid = np.isfinite(px) & (px > 0.0) & np.isfinite(b)
        n = int(valid.sum())
        if n < 2:
            out.iloc[t] = 0.0
            continue

        k = int(round(k_frac * n))
        k = max(1, min(k, n // 2))

        valid_idx = np.flatnonzero(valid)
        order = np.argsort(b[valid_idx], kind="mergesort")
        short_idx = valid_idx[order[:k]]
        long_idx = valid_idx[order[-k:]]

        row = np.zeros(n_cols, dtype=float)
        w = 0.5 / k
        row[long_idx] = w
        row[short_idx] = -w
        out.iloc[t] = row

    return out
