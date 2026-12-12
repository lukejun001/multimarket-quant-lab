import numpy as np
import pandas as pd

PARAM_GRID = {
    "window": [252, 504],
    "entry_z": [1.0, 1.5],
    "exit_z": [0.3],
}


def _num_col(df, name):
    if name not in df.columns:
        return None
    s = df.loc[:, name]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")


def _align_context(ctx, target_index):
    if not isinstance(ctx, pd.DataFrame) or ctx.empty:
        return None
    try:
        ctx = ctx[~ctx.index.duplicated(keep="last")].sort_index()
    except Exception:
        return None
    if not isinstance(target_index, pd.DatetimeIndex):
        try:
            return ctx.reindex(target_index)
        except Exception:
            return None
    try:
        src_index = ctx.index
        tgt_index = target_index
        if isinstance(src_index, pd.DatetimeIndex) and isinstance(tgt_index, pd.DatetimeIndex):
            if src_index.tz is not None:
                src_index = src_index.tz_convert("UTC").tz_localize(None)
            if tgt_index.tz is not None:
                tgt_index = tgt_index.tz_convert("UTC").tz_localize(None)
            ctx2 = ctx.copy()
            ctx2.index = src_index
            aligned = ctx2.reindex(tgt_index, method="ffill")
            aligned.index = target_index
            return aligned
    except Exception:
        pass
    try:
        return ctx.reindex(target_index, method="ffill")
    except Exception:
        try:
            return ctx.reindex(target_index)
        except Exception:
            return None


def _rolling_sum(arr, window):
    s = pd.Series(np.asarray(arr, dtype=float))
    return s.rolling(window=window, min_periods=1).sum().to_numpy(dtype=float)


def _residual_z(price_col, real_yield, log_dollar, window, min_obs):
    n = len(price_col)
    z = np.full(n, np.nan, dtype=float)

    price = np.asarray(price_col, dtype=float)
    y = np.full(n, np.nan, dtype=float)
    ok_price = np.isfinite(price) & (price > 0.0)
    y[ok_price] = np.log(price[ok_price])

    valid = np.isfinite(y) & np.isfinite(real_yield) & np.isfinite(log_dollar)
    if not valid.any():
        return z

    v = valid.astype(float)
    y0 = np.where(valid, y, 0.0)
    x10 = np.where(valid, real_yield, 0.0)
    x20 = np.where(valid, log_dollar, 0.0)

    cnt = _rolling_sum(v, window)
    sy = _rolling_sum(y0, window)
    sx1 = _rolling_sum(x10, window)
    sx2 = _rolling_sum(x20, window)
    sx11 = _rolling_sum(x10 * x10, window)
    sx12 = _rolling_sum(x10 * x20, window)
    sx22 = _rolling_sum(x20 * x20, window)
    syy = _rolling_sum(y0 * y0, window)
    sx1y = _rolling_sum(x10 * y0, window)
    sx2y = _rolling_sum(x20 * y0, window)

    for t in range(n):
        if not valid[t]:
            continue
        c = cnt[t]
        if not np.isfinite(c) or c < min_obs:
            continue

        gram = np.array(
            [
                [c, sx1[t], sx2[t]],
                [sx1[t], sx11[t], sx12[t]],
                [sx2[t], sx12[t], sx22[t]],
            ],
            dtype=float,
        )
        rhs = np.array([sy[t], sx1y[t], sx2y[t]], dtype=float)
        if not (np.isfinite(gram).all() and np.isfinite(rhs).all()):
            continue

        try:
            beta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            try:
                beta = np.linalg.pinv(gram) @ rhs
            except Exception:
                continue
        if not np.isfinite(beta).all():
            continue

        fitted_now = beta[0] + beta[1] * real_yield[t] + beta[2] * log_dollar[t]
        residual_now = y[t] - fitted_now
        mean_residual = (
            sy[t] - beta[0] * c - beta[1] * sx1[t] - beta[2] * sx2[t]
        ) / c
        rss = syy[t] - (beta[0] * sy[t] + beta[1] * sx1y[t] + beta[2] * sx2y[t])
        if not np.isfinite(rss):
            continue
        if rss < 0.0:
            rss = 0.0
        if c <= 1.0:
            continue
        variance = rss / (c - 1.0)
        if not np.isfinite(variance) or variance <= 1e-24:
            continue
        zt = (residual_now - mean_residual) / np.sqrt(variance)
        if np.isfinite(zt):
            z[t] = zt

    return z


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(
        np.nan, index=prices.index, columns=prices.columns, dtype=float
    )
    if prices is None or prices.shape[0] == 0 or prices.shape[1] == 0:
        return out
    if features is None or not isinstance(features, dict):
        return out

    ctx = _align_context(features.get("context"), prices.index)
    if ctx is None:
        return out

    real_yield = _num_col(ctx, "real_yield_10y")
    if real_yield is None or real_yield.notna().sum() == 0:
        us10 = _num_col(ctx, "us10y_yield")
        breakeven = _num_col(ctx, "breakeven_inflation_10y")
        if us10 is not None and breakeven is not None:
            real_yield = us10 - breakeven
        else:
            real_yield = None
    if real_yield is None:
        return out

    dollar = _num_col(ctx, "dollar_index")
    if dollar is None:
        return out

    real_yield = real_yield.astype(float).replace([np.inf, -np.inf], np.nan)
    dollar = dollar.astype(float).replace([np.inf, -np.inf], np.nan)
    dollar = dollar.where(dollar > 0.0)
    log_dollar = np.log(dollar)

    ry = real_yield.to_numpy(dtype=float)
    ld = log_dollar.to_numpy(dtype=float)
    if not np.isfinite(ry).any() or not np.isfinite(ld).any():
        return out

    if not isinstance(params, dict):
        params = {}
    try:
        window = int(params.get("window", 252))
        entry_z = float(params.get("entry_z", 1.0))
        exit_z = float(params.get("exit_z", 0.3))
    except Exception:
        return out
    if window < 4 or not np.isfinite(entry_z) or not np.isfinite(exit_z):
        return out
    if entry_z <= 0.0:
        return out
    exit_z = min(max(exit_z, 0.0), entry_z * 0.999999)
    min_obs = max(4, int(np.ceil(0.8 * window)))

    n = prices.shape[0]
    index = prices.index
    if isinstance(index, pd.DatetimeIndex):
        try:
            iso = index.isocalendar()
            yw = iso["year"].to_numpy(dtype=int) * 100 + iso["week"].to_numpy(dtype=int)
            new_week = np.zeros(n, dtype=bool)
            if n > 0:
                new_week[0] = True
                if n > 1:
                    new_week[1:] = yw[1:] != yw[:-1]
        except Exception:
            dow = index.dayofweek.to_numpy()
            new_week = np.zeros(n, dtype=bool)
            if n > 0:
                new_week[0] = True
                if n > 1:
                    new_week[1:] = dow[1:] < dow[:-1]
    else:
        new_week = np.zeros(n, dtype=bool)
        if n > 0:
            new_week[0] = True

    n_cols = prices.shape[1]
    zs = []
    for j in range(n_cols):
        col = pd.to_numeric(prices.iloc[:, j], errors="coerce").to_numpy(dtype=float)
        zs.append(_residual_z(col, ry, ld, window, min_obs))

    unit = min(0.5, 1.0 / max(n_cols, 1))
    states = [0] * n_cols

    for t in range(n):
        for j in range(n_cols):
            zt = zs[j][t]
            if not np.isfinite(zt):
                continue
            previous = states[j]
            if zt <= -entry_z:
                desired = 1
            elif zt >= entry_z:
                desired = -1
            elif previous == 1 and zt >= -exit_z:
                desired = 0
            elif previous == -1 and zt <= exit_z:
                desired = 0
            else:
                desired = previous

            if new_week[t] or desired != previous:
                out.iat[t, j] = unit * desired
                states[j] = desired

    return out
