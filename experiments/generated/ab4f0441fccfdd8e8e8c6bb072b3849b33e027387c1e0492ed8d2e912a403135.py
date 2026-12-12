import numpy as np
import pandas as pd

PARAM_GRID = {"beta_window": [126, 252]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) < 2:
        return out

    window = int(params["beta_window"])
    min_periods = max(2, int(round(0.7 * window)))

    returns = prices.pct_change(fill_method=None)
    market = returns.mean(axis=1, skipna=True)

    covariance = returns.rolling(window=window, min_periods=min_periods).cov(market)
    variance = market.rolling(window=window, min_periods=min_periods).var()
    variance = variance.where(variance > 0.0)
    beta = covariance.div(variance, axis=0)

    months = prices.index.month.to_numpy()
    month_start = np.r_[False, months[1:] != months[:-1]]

    n_columns = len(prices.columns)
    for t in np.flatnonzero(month_start):
        beta_row = beta.iloc[t].to_numpy(dtype=float)
        valid = np.isfinite(beta_row)
        if valid.sum() < 4:
            continue

        beta_valid = beta_row[valid]
        n_valid = beta_valid.size
        order = np.argsort(beta_valid, kind="mergesort")
        half = n_valid // 2
        if half == 0:
            continue

        low = order[:half]
        high = order[n_valid - half:]
        chosen = np.r_[low, high]
        chosen_beta = beta_valid[chosen]
        cross_mean = beta_valid.mean()

        raw = -(chosen_beta - cross_mean)
        raw[:half] = np.maximum(raw[:half], 0.0)
        raw[half:] = np.minimum(raw[half:], 0.0)

        gross = np.abs(raw).sum()
        if not np.isfinite(gross) or gross <= 0.0:
            continue
        raw = raw / gross

        beta_sq = np.dot(chosen_beta, chosen_beta)
        if np.isfinite(beta_sq) and beta_sq > 0.0:
            raw = raw - (np.dot(raw, chosen_beta) / beta_sq) * chosen_beta

        gross = np.abs(raw).sum()
        if not np.isfinite(gross) or gross <= 1e-12:
            continue
        if gross > 1.0:
            raw = raw / gross

        target = np.zeros(n_columns, dtype=float)
        target[np.flatnonzero(valid)[chosen]] = raw
        out.iloc[t] = target

    return out
