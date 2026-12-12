import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [126, 252],
    "tail": [0.1],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if len(prices.index) == 0 or len(prices.columns) == 0:
        return out

    px = prices.astype(float)
    returns = px.div(px.shift(1)) - 1.0
    returns = returns.where(np.isfinite(returns))

    market = returns.mean(axis=1, skipna=True)
    market_mat = np.broadcast_to(market.to_numpy(dtype=float)[:, None], returns.shape)
    market_df = pd.DataFrame(market_mat, index=returns.index, columns=returns.columns)

    pair = returns.notna() & market_df.notna()
    r_pair = returns.where(pair)
    m_pair = market_df.where(pair)
    rm_pair = r_pair * m_pair
    m2_pair = m_pair * m_pair

    lookback = max(2, int(params.get("lookback", 252)))
    min_periods = min(lookback, max(10, int(np.floor(0.7 * lookback))))

    count = pair.astype(float).where(pair).rolling(
        lookback, min_periods=min_periods
    ).sum()
    sum_r = r_pair.rolling(lookback, min_periods=min_periods).sum()
    sum_m = m_pair.rolling(lookback, min_periods=min_periods).sum()
    sum_rm = rm_pair.rolling(lookback, min_periods=min_periods).sum()
    sum_m2 = m2_pair.rolling(lookback, min_periods=min_periods).sum()

    del r_pair, m_pair, rm_pair, m2_pair, pair

    mean_r = sum_r / count
    mean_m = sum_m / count
    mean_rm = sum_rm / count
    mean_m2 = sum_m2 / count

    cov = mean_rm - mean_r * mean_m
    var = mean_m2 - mean_m * mean_m
    var = var.where(var > 1e-12)
    beta = cov / var
    beta = beta.where(np.isfinite(beta))

    del returns, market_df, market_mat, count, sum_r, sum_m, sum_rm, sum_m2
    del mean_r, mean_m, mean_rm, mean_m2, cov, var

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    tail = min(max(float(params.get("tail", 0.1)), 0.01), 0.5)
    beta_floor = 0.05

    for t in np.flatnonzero(new_month):
        price_row = px.iloc[t].to_numpy(dtype=float)
        beta_row = beta.iloc[t].to_numpy(dtype=float)

        valid = np.isfinite(price_row) & np.isfinite(beta_row) & (beta_row > beta_floor)
        n = int(valid.sum())
        if n < 50:
            continue

        k = max(5, int(np.floor(n * tail)))
        k = min(k, n // 2)
        if k < 5:
            continue

        valid_idx = np.flatnonzero(valid)
        ranked_beta = beta_row[valid_idx]
        order = np.argsort(ranked_beta, kind="mergesort")

        low_sel = order[:k]
        high_sel = order[-k:]

        inv_low = 1.0 / ranked_beta[low_sel]
        inv_high = 1.0 / ranked_beta[high_sel]

        sum_inv_low = inv_low.sum()
        sum_inv_high = inv_high.sum()
        if (
            not np.isfinite(sum_inv_low)
            or not np.isfinite(sum_inv_high)
            or sum_inv_low <= 0.0
            or sum_inv_high <= 0.0
        ):
            continue

        a_low = k / sum_inv_low
        a_high = k / sum_inv_high
        denom = a_low + a_high
        if not np.isfinite(denom) or denom <= 0.0:
            continue

        d_low = a_high / denom
        d_high = a_low / denom

        target = np.zeros(len(price_row), dtype=float)
        target[valid_idx[low_sel]] = d_low * inv_low / sum_inv_low
        target[valid_idx[high_sel]] = -d_high * inv_high / sum_inv_high

        gross = np.abs(target).sum()
        if gross > 1.0:
            target /= gross

        out.iloc[t] = target

    return out
