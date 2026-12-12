import numpy as np
import pandas as pd

PARAM_GRID = {
    "beta_lookback": [60, 120],
    "leg": [2, 3],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    calendar = None
    if isinstance(features, dict):
        calendar = features.get("calendar")
    if calendar is None or "trading_days_to_fomc" not in calendar.columns:
        return out

    tdf = calendar["trading_days_to_fomc"].reindex(prices.index)
    tdf = pd.to_numeric(tdf, errors="coerce")
    tdf_arr = tdf.to_numpy(dtype=float)

    lb = int(params["beta_lookback"])
    leg = int(params["leg"])
    min_periods = max(20, lb // 2)

    rets = prices / prices.shift(1) - 1.0
    basket = rets.mean(axis=1, skipna=True)
    var = basket.rolling(lb, min_periods=min_periods).var()

    beta_cols = {}
    for col in prices.columns:
        cov = rets[col].rolling(lb, min_periods=min_periods).cov(basket)
        beta_cols[col] = cov / var
    beta_df = pd.DataFrame(beta_cols, index=prices.index, columns=prices.columns)
    beta_df = beta_df.replace([np.inf, -np.inf], np.nan)

    col_pos = {c: i for i, c in enumerate(prices.columns)}

    event_idx = np.flatnonzero(tdf_arr == 2)
    flat_idx = np.flatnonzero(tdf_arr == 1)

    for t in event_idx:
        price_row = prices.iloc[t]
        beta_row = beta_df.iloc[t]
        valid = price_row.notna() & beta_row.notna()
        names = list(prices.columns[valid.to_numpy()])
        if len(names) < 2 * leg:
            continue

        b = beta_row.loc[names].to_numpy(dtype=float)
        order = np.argsort(b, kind="mergesort")
        low = [names[i] for i in order[:leg]]
        high = [names[i] for i in order[-leg:]]

        out.iloc[t, :] = 0.0
        for n in high:
            out.iloc[t, col_pos[n]] = 0.5 / leg
        for n in low:
            out.iloc[t, col_pos[n]] = -0.5 / leg

    for t in flat_idx:
        out.iloc[t, :] = 0.0

    return out
