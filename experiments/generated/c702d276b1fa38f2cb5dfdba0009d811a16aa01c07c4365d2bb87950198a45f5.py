import numpy as np
import pandas as pd

PARAM_GRID = {}


def _usd_sign(column):
    name = str(column).upper()
    if any(token in name for token in ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD")):
        return -1.0
    if any(token in name for token in ("JPY", "CAD", "CHF")):
        return 1.0
    return 0.0


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out
    calendar = features.get("calendar")
    if calendar is None or "trading_days_to_month_end" not in getattr(calendar, "columns", []):
        return out

    tdmte = pd.to_numeric(
        calendar["trading_days_to_month_end"].reindex(prices.index),
        errors="coerce",
    ).to_numpy(dtype=float)

    price_values = prices.to_numpy(dtype=float)
    returns = prices / prices.shift(1) - 1.0
    vol_values = returns.rolling(60, min_periods=20).std().to_numpy(dtype=float)

    nrow, ncol = price_values.shape
    signs = np.array([_usd_sign(c) for c in prices.columns], dtype=float)

    for t in range(nrow):
        td = tdmte[t]
        if not np.isfinite(td):
            continue
        remaining = int(td)
        if remaining != td:
            continue
        if remaining == 0:
            out.iloc[t, :] = 0.0
        elif remaining == 3:
            px = price_values[t]
            v = vol_values[t]
            valid = np.isfinite(px) & np.isfinite(v) & (v > 0.0) & (signs != 0.0)
            if not valid.any():
                continue
            inverse = np.zeros(ncol)
            inverse[valid] = signs[valid] / v[valid]
            gross = np.abs(inverse).sum()
            if gross <= 0.0:
                continue
            inverse /= gross
            row = np.zeros(ncol)
            row[valid] = inverse[valid]
            out.iloc[t, :] = row

    return out
