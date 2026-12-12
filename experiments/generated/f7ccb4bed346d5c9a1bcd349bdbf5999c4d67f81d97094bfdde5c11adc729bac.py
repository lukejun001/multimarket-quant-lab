import numpy as np
import pandas as pd

PARAM_GRID = {"leg": [1, 2, 3]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    leg = int(params["leg"])

    if len(prices) == 0 or features is None:
        return out

    cal = features.get("calendar") if isinstance(features, dict) else None
    if cal is None or "trading_days_to_month_end" not in cal.columns:
        return out

    tdm = pd.to_numeric(
        cal["trading_days_to_month_end"].reindex(prices.index), errors="coerce"
    ).to_numpy(dtype=float)

    months = prices.index.month.to_numpy()
    is_penultimate = np.isclose(tdm, 1.0)
    dec_entry = (months == 12) & is_penultimate
    jan_exit = (months == 1) & is_penultimate

    lookback = 252
    past = (prices / prices.shift(lookback) - 1.0).to_numpy(dtype=float)
    price_vals = prices.to_numpy(dtype=float)

    for t in np.flatnonzero(dec_entry):
        row = past[t]
        valid = np.isfinite(row) & np.isfinite(price_vals[t])
        if int(valid.sum()) < 2 * leg:
            continue
        idx = np.flatnonzero(valid)
        order = idx[np.argsort(row[valid], kind="stable")]
        longs = order[:leg]
        shorts = order[-leg:]
        out.iloc[t, :] = 0.0
        out.iloc[t, longs] = 0.5 / leg
        out.iloc[t, shorts] = -0.5 / leg

    for t in np.flatnonzero(jan_exit):
        out.iloc[t, :] = 0.0

    return out
