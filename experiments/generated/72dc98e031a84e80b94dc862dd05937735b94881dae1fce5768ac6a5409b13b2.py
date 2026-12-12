import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if not features:
        return out

    calendar = features.get("calendar")
    if calendar is None or "trading_days_to_fomc" not in calendar.columns:
        return out

    td = calendar["trading_days_to_fomc"].reindex(prices.index)
    td = pd.to_numeric(td, errors="coerce").to_numpy(dtype=float)

    for t in np.flatnonzero(td == 2.0):
        valid = np.isfinite(prices.iloc[t].to_numpy(dtype=float))
        if valid.any():
            out.iloc[t, np.flatnonzero(valid)] = 0.5

    for t in np.flatnonzero(td == 1.0):
        out.iloc[t] = 0.0

    return out
