import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if not features or "calendar" not in features or features["calendar"] is None:
        return out

    cal = features["calendar"].reindex(prices.index)
    n_bars = len(prices.index)

    entry = np.zeros(n_bars, dtype=bool)
    exit_ = np.zeros(n_bars, dtype=bool)

    for col in ("trading_days_to_jobs_report", "trading_days_to_cpi", "trading_days_to_fomc"):
        if col in cal.columns:
            values = pd.to_numeric(cal[col], errors="coerce").to_numpy(dtype=float)
            entry |= values == 2.0
            exit_ |= values == 1.0

    exit_ &= ~entry

    price_values = prices.to_numpy(dtype=float)

    for t in np.flatnonzero(entry):
        row = price_values[t]
        finite = np.isfinite(row)
        count = int(finite.sum())
        if count:
            out.iloc[t] = np.where(finite, 1.0 / float(count), 0.0)

    for t in np.flatnonzero(exit_):
        out.iloc[t] = 0.0

    return out
