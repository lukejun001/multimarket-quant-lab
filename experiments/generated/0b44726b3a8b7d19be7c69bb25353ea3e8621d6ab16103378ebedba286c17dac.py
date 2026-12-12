import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [10, 21],
    "z_threshold": [0.5, 1.0],
}

LONG_LEG = ("XLE", "XLB")
SHORT_LEG = ("XLK", "XLU")


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if prices is None or len(prices.index) == 0:
        return out
    if features is None:
        return out

    context = features.get("context")
    if context is None or "breakeven_inflation_10y" not in getattr(context, "columns", []):
        return out

    lookback = int(params["lookback"])
    thr = float(params["z_threshold"])

    be = pd.to_numeric(context["breakeven_inflation_10y"], errors="coerce")
    be = be.reindex(prices.index, method="ffill")

    change = be - be.shift(lookback)
    scale = change.rolling(252, min_periods=63).std()
    z = (change / scale).replace([np.inf, -np.inf], np.nan)

    idx = prices.index
    months = idx.month.to_numpy()
    if months.size == 0:
        return out
    new_month = np.r_[False, months[1:] != months[:-1]]

    cols = prices.columns
    col_pos = {c: i for i, c in enumerate(cols)}
    long_leg = [c for c in LONG_LEG if c in col_pos]
    short_leg = [c for c in SHORT_LEG if c in col_pos]
    if not long_leg or not short_leg:
        return out

    legs = long_leg + short_leg
    px = prices.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        zt = z.iloc[t]
        if not np.isfinite(zt):
            continue

        if not all(np.isfinite(px[t, col_pos[c]]) for c in legs):
            continue

        if zt > thr:
            sign = 1.0
        elif zt < -thr:
            sign = -1.0
        else:
            sign = 0.0

        out.iloc[t] = 0.0
        if sign != 0.0:
            for c in long_leg:
                out.iloc[t, col_pos[c]] = 0.25 * sign
            for c in short_leg:
                out.iloc[t, col_pos[c]] = -0.25 * sign

    return out
