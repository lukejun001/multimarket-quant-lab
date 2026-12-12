import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [21, 63, 126]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out
    context = features.get("context")
    if context is None or "us2y_yield" not in context.columns:
        return out
    if "IWM" not in prices.columns or "SPY" not in prices.columns:
        return out

    lookback = int(params["lookback"])
    y = context["us2y_yield"].reindex(prices.index).ffill()
    change = (y - y.shift(lookback)).to_numpy(dtype=float)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    px = prices[["IWM", "SPY"]].to_numpy(dtype=float)
    iwm = prices.columns.get_loc("IWM")
    spy = prices.columns.get_loc("SPY")

    for t in np.flatnonzero(new_month):
        if t < lookback:
            continue
        if not np.isfinite(change[t]):
            continue
        if not np.isfinite(px[t]).all():
            continue
        if change[t] == 0.0:
            continue

        out.iloc[t] = 0.0
        if change[t] < 0.0:
            out.iloc[t, iwm] = 0.5
            out.iloc[t, spy] = -0.5
        else:
            out.iloc[t, iwm] = -0.5
            out.iloc[t, spy] = 0.5

    return out
