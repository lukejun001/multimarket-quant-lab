import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [42, 63],
    "window": [3, 5],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if prices.shape[0] == 0 or prices.shape[1] == 0 or features is None:
        return out

    cal = features.get("calendar")
    if not isinstance(cal, pd.DataFrame) or "trading_days_to_month_end" not in cal.columns:
        return out

    tdm = pd.to_numeric(cal["trading_days_to_month_end"].reindex(prices.index), errors="coerce")
    tdm_arr = tdm.to_numpy(dtype=float)
    months = np.asarray(prices.index.month)
    quarter_month = np.isin(months, [3, 6, 9, 12])

    lookback = int(params["lookback"])
    window = int(params["window"])
    if lookback < 1 or window < 2:
        return out

    entry = quarter_month & (tdm_arr == float(window))
    exit_ = quarter_month & (tdm_arr == 1.0)

    p = prices.astype(float)
    past = p.shift(lookback)
    returns = p / past.where(past > 0.0) - 1.0
    p_np = p.to_numpy(dtype=float)
    r_np = returns.to_numpy(dtype=float)
    usable = np.isfinite(p_np) & (p_np > 0.0) & np.isfinite(r_np)

    in_position = False
    for t in range(len(out)):
        if entry[t]:
            row = np.zeros(out.shape[1], dtype=float)
            idx = np.flatnonzero(usable[t])
            n = idx.size
            if n >= 2:
                r = r_np[t, idx]
                order = idx[np.argsort(-r, kind="mergesort")]
                k = max(1, n // 10)
                top = order[:k]
                bottom = order[-k:]
                row[top] = 0.5 / k
                row[bottom] = -0.5 / k
                in_position = True
            else:
                in_position = False
            out.iloc[t] = row
        elif exit_[t] and in_position:
            out.iloc[t] = 0.0
            in_position = False

    return out
