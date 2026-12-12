import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [2, 5],
    "funding_dispersion_percentile": [0.75, 0.85],
    "rolling_window": [60, 90]
}

def signal(prices, volumes, funding, params, features):
    if funding is None:
        return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    lookback = params["lookback"]
    percentile = params["funding_dispersion_percentile"]
    window = params["rolling_window"]

    funding = funding.reindex(index=prices.index, columns=prices.columns)

    past_returns = prices.pct_change(lookback)
    funding_dispersion = funding.std(axis=1, skipna=True)

    min_periods = max(10, window // 3)
    rolling_percentile = funding_dispersion.rolling(
        window=window, min_periods=min_periods
    ).apply(lambda x: np.nanpercentile(x, percentile * 100), raw=True)

    months = prices.index.month.to_numpy()
    new_month = np.r_[True, months[1:] != months[:-1]]

    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    for t in np.flatnonzero(new_month):
        disp_t = funding_dispersion.iloc[t]
        thresh_t = rolling_percentile.iloc[t]

        if not (np.isfinite(disp_t) and np.isfinite(thresh_t)):
            continue

        active = disp_t > thresh_t

        if active:
            valid_price = prices.iloc[t].notna()
            valid_funding = funding.iloc[t].notna()
            valid_return = past_returns.iloc[t].notna()
            valid = valid_price & valid_funding & valid_return

            n_valid = int(valid.sum())
            if n_valid < 4:
                out.iloc[t] = 0.0
                continue

            returns_valid = past_returns.iloc[t][valid]
            ranks = returns_valid.rank(method="first")

            n_long = n_valid // 2
            n_short = n_valid - n_long

            weight_long = 0.5 / n_long
            weight_short = -0.5 / n_short

            long_assets = ranks[ranks <= n_long].index
            short_assets = ranks[ranks > n_long].index

            out.iloc[t, long_assets] = weight_long
            out.iloc[t, short_assets] = weight_short
        else:
            out.iloc[t] = 0.0

    return out