import numpy as np
import pandas as pd

PARAM_GRID = {"smooth_window": [1, 3, 7, 14]}

def signal(prices, volumes, funding, params, features):
    """
    Cross-crypto spot lending rate carry: dollar-neutral long top-2 / short bottom-2 by smoothed lending rate.
    Rebalanced weekly on Mondays. Gross exposure capped at 1.0 (0.25 per leg).
    """
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if funding is None:
        return out

    smooth_window = params["smooth_window"]

    # Trailing mean of funding (lending rate) using only data up to current bar
    smooth_funding = funding.rolling(window=smooth_window, min_periods=1).mean()

    # Calendar for weekly rebalance schedule (Monday = 0)
    calendar = features.get("calendar") if features else None
    if calendar is None or "day_of_week" not in calendar.columns:
        return out

    rebalance_mask = calendar["day_of_week"] == 0
    rebalance_idx = np.flatnonzero(rebalance_mask.to_numpy())

    for t in rebalance_idx:
        # Instruments with a live price and funding observation on this bar
        price_t = prices.iloc[t]
        fund_t = smooth_funding.iloc[t]
        valid = price_t.notna() & fund_t.notna()
        valid_assets = valid[valid].index

        if len(valid_assets) < 4:
            continue  # insufficient universe, hold (NaN)

        # Rank by lending rate descending (high yield -> long, low yield -> short)
        fund_vals = fund_t[valid_assets].to_numpy(dtype=float)
        ranked = valid_assets[np.argsort(-fund_vals)]

        long_assets = ranked[:2]
        short_assets = ranked[-2:]

        # Dollar-neutral: 0.25 each leg, gross = 1.0
        out.iloc[t, out.columns.get_indexer(long_assets)] = 0.25
        out.iloc[t, out.columns.get_indexer(short_assets)] = -0.25

    return out
