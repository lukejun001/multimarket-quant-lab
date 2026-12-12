import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(
        np.nan, index=prices.index, columns=prices.columns, dtype=float
    )
    if prices.empty or features is None:
        return out

    calendar = features.get("calendar")
    if not isinstance(calendar, pd.DataFrame):
        return out
    if "trading_days_to_month_end" not in calendar.columns:
        return out

    days_to_end = calendar["trading_days_to_month_end"].reindex(prices.index)
    decision_bars = np.flatnonzero(
        days_to_end.eq(0).fillna(False).to_numpy(dtype=bool)
    )
    if decision_bars.size == 0:
        return out

    # Each return uses only adjacent observed closes; missing prices are not filled.
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan)

    # The window ends on the current completed session and contains at most
    # 21 close-to-close returns, requiring 22 closes for a full window.
    valid_counts = returns.rolling(window=21, min_periods=1).count()
    max_returns = returns.rolling(window=21, min_periods=1).max()

    for t in decision_bars:
        current_prices = prices.iloc[t].to_numpy(dtype=float)
        currently_priced = np.isfinite(current_prices)

        # Delisted or otherwise unpriced columns remain NaN; every other
        # currently priced stock receives an explicit monthly target.
        target = np.full(prices.shape[1], np.nan, dtype=float)
        target[currently_priced] = 0.0

        counts = valid_counts.iloc[t].to_numpy(dtype=float)
        maxima = max_returns.iloc[t].to_numpy(dtype=float)
        eligible = (
            currently_priced
            & (counts >= 15)
            & np.isfinite(maxima)
        )

        candidates = np.flatnonzero(eligible)
        side_size = candidates.size // 10

        if side_size > 0:
            # Sort by MAX, using original column position as a deterministic
            # tie-breaker. The middle eight deciles remain explicitly flat.
            order = np.lexsort((candidates, maxima[candidates]))
            ranked = candidates[order]
            low_max = ranked[:side_size]
            high_max = ranked[-side_size:]

            target[low_max] = 0.50 / side_size
            target[high_max] = -0.50 / side_size

        out.iloc[t] = target

    return out
