import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [126, 252]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(
        np.nan, index=prices.index, columns=prices.columns, dtype=float
    )
    n_assets = prices.shape[1]
    if len(prices) == 0 or n_assets < 5:
        return out

    lookback = int(params["lookback"])

    # Close-to-close returns without filling across missing observations.
    returns = prices.div(prices.shift(1)).sub(1.0)
    returns = returns.replace([np.inf, -np.inf], np.nan)

    skewness = returns.rolling(
        window=lookback, min_periods=100
    ).skew()
    volatility = returns.rolling(
        window=20, min_periods=20
    ).std()

    # Prefer the advance-known trading calendar to identify month-end bars.
    decision_bar = None
    calendar = features.get("calendar") if isinstance(features, dict) else None
    if isinstance(calendar, pd.DataFrame) and "trading_days_to_month_end" in calendar:
        days_to_end = pd.to_numeric(
            calendar["trading_days_to_month_end"].reindex(prices.index),
            errors="coerce",
        ).to_numpy(dtype=float)
        decision_bar = np.isfinite(days_to_end) & (days_to_end == 0.0)

    # Causal fallback for daily data: the last scheduled weekday of the month.
    if decision_bar is None:
        if not isinstance(prices.index, pd.DatetimeIndex):
            return out
        dates = prices.index.normalize()
        month_starts = dates.to_period("M").to_timestamp()
        scheduled_month_ends = month_starts + pd.offsets.BMonthEnd(0)
        decision_bar = np.asarray(dates == scheduled_month_ends, dtype=bool)

    for t in np.flatnonzero(decision_bar):
        current_prices = prices.iloc[t].to_numpy(dtype=float)
        skew_row = skewness.iloc[t].to_numpy(dtype=float)
        vol_row = volatility.iloc[t].to_numpy(dtype=float)

        # Every contract must be currently priced and have a valid skew estimate.
        if not np.isfinite(current_prices).all():
            continue
        if not np.isfinite(skew_row).all():
            continue

        # Stable sorting makes ties deterministic in original column order.
        order = np.argsort(skew_row, kind="mergesort")
        long_leg = order[:2]
        short_leg = order[-2:]

        targets = np.zeros(n_assets, dtype=float)
        valid = True

        for leg, direction in ((long_leg, 1.0), (short_leg, -1.0)):
            leg_vol = vol_row[leg]
            if (
                not np.isfinite(leg_vol).all()
                or np.any(leg_vol <= 0.0)
            ):
                valid = False
                break

            inverse_vol = 1.0 / leg_vol
            denominator = inverse_vol.sum()
            if not np.isfinite(denominator) or denominator <= 0.0:
                valid = False
                break

            targets[leg] = direction * 0.5 * inverse_vol / denominator

        if valid:
            out.iloc[t, :] = targets

    return out
