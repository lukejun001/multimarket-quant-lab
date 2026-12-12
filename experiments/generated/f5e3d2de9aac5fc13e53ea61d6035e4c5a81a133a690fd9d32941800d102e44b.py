import numpy as np
import pandas as pd

PARAM_GRID = {}

_LOOKBACK = 21
_ANNUALIZATION = 252.0
_VOLATILITY_TARGET = 0.15


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(
        np.nan, index=prices.index, columns=prices.columns, dtype=float
    )

    # Returns use only the current and earlier completed closes; missing values
    # are not filled.
    returns = prices.div(prices.shift(1)).sub(1.0)
    annualized_variance = (
        returns.rolling(window=_LOOKBACK, min_periods=_LOOKBACK)
        .var(ddof=1)
        .mul(_ANNUALIZATION)
    )

    # The calendar identifies the actual last trading day without looking at
    # later rows. The fallback uses only each bar's own timestamp.
    calendar = features.get("calendar") if isinstance(features, dict) else None
    if isinstance(calendar, pd.DataFrame) and "trading_days_to_month_end" in calendar:
        decision_bars = (
            calendar["trading_days_to_month_end"]
            .reindex(prices.index)
            .eq(0)
            .to_numpy(dtype=bool)
        )
    else:
        idx = pd.DatetimeIndex(prices.index)
        next_business_day = idx + pd.offsets.BDay(1)
        decision_bars = np.asarray(idx.month != next_business_day.month, dtype=bool)

    target_variance = _VOLATILITY_TARGET ** 2
    for t in np.flatnonzero(decision_bars):
        variances = annualized_variance.iloc[t].to_numpy(dtype=float)
        targets = np.zeros(prices.shape[1], dtype=float)

        positive = np.isfinite(variances) & (variances > 0.0)
        targets[positive] = np.minimum(
            1.0, target_variance / variances[positive]
        )

        # Zero measured variance implies an uncapped target above one.
        zero = np.isfinite(variances) & (variances == 0.0)
        targets[zero] = 1.0

        # Invalid or insufficient return history remains explicitly flat.
        out.iloc[t] = targets

    return out
