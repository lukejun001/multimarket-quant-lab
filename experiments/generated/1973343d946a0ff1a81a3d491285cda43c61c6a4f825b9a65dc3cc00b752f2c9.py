import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    """Hold SPY over the four-day turn-of-the-month window, cash otherwise."""
    out = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns,
        dtype=float,
    )

    if not isinstance(features, dict):
        return out

    calendar = features.get("calendar")
    required = ("trading_days_to_month_end", "trading_day_of_month")
    if (
        not isinstance(calendar, pd.DataFrame)
        or any(column not in calendar.columns for column in required)
    ):
        return out

    if not calendar.index.equals(prices.index):
        calendar = calendar.reindex(prices.index)

    # A signal on the bar with two trading days remaining executes at the
    # penultimate day's close. A signal on the second trading day executes
    # at the third trading day's close.
    buy = (
        calendar["trading_days_to_month_end"]
        .eq(2)
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    sell = (
        calendar["trading_day_of_month"]
        .eq(2)
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    buy_rows = np.flatnonzero(buy)
    sell_rows = np.flatnonzero(sell)
    if buy_rows.size:
        out.iloc[buy_rows, :] = 1.0
    if sell_rows.size:
        out.iloc[sell_rows, :] = 0.0

    return out
