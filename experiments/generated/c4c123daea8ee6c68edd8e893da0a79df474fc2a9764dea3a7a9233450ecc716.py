import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [10, 20, 40, 60]}

def signal(prices, volumes, funding, params, features):
    # Output initialized to NaN (hold)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)

    # Need calendar and open prices
    if features is None or "calendar" not in features or "open" not in features:
        return out
    cal = features["calendar"]
    opens = features["open"]

    # Required calendar columns
    req_cols = ["session_first_bar", "session_last_bar"]
    if not all(c in cal.columns for c in req_cols):
        return out

    # Identify first and last bars of each session
    first_bar_mask = cal["session_first_bar"].astype(bool)
    last_bar_mask = cal["session_last_bar"].astype(bool)

    first_bar_idx = cal.index[first_bar_mask]
    last_bar_idx = cal.index[last_bar_mask]

    if len(first_bar_idx) == 0 or len(last_bar_idx) == 0:
        return out

    # Daily opens (at first bar) and closes (at last bar)
    daily_opens = opens.loc[first_bar_idx].copy()
    daily_closes = prices.loc[last_bar_idx].copy()

    # Align by date (normalize timestamp to date)
    daily_opens.index = daily_opens.index.normalize()
    daily_closes.index = daily_closes.index.normalize()

    # Keep only dates present in both
    common_dates = daily_opens.index.intersection(daily_closes.index)
    min_days = params["lookback"] + 1  # need at least lookback+1 days for first metric
    if len(common_dates) < min_days:
        return out

    daily_opens = daily_opens.loc[common_dates].sort_index()
    daily_closes = daily_closes.loc[common_dates].sort_index()

    # Compute daily returns
    # overnight_t = log(open_t / close_{t-1})
    # intraday_t = log(close_t / open_t)
    prev_closes = daily_closes.shift(1)
    overnight = np.log(daily_opens / prev_closes)
    intraday = np.log(daily_closes / daily_opens)
    metric = overnight - intraday  # positive = overnight-dominated

    # Trailing sum over lookback days
    trailing = metric.rolling(window=params["lookback"], min_periods=params["lookback"]).sum()

    # Build mapping from date -> list of bar timestamps in that session
    cal_dates = cal.index.normalize()
    date_to_bars = {}
    for ts, date in zip(cal.index, cal_dates):
        date_to_bars.setdefault(date, []).append(ts)

    # For each day where trailing is valid (except last date), rank and set positions for next day
    n_stocks = len(prices.columns)

    for i in range(params["lookback"] - 1, len(trailing) - 1):
        date = trailing.index[i]
        next_date = trailing.index[i + 1]

        # Metric values at end of `date` (known at last bar of `date`)
        metric_vals = trailing.iloc[i]
        valid = metric_vals.replace([np.inf, -np.inf], np.nan).dropna()
        n_valid = len(valid)
        if n_valid < 10:  # need enough for deciles
            continue

        # Rank: low metric (intraday-dominated) -> long; high metric (overnight-dominated) -> short
        ranked = valid.rank(method="first")
        n_long = max(1, int(np.ceil(n_valid * 0.1)))
        n_short = n_long
        long_thresh = n_long
        short_thresh = n_valid - n_short + 1

        longs = ranked[ranked <= long_thresh].index
        shorts = ranked[ranked >= short_thresh].index

        if len(longs) == 0 or len(shorts) == 0:
            continue

        # Equal-weight within legs, gross = 1.0 (0.5 long, 0.5 short)
        weight_per_long = 0.5 / len(longs)
        weight_per_short = -0.5 / len(shorts)

        # Next day's bars
        next_day_bars = date_to_bars.get(next_date, [])
        if len(next_day_bars) < 3:  # need at least first, second-to-last, last
            continue

        first_bar_ts = next_day_bars[0]
        second_to_last_bar_ts = next_day_bars[-2]  # bar before last

        # Set entry weights on first bar of next day
        if first_bar_ts in out.index:
            out.loc[first_bar_ts, longs] = weight_per_long
            out.loc[first_bar_ts, shorts] = weight_per_short

        # Set exit (zero) on second-to-last bar of next day
        if second_to_last_bar_ts in out.index:
            out.loc[second_to_last_bar_ts, longs] = 0.0
            out.loc[second_to_last_bar_ts, shorts] = 0.0

    return out