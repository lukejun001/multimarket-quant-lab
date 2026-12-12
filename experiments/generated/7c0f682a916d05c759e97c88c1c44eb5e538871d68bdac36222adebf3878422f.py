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
    if len(common_dates) < params["lookback"] + 2:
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
    
    # For each day (except last), rank at close and prepare positions for next day
    # trailing.index is date (end of day)
    # We need to map to next day's first bar and second-to-last bar
    
    # Build mapping from date -> (first_bar_ts, second_to_last_bar_ts)
    # Group calendar bars by date
    cal_dates = cal.index.normalize()
    date_to_bars = {}
    for ts, date in zip(cal.index, cal_dates):
        date_to_bars.setdefault(date, []).append(ts)
    
    # For each date in trailing index (where we have a full lookback), compute ranks
    # Positions apply to NEXT trading day
    n_stocks = len(prices.columns)
    n_long = max(1, n_stocks // 10)  # decile
    n_short = n_long
    weight_per_long = 0.5 / n_long   # gross = 1.0 (0.5 long, 0.5 short)
    weight_per_short = -0.5 / n_short
    
    for i in range(len(trailing) - 1):  # up to second-to-last day
        date = trailing.index[i]
        next_date = trailing.index[i + 1]
        
        # Metric values at end of `date` (known at last bar of `date`)
        metric_vals = trailing.iloc[i]
        valid = metric_vals.replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 2 * n_long + 2:  # need enough for deciles
            continue
        
        # Rank: low metric (intraday-dominated) -> long; high metric (overnight-dominated) -> short
        ranked = valid.rank(method="first")
        n_valid = len(valid)
        # Bottom decile
        long_thresh = n_valid * 0.1
        # Top decile
        short_thresh = n_valid * 0.9
        
        longs = ranked[ranked <= long_thresh].index
        shorts = ranked[ranked >= short_thresh].index
        
        if len(longs) == 0 or len(shorts) == 0:
            continue
        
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