import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [20, 40, 60]}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    if features is None or "calendar" not in features or "open" not in features:
        return out
    
    cal = features["calendar"]
    opens = features["open"].reindex(index=prices.index, columns=prices.columns)
    
    req_cols = ["session_first_bar", "session_last_bar"]
    if not all(c in cal.columns for c in req_cols):
        return out
    
    first_bar = cal["session_first_bar"].astype(bool).to_numpy()
    last_bar = cal["session_last_bar"].astype(bool).to_numpy()
    n_bars = len(prices)
    n_stocks = len(prices.columns)
    
    lookback = params["lookback"]
    
    # Precompute flatten bars: the bar immediately before each session_last_bar
    last_bar_indices = np.where(last_bar)[0]
    flatten_bar_indices = last_bar_indices - 1
    flatten_bar_indices = flatten_bar_indices[flatten_bar_indices >= 0]
    is_flatten_bar = np.zeros(n_bars, dtype=bool)
    is_flatten_bar[flatten_bar_indices] = True
    
    # State variables for incremental computation
    prev_close = np.full(n_stocks, np.nan)      # Previous session's close (16:00)
    day_omib_list = []                          # List of daily OMIB vectors
    day_count = 0
    curr_open = np.full(n_stocks, np.nan)       # Current session's open (9:30)
    signaled_today = False                      # Whether a signal was set at this session's first_bar
    
    for t in range(n_bars):
        is_first = first_bar[t]
        is_last = last_bar[t]
        is_flatten = is_flatten_bar[t]
        prices_t = prices.iloc[t].to_numpy()
        opens_t = opens.iloc[t].to_numpy()
        
        if is_first:
            signaled_today = False
            # New session starts at 9:30
            # Compute overnight return for this day (open_t / prev_close - 1)
            if day_count > 0 and np.any(np.isfinite(prev_close)):
                overnight = np.where(
                    (np.isfinite(opens_t) & np.isfinite(prev_close) & (prev_close != 0)),
                    opens_t / prev_close - 1, np.nan
                )
            else:
                overnight = np.full(n_stocks, np.nan)
            
            # Store current open for intraday calculation at last_bar
            curr_open = opens_t.copy()
            
            # Compute signal using data through PRIOR bar (i.e., previous session's close)
            if day_count >= lookback:
                window = day_omib_list[-lookback:]  # Last 'lookback' days
                trailing_omib = np.nanmean(window, axis=0)
                
                valid = np.isfinite(trailing_omib)
                n_valid = valid.sum()
                
                if n_valid >= 10:
                    ranks = np.full(n_stocks, np.nan)
                    ranks[valid] = pd.Series(trailing_omib[valid]).rank(method="first").to_numpy()
                    
                    n_long = max(1, n_valid // 10)
                    n_short = max(1, n_valid // 10)
                    
                    long_mask = valid & (ranks <= n_long)
                    short_mask = valid & (ranks > n_valid - n_short)
                    
                    n_long_actual = long_mask.sum()
                    n_short_actual = short_mask.sum()
                    
                    if n_long_actual > 0 and n_short_actual > 0:
                        w = np.zeros(n_stocks)
                        w[long_mask] = 0.5 / n_long_actual
                        w[short_mask] = -0.5 / n_short_actual
                        out.iloc[t] = w
                        signaled_today = True
        
        if is_flatten and signaled_today:
            # Bar before last_bar: set explicit 0 to flatten at last_bar's close (16:00)
            out.iloc[t] = 0.0
        
        if is_last:
            # Session ends at 16:00: compute intraday return and OMIB for this day
            intraday = np.where(
                (np.isfinite(prices_t) & np.isfinite(curr_open) & (curr_open != 0)),
                prices_t / curr_open - 1, np.nan
            )
            
            # Overnight return for this day (using stored curr_open and prev_close)
            if day_count > 0 and np.any(np.isfinite(prev_close)):
                overnight = np.where(
                    (np.isfinite(curr_open) & np.isfinite(prev_close) & (prev_close != 0)),
                    curr_open / prev_close - 1, np.nan
                )
            else:
                overnight = np.full(n_stocks, np.nan)
            
            omib = overnight - intraday
            day_omib_list.append(omib)
            day_count += 1
            
            # Update prev_close for next session
            prev_close = prices_t.copy()
            
            # At last_bar, return NaN to hold the zero position overnight
            out.iloc[t] = np.nan
            
            curr_open = np.full(n_stocks, np.nan)
            signaled_today = False
    
    return out
