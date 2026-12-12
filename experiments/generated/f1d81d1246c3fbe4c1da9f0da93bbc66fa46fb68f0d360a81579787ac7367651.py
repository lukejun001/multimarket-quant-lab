import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [20, 40, 60]}

def signal(prices, volumes, funding, params, features):
    """
    Overnight-Intraday Tug of War (Lou, Polk & Skouras 2019).
    Incremental forward pass to avoid look-ahead bias.
    At each session's first bar, rank stocks by trailing (overnight - intraday) return.
    Long bottom decile, short top decile, market-neutral. Hold intraday, flatten at last bar.
    """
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
    
    # State variables for incremental computation
    # Track daily returns
    prev_close = np.full(n_stocks, np.nan)  # Previous day's close (16:00)
    day_omib_list = []  # List of daily omib vectors (overnight - intraday)
    day_count = 0
    
    # Track current day's open for intraday calculation
    curr_open = np.full(n_stocks, np.nan)
    in_session = False
    
    for t in range(n_bars):
        is_first = first_bar[t]
        is_last = last_bar[t]
        prices_t = prices.iloc[t].to_numpy()
        opens_t = opens.iloc[t].to_numpy()
        
        if is_first:
            # New session starts at 9:30
            # Compute overnight return: open_t / prev_close - 1 (if prev_close exists)
            if day_count > 0 and np.any(np.isfinite(prev_close)):
                overnight = np.where(
                    (np.isfinite(opens_t) & np.isfinite(prev_close) & (prev_close != 0)),
                    opens_t / prev_close - 1, np.nan
                )
            else:
                overnight = np.full(n_stocks, np.nan)
            
            # Store current open for intraday calculation later
            curr_open = opens_t.copy()
            in_session = True
            
            # Compute signal using data through PRIOR bar (i.e., previous day's close)
            # trailing_omib uses days [day_count - lookback, day_count - 1]
            if day_count >= lookback:
                # Average omib over lookback days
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
        
        if is_last:
            # Session ends at 16:00
            # Compute intraday return: close_t / curr_open - 1
            intraday = np.where(
                (np.isfinite(prices_t) & np.isfinite(curr_open) & (curr_open != 0)),
                prices_t / curr_open - 1, np.nan
            )
            
            # Overnight return for this day was computed at first_bar (or NaN for day 0)
            # We need to retrieve it. Since we computed overnight at first_bar but didn't store separately,
            # recompute: overnight = open_t / prev_close - 1 (but open_t is from first_bar, not current)
            # Better: store overnight at first_bar
            # Let's restructure: at first_bar, compute and store overnight; at last_bar, compute intraday and omib
            
            # Actually, we need overnight from THIS day's first_bar. We have curr_open from first_bar.
            # But prev_close is from PREVIOUS day's last_bar. So overnight for day d = curr_open / prev_close - 1
            # We can compute it now:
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
            
            # Update prev_close for next day
            prev_close = prices_t.copy()
            
            # Flatten: return NaN at last_bar (hold through last bar, next day first_bar overwrites)
            out.iloc[t] = np.nan
            
            in_session = False
            curr_open = np.full(n_stocks, np.nan)
    
    return out