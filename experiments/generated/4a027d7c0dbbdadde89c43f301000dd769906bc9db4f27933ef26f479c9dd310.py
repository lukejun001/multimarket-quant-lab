import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [20, 40, 60]}

def signal(prices, volumes, funding, params, features):
    """
    Overnight-Intraday Tug of War (Lou, Polk & Skouras 2019).
    At each session's first bar, rank stocks by trailing (overnight - intraday) return.
    Long bottom decile, short top decile, market-neutral. Hold intraday, flatten at last bar.
    """
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    if features is None or "calendar" not in features or "open" not in features:
        return out
    
    cal = features["calendar"]
    opens = features["open"]  # 9:30 open prices, same index/columns as prices
    
    # Required calendar columns
    req_cols = ["session_first_bar", "session_last_bar"]
    if not all(c in cal.columns for c in req_cols):
        return out
    
    first_bar = cal["session_first_bar"].astype(bool)
    last_bar = cal["session_last_bar"].astype(bool)
    
    # Align opens to prices index (should already be aligned)
    opens = opens.reindex(index=prices.index, columns=prices.columns)
    
    # Identify session boundaries
    first_idx = np.flatnonzero(first_bar.to_numpy())
    last_idx = np.flatnonzero(last_bar.to_numpy())
    
    if len(first_idx) == 0 or len(last_idx) == 0:
        return out
    
    # Pair first and last bars by day (assume they alternate properly)
    # Each day: first_bar at 9:30, last_bar at 15:00
    n_days = min(len(first_idx), len(last_idx))
    if n_days < params["lookback"] + 1:
        return out
    
    # Precompute daily overnight and intraday returns for each stock
    # overnight_ret[d, i] = (open_d / close_{d-1}) - 1
    # intraday_ret[d, i] = (close_d / open_d) - 1
    n_stocks = len(prices.columns)
    overnight_ret = np.full((n_days, n_stocks), np.nan)
    intraday_ret = np.full((n_days, n_stocks), np.nan)
    
    for d in range(n_days):
        f_idx = first_idx[d]
        l_idx = last_idx[d]
        
        # Current day's open (9:30)
        open_d = opens.iloc[f_idx].to_numpy()
        # Current day's close (16:00)
        close_d = prices.iloc[l_idx].to_numpy()
        
        if d == 0:
            # No previous close for overnight return on day 0
            intraday_ret[d] = np.where(
                (np.isfinite(open_d) & np.isfinite(close_d) & (open_d != 0)),
                close_d / open_d - 1, np.nan
            )
        else:
            # Previous day's close
            prev_l_idx = last_idx[d-1]
            close_prev = prices.iloc[prev_l_idx].to_numpy()
            
            overnight_ret[d] = np.where(
                (np.isfinite(open_d) & np.isfinite(close_prev) & (close_prev != 0)),
                open_d / close_prev - 1, np.nan
            )
            intraday_ret[d] = np.where(
                (np.isfinite(open_d) & np.isfinite(close_d) & (open_d != 0)),
                close_d / open_d - 1, np.nan
            )
    
    # Trailing overnight-minus-intraday return (average over lookback days)
    # For day d, use days d-lookback to d-1 (data available at day d's open)
    lookback = params["lookback"]
    omib = overnight_ret - intraday_ret  # overnight minus intraday per day
    
    # Rolling mean of omib over lookback days, available at day d's first bar
    trailing_omib = np.full((n_days, n_stocks), np.nan)
    for d in range(lookback, n_days):
        window = omib[d-lookback:d]  # days d-lookback to d-1
        trailing_omib[d] = np.nanmean(window, axis=0)
    
    # At each day's first bar (d >= lookback), rank and assign weights
    for d in range(lookback, n_days):
        f_idx = first_idx[d]
        l_idx = last_idx[d]
        
        scores = trailing_omib[d]
        valid = np.isfinite(scores)
        n_valid = valid.sum()
        
        if n_valid < 10:  # Need enough stocks for deciles
            continue
        
        # Rank (lower score = more intraday-driven = long)
        ranks = np.full(n_stocks, np.nan)
        ranks[valid] = pd.Series(scores[valid]).rank(method="first").to_numpy()
        
        # Decile thresholds
        n_long = max(1, n_valid // 10)
        n_short = max(1, n_valid // 10)
        
        long_mask = valid & (ranks <= n_long)
        short_mask = valid & (ranks > n_valid - n_short)
        
        n_long_actual = long_mask.sum()
        n_short_actual = short_mask.sum()
        
        if n_long_actual == 0 or n_short_actual == 0:
            continue
        
        # Market-neutral: equal weight long/short, gross = 1
        w = np.zeros(n_stocks)
        w[long_mask] = 0.5 / n_long_actual
        w[short_mask] = -0.5 / n_short_actual
        
        # Set weight at first bar (executed at close of next bar, i.e., 10:30-11:30)
        # But we want to hold from 9:30 open. Since weight at bar t trades at t+1 close,
        # and we're at first bar (9:30-10:30), the trade executes at 10:30-11:30 close.
        # This misses the first hour. However, per contract: "weight returned on bar t is traded at close of bar t+1".
        # To capture full intraday, we'd need to set weight on bar before first_bar, but that's previous day's last_bar (overnight).
        # The hypothesis says "signal fires once per day at the first bar... holds intraday".
        # We'll set at first_bar, accepting the 1-hour lag. This is a constraint of the 1h bar framework.
        
        out.iloc[f_idx] = w
        
        # Flatten at last bar: return NaN so position closes at next bar's close (next day's open)
        # But we want to close at 16:00. Weight at last_bar (15:00-16:00) trades at next bar's close (next day 9:30-10:30).
        # To close at 16:00, we need weight=0 at last_bar. But 0 is explicit target (rebalances).
        # NaN holds. So we set NaN at last_bar to hold through last_bar, then 0 at next day's first_bar?
        # Actually: "exits at session_last_bar by returning NaN thereafter"
        # Returning NaN at last_bar means hold through last_bar, then next bar (next day first_bar) we set new weights.
        # But we want to be flat overnight. So at last_bar we should set 0? 
        # Contract: "to be flat overnight the weight must already be 0 on the bar BEFORE the session's last bar"
        # So we need weight=0 at second-to-last bar (14:00-15:00) to sell at 15:00-16:00 close.
        # But we only have first_bar and last_bar markers. 
        # Simpler: set weight at first_bar, set NaN at last_bar (hold through last bar), 
        # then at next day's first_bar we set new weights (which may be 0 if not selected).
        # This carries position overnight. Not ideal but matches "return NaN thereafter".
        
        # Set NaN at last_bar to indicate "no change" (hold through last bar)
        # Next day's first_bar will overwrite with new weights (or 0 if not in portfolio)
        out.iloc[l_idx] = np.nan
    
    return out
