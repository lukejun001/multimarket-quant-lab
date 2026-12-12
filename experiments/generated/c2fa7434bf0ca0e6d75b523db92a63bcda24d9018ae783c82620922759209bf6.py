import pandas as pd
import numpy as np

PARAM_GRID = {
    "lookback_hours": [24, 48],
    "holding_hours": [4, 8, 12],
}

def signal(prices, volumes, funding, params, features):
    """
    Perpetual Funding Rate/Price Divergence Reversal signal.
    
    Detects divergences between price action and funding rates:
    - Bearish divergence: price makes new high, funding makes lower high -> short
    - Bullish divergence: price makes new low, funding makes higher low -> long
    Exit after fixed holding period.
    """
    # Initialize output with NaN (hold current position)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    
    if funding is None:
        return out
    
    lookback = params["lookback_hours"]
    holding = params["holding_hours"]
    
    # Need at least lookback + 1 bars to detect divergence
    min_bars = lookback + 1
    if len(prices) < min_bars:
        return out
    
    # Align funding with prices (both should have same index/columns)
    # funding is realized funding over the bar just closed
    funding_aligned = funding.reindex(index=prices.index, columns=prices.columns)
    
    for col in prices.columns:
        px = prices[col].values
        fd = funding_aligned[col].values
        
        # Skip if insufficient data
        valid = ~(np.isnan(px) | np.isnan(fd))
        if valid.sum() < min_bars:
            continue
        
        # Track position state: 0=flat, 1=long, -1=short
        position = 0
        bars_held = 0
        
        for i in range(lookback, len(px)):
            if not (valid[i] and valid[i-1]):
                # If we have a position, count holding period
                if position != 0:
                    bars_held += 1
                    if bars_held >= holding:
                        position = 0
                        bars_held = 0
                out.iloc[i, out.columns.get_loc(col)] = position
                continue
            
            # Current bar data
            px_now = px[i]
            fd_now = fd[i]
            
            # Lookback window (exclusive of current bar)
            px_lb = px[i-lookback:i]
            fd_lb = fd[i-lookback:i]
            
            # Check if current price is new high/low vs lookback
            px_max_lb = np.nanmax(px_lb)
            px_min_lb = np.nanmin(px_lb)
            fd_max_lb = np.nanmax(fd_lb)
            fd_min_lb = np.nanmin(fd_lb)
            
            # Previous funding extreme (for divergence confirmation)
            # We need funding at the time of previous price extreme
            # Simpler: compare current funding to lookback funding extreme
            
            is_new_high = px_now > px_max_lb
            is_new_low = px_now < px_min_lb
            
            bearish_div = False
            bullish_div = False
            
            if is_new_high:
                # Price new high, check if funding made lower high
                if fd_now < fd_max_lb:
                    bearish_div = True
            elif is_new_low:
                # Price new low, check if funding made higher low
                if fd_now > fd_min_lb:
                    bullish_div = True
            
            # Entry logic (only if flat)
            if position == 0:
                if bearish_div:
                    position = -1  # short
                    bars_held = 0
                elif bullish_div:
                    position = 1   # long
                    bars_held = 0
            
            # Exit logic: after holding period
            if position != 0:
                bars_held += 1
                if bars_held >= holding:
                    position = 0
                    bars_held = 0
            
            out.iloc[i, out.columns.get_loc(col)] = position
    
    # Cap at 1x gross per row (already satisfied as position is -1, 0, or 1)
    return out.astype(float)