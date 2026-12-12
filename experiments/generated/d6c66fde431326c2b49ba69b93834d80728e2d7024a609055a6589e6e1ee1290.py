import pandas as pd
import numpy as np

PARAM_GRID = {
    "beta_lookback": [60, 120],
    "quantile": [0.2, 0.3]
}

def signal(prices, volumes, funding, params, features):
    """
    Intraday Beta Premium Reversal: Long low-beta, short high-beta stocks during regular trading session only.
    
    Parameters:
    - beta_lookback: rolling window in days for beta estimation (60 or 120)
    - quantile: fraction of stocks to long/short (0.2 or 0.3)
    """
    beta_lookback = params["beta_lookback"]
    quantile = params["quantile"]
    
    # Initialize signals to zero (cash)
    signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Get calendar data
    calendar = features.get("calendar") if features is not None else None
    if calendar is None:
        return signals
    
    # Calendar flags - handle both 0/1 and True/False
    if "us_session" not in calendar.columns:
        return signals
    us_session = calendar["us_session"].fillna(0).astype(float) > 0.5
    
    if "minutes_to_close" not in calendar.columns:
        return signals
    minutes_to_close = calendar["minutes_to_close"]
    
    # Detect session boundaries
    # Session start: transition from non-session to session
    session_start = us_session & (~us_session.shift(1, fill_value=False))
    # Session end: last bar of session (minutes_to_close == 0)
    session_end = us_session & (minutes_to_close == 0)
    
    session_start_times = prices.index[session_start]
    session_end_times = prices.index[session_end]
    
    if len(session_start_times) == 0 or len(session_end_times) == 0:
        return signals
    
    # Daily session-close prices (at session_end) and returns
    # Ensure we only use session_end_times that exist in prices index
    valid_end_times = session_end_times[session_end_times.isin(prices.index)]
    if len(valid_end_times) == 0:
        return signals
    
    daily_close_prices = prices.loc[valid_end_times]
    daily_returns = daily_close_prices.pct_change()
    
    # Process each trading day at session start
    for open_time in session_start_times:
        # Daily returns available up to previous session close (strictly before this open)
        # daily_returns index is valid_end_times (session close timestamps)
        prior_returns = daily_returns.loc[daily_returns.index < open_time]
        
        # Need sufficient history
        if len(prior_returns) < beta_lookback:
            continue
        
        # Most recent beta_lookback daily returns
        recent_returns = prior_returns.iloc[-beta_lookback:]
        
        # Keep only stocks with full data in the window
        valid_mask = recent_returns.notna().all()
        valid_stocks = recent_returns.columns[valid_mask]
        n_valid = len(valid_stocks)
        
        if n_valid < 10:  # Minimum universe size
            continue
        
        recent_returns = recent_returns[valid_stocks]
        
        # Equal-weight market portfolio return
        market_return = recent_returns.mean(axis=1)
        market_var = market_return.var()
        if market_var <= 1e-12:
            continue
        
        # Betas: cov(stock, market) / var(market)
        covs = recent_returns.apply(lambda col: col.cov(market_return))
        betas = covs / market_var
        
        # Select quantiles
        n_quantile = max(1, int(np.floor(n_valid * quantile)))
        low_beta_stocks = betas.nsmallest(n_quantile).index
        high_beta_stocks = betas.nlargest(n_quantile).index
        
        weight = 1.0 / (2 * n_quantile)
        
        # This day's session end - first session_end_time >= open_time
        day_ends = session_end_times[session_end_times >= open_time]
        if len(day_ends) == 0:
            continue
        close_time = day_ends[0]
        
        # All session bars from open to close (inclusive)
        day_session_mask = us_session & (prices.index >= open_time) & (prices.index <= close_time)
        day_indices = prices.index[day_session_mask]
        
        if len(day_indices) == 0:
            continue
        
        # Assign weights for the day
        # Vectorized assignment
        for col in low_beta_stocks:
            if col in signals.columns:
                signals.loc[day_indices, col] = weight
        for col in high_beta_stocks:
            if col in signals.columns:
                signals.loc[day_indices, col] = -weight
        # Others remain 0 (already initialized)
        
        # Explicit flatten at close (set to 0 at close_time)
        if close_time in signals.index:
            signals.loc[close_time, :] = 0.0
    
    # Cap gross exposure at 1.0 per row (scale down only)
    gross = signals.abs().sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / gross, 1.0)
    signals = signals.mul(scale, axis=0)
    
    return signals
