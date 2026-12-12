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
    
    # Default to flat if no calendar
    calendar = features.get("calendar") if features is not None else None
    if calendar is None:
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Initialize signals to zero (cash)
    signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Calendar flags
    us_session = calendar["us_session"].fillna(0).astype(bool)
    minutes_since_open = calendar["minutes_since_open"]
    minutes_to_close = calendar["minutes_to_close"]
    
    # Session boundaries
    is_session_open = us_session & (minutes_since_open == 0)
    is_session_close = us_session & (minutes_to_close == 0)
    
    session_open_times = prices.index[is_session_open]
    session_close_times = prices.index[is_session_close]
    
    if len(session_open_times) == 0 or len(session_close_times) == 0:
        return signals
    
    # Daily session-close prices and returns
    daily_close_prices = prices.loc[session_close_times]
    daily_returns = daily_close_prices.pct_change()
    
    # Process each trading day at session open
    for open_time in session_open_times:
        # Daily returns available up to previous session close (strictly before this open)
        prior_returns = daily_returns.loc[:open_time]
        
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
        
        # This day's session close
        day_closes = session_close_times[session_close_times >= open_time]
        if len(day_closes) == 0:
            continue
        close_time = day_closes[0]
        
        # All session bars from open to close (inclusive)
        day_session_mask = us_session & (prices.index >= open_time) & (prices.index <= close_time)
        day_indices = prices.index[day_session_mask]
        
        # Assign weights for the day
        for col in prices.columns:
            if col in low_beta_stocks:
                signals.loc[day_indices, col] = weight
            elif col in high_beta_stocks:
                signals.loc[day_indices, col] = -weight
            else:
                signals.loc[day_indices, col] = 0.0
        
        # Explicit flatten at close
        signals.loc[close_time, :] = 0.0
    
    # Cap gross exposure at 1.0 per row (scale down only)
    gross = signals.abs().sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / gross, 1.0)
    signals = signals.mul(scale, axis=0)
    
    return signals
