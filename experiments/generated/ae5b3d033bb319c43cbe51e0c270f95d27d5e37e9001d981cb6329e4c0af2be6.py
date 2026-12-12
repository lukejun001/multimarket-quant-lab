import numpy as np
import pandas as pd

PARAM_GRID = {
    "beta_lookback": [60, 120],
    "momentum_lookback": [20, 60],
    "vix_threshold": [0.95, 1.05]
}

def signal(prices, volumes, funding, params, features):
    # Initialize output with NaN (hold current position)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Validate required features
    if features is None:
        return out
    if "calendar" not in features or "trading_day_of_week" not in features["calendar"].columns:
        return out
    if "context" not in features:
        return out
    context = features["context"]
    if "vix" not in context.columns or "vix3m" not in context.columns:
        return out
    
    calendar = features["calendar"]
    # Rebalance weekly on Fridays (trading_day_of_week == 4)
    rebalance_days = calendar["trading_day_of_week"] == 4
    
    # VIX term structure ratio (already lagged to publication time)
    vix = context["vix"]
    vix3m = context["vix3m"]
    vix_ratio = vix / vix3m
    
    # Daily returns
    returns = prices.pct_change()
    
    # Equal-weighted market return
    market_return = returns.mean(axis=1)
    
    # Rolling beta to market (market-neutral residual returns)
    beta_lookback = params["beta_lookback"]
    cov = returns.rolling(beta_lookback).cov(market_return)
    var = market_return.rolling(beta_lookback).var()
    beta = cov.div(var, axis=0)
    
    # Residual returns = stock return - beta * market return
    residual_returns = returns.sub(beta.mul(market_return, axis=0), axis=0)
    
    # Residual momentum over lookback window
    momentum_lookback = params["momentum_lookback"]
    residual_momentum = residual_returns.rolling(momentum_lookback).sum()
    
    threshold = params["vix_threshold"]
    
    # Process each rebalance day
    rebalance_indices = np.flatnonzero(rebalance_days.to_numpy())
    for t in rebalance_indices:
        # Skip warm-up period
        if t < max(beta_lookback, momentum_lookback):
            continue
        
        # Current VIX term structure regime
        current_ratio = vix_ratio.iloc[t]
        if not np.isfinite(current_ratio):
            continue
        
        # Cross-sectional residual momentum ranks
        mom = residual_momentum.iloc[t].to_numpy()
        valid = np.isfinite(mom)
        n_valid = valid.sum()
        if n_valid < 20:  # Need sufficient stocks for deciles
            continue
        
        # Rank valid stocks (1 = lowest momentum)
        ranks = np.full(len(mom), np.nan)
        ranks[valid] = pd.Series(mom[valid]).rank(method="first").to_numpy()
        
        # Regime-dependent portfolio construction
        p_low = np.nanpercentile(ranks[valid], 10)
        p_high = np.nanpercentile(ranks[valid], 90)
        
        if current_ratio < threshold:
            # Contango (ratio < 1): volatility risk premium positive -> reversal
            long_mask = ranks <= p_low      # long bottom decile (low momentum)
            short_mask = ranks >= p_high    # short top decile (high momentum)
        else:
            # Backwardation (ratio >= 1): volatility risk premium negative/zero -> momentum
            long_mask = ranks >= p_high     # long top decile (high momentum)
            short_mask = ranks <= p_low     # short bottom decile (low momentum)
        
        n_long = long_mask.sum()
        n_short = short_mask.sum()
        if n_long > 0 and n_short > 0:
            weights = np.zeros(len(mom))
            weights[long_mask] = 1.0 / n_long
            weights[short_mask] = -1.0 / n_short
            out.iloc[t] = weights
    
    return out