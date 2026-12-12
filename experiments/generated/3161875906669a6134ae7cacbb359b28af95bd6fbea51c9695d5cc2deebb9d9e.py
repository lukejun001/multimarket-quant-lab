import numpy as np
import pandas as pd

PARAM_GRID = {
    "beta_lookback": [60, 120],
    "momentum_lookback": [20, 60],
    "vix_threshold": [0.95, 1.05]
}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    if features is None:
        return out
    if "calendar" not in features:
        return out
    calendar = features["calendar"]
    # Use trading_day_of_week if available, else fall back to session_last_bar for weekly rebalance
    if "trading_day_of_week" in calendar.columns:
        rebalance_days = calendar["trading_day_of_week"] == 4  # Friday
    elif "session_last_bar" in calendar.columns:
        # For daily bars, session_last_bar marks end of week? No, it marks end of day.
        # Instead, resample to weekly: rebalance on last bar of each week (Friday)
        # Use day_of_week from index if calendar doesn't have it
        rebalance_days = prices.index.dayofweek == 4
    else:
        rebalance_days = prices.index.dayofweek == 4
    
    if "context" not in features:
        return out
    context = features["context"]
    if "vix" not in context.columns or "vix3m" not in context.columns:
        return out
    
    vix = context["vix"]
    vix3m = context["vix3m"]
    # Align to prices index (context is already lagged to publication)
    vix = vix.reindex(prices.index, method="ffill")
    vix3m = vix3m.reindex(prices.index, method="ffill")
    vix_ratio = vix / vix3m
    
    returns = prices.pct_change()
    market_return = returns.mean(axis=1)
    
    beta_lookback = params["beta_lookback"]
    momentum_lookback = params["momentum_lookback"]
    warmup = max(beta_lookback, momentum_lookback) + 5
    
    # Rolling beta
    cov = returns.rolling(beta_lookback).cov(market_return)
    var = market_return.rolling(beta_lookback).var()
    beta = cov.div(var, axis=0)
    
    residual_returns = returns.sub(beta.mul(market_return, axis=0), axis=0)
    residual_momentum = residual_returns.rolling(momentum_lookback).sum()
    
    threshold = params["vix_threshold"]
    rebalance_indices = np.flatnonzero(rebalance_days.to_numpy())
    
    for t in rebalance_indices:
        if t < warmup:
            continue
        current_ratio = vix_ratio.iloc[t]
        if not np.isfinite(current_ratio):
            continue
        
        mom = residual_momentum.iloc[t].to_numpy()
        valid = np.isfinite(mom)
        n_valid = valid.sum()
        if n_valid < 20:
            continue
        
        # Rank valid stocks (1 = lowest momentum, n_valid = highest)
        ranks = np.full(len(mom), np.nan)
        ranks[valid] = pd.Series(mom[valid]).rank(method="first").to_numpy()
        
        # Decile cutoffs: bottom 10% and top 10% by rank
        n_decile = max(1, int(np.ceil(n_valid * 0.1)))
        # Get indices of valid stocks sorted by momentum
        valid_idx = np.where(valid)[0]
        sorted_idx = valid_idx[np.argsort(mom[valid])]
        
        if current_ratio < threshold:
            # Contango: reversal - long bottom decile, short top decile
            long_idx = sorted_idx[:n_decile]
            short_idx = sorted_idx[-n_decile:]
        else:
            # Backwardation: momentum - long top decile, short bottom decile
            long_idx = sorted_idx[-n_decile:]
            short_idx = sorted_idx[:n_decile]
        
        n_long = len(long_idx)
        n_short = len(short_idx)
        if n_long > 0 and n_short > 0:
            weights = np.zeros(len(mom))
            weights[long_idx] = 1.0 / n_long
            weights[short_idx] = -1.0 / n_short
            out.iloc[t] = weights
    
    return out
