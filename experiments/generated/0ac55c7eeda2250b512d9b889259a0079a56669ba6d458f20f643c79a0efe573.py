import numpy as np
import pandas as pd

PARAM_GRID = {
    "vol_window": [60, 90],
    "credit_window": [20, 30],
    "threshold": [0.5, 1.0]
}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    vol_window = params["vol_window"]
    credit_window = params["credit_window"]
    threshold = params["threshold"]
    
    # Need context with credit_hyg
    if features is None or "context" not in features or features["context"] is None:
        return out
    context = features["context"]
    if "credit_hyg" not in context.columns:
        return out
    if "calendar" not in features or features["calendar"] is None:
        return out
    calendar = features["calendar"]
    if "trading_days_to_month_end" not in calendar.columns:
        return out
    
    credit_hyg = context["credit_hyg"].reindex(prices.index).ffill()
    
    # Compute credit_hyg momentum: change over credit_window days
    credit_change = credit_hyg.diff(credit_window)
    
    # Rolling std of credit_change (use 60-day window for standardization)
    credit_std = credit_change.rolling(60, min_periods=20).std()
    
    # Z-score like signal
    credit_z = credit_change / credit_std.replace(0, np.nan)
    
    # Rebalance days: last trading day of month
    rebalance_days = calendar["trading_days_to_month_end"].reindex(prices.index) == 0
    rebalance_idx = np.flatnonzero(rebalance_days.to_numpy())
    
    # Daily returns for volatility calculation
    returns = prices.pct_change()
    
    # Rolling realized volatility (std of daily returns)
    realized_vol = returns.rolling(vol_window, min_periods=vol_window//2).std()
    
    n_stocks = len(prices.columns)
    quintile_size = max(1, n_stocks // 5)  # 8 for 40 stocks
    
    for t in rebalance_idx:
        # Valid stocks on this day (have price and vol)
        price_row = prices.iloc[t]
        vol_row = realized_vol.iloc[t]
        valid = price_row.notna() & vol_row.notna()
        valid_stocks = valid[valid].index
        
        if len(valid_stocks) < 10:  # Need enough stocks for quintiles
            continue
        
        # Rank by volatility (low to high)
        vol_valid = vol_row[valid_stocks]
        ranked = vol_valid.rank(method="first")
        
        # Bottom quintile (low vol) and top quintile (high vol)
        low_vol_stocks = ranked.nsmallest(quintile_size).index
        high_vol_stocks = ranked.nlargest(quintile_size).index
        
        # Credit signal on this day (use value known at close of day t)
        z_val = credit_z.iloc[t] if t < len(credit_z) else np.nan
        
        # Position sizing: market neutral, gross = 1.0
        n_leg = len(low_vol_stocks) + len(high_vol_stocks)
        if n_leg == 0:
            continue
        weight_per_stock = 1.0 / n_leg
        
        # Build weight vector for ALL valid stocks: default 0 (flat)
        weights = pd.Series(0.0, index=valid_stocks)
        
        if np.isfinite(z_val):
            if z_val > threshold:
                # Spreads widening rapidly: long low-vol, short high-vol
                weights[low_vol_stocks] = weight_per_stock
                weights[high_vol_stocks] = -weight_per_stock
            elif z_val < -threshold:
                # Spreads tightening rapidly: reverse
                weights[low_vol_stocks] = -weight_per_stock
                weights[high_vol_stocks] = weight_per_stock
            # else: |z_val| <= threshold -> stay flat (weights already 0)
        # else: z_val not finite -> stay flat (weights already 0)
        
        # Write explicit targets for this rebalance day (0 or ±leg weight)
        out.iloc[t, out.columns.get_indexer(valid_stocks)] = weights.to_numpy()
    
    # Non-rebalance days remain NaN -> hold
    return out
