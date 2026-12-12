import pandas as pd
import numpy as np

PARAM_GRID = {
    "iv_percentile_threshold": [0.5, 0.6],
    "lookback_bars": [6, 9, 12],
    "rebalance_every": [4],
}

def signal(prices, volumes, funding, params, features):
    """
    Cross-sectional momentum/reversal regime switch on crypto spot majors via BTC implied volatility.
    
    Low BTC IV regime (complacency) -> momentum: long strongest, short weakest over lookback.
    High BTC IV regime (fear) -> reversal: long weakest, short strongest over lookback.
    Rebalances every `rebalance_every` hours (bars).
    """
    # --- Inputs & params ---
    iv_thresh = params.get("iv_percentile_threshold", 0.5)
    lookback = params.get("lookback_bars", 6)
    rebal_every = params.get("rebalance_every", 4)
    
    n_assets = prices.shape[1]
    n_bars = len(prices)
    
    # Output initialized to NaN (hold current position)
    weights = pd.DataFrame(
        np.nan, index=prices.index, columns=prices.columns, dtype=float
    )
    
    # --- Get BTC implied volatility from context ---
    btc_iv = None
    if features is not None and "context" in features and features["context"] is not None:
        ctx = features["context"]
        if "btc_implied_vol" in ctx.columns:
            # Context is already lagged to publication time; align to prices index
            btc_iv = ctx["btc_implied_vol"].reindex(prices.index, method="ffill")
    
    if btc_iv is None or btc_iv.isna().all():
        # No IV data -> return all NaN (hold)
        return weights
    
    # --- Compute expanding IV percentile (no lookahead) ---
    # For each bar, percentile of current IV vs all prior IVs (including current)
    iv_percentile = pd.Series(index=prices.index, dtype=float)
    for i in range(n_bars):
        if i == 0:
            iv_percentile.iloc[i] = 0.5  # neutral at start
        else:
            hist = btc_iv.iloc[:i+1].dropna()
            if len(hist) > 1:
                iv_percentile.iloc[i] = (hist < btc_iv.iloc[i]).mean()
            else:
                iv_percentile.iloc[i] = 0.5
    
    # Regime: 1 = low IV (momentum), -1 = high IV (reversal)
    regime = np.where(iv_percentile <= iv_thresh, 1, -1)
    
    # --- Compute lookback returns for each asset ---
    # Simple return over lookback bars: (p_t / p_{t-lookback}) - 1
    # Use shift to avoid lookahead
    returns = prices / prices.shift(lookback) - 1
    
    # --- Rebalancing schedule: every `rebal_every` bars starting from first valid bar ---
    # First bar where we have enough history for returns
    first_valid = lookback
    rebal_mask = pd.Series(False, index=prices.index)
    if first_valid < n_bars:
        rebal_mask.iloc[first_valid::rebal_every] = True
    
    # --- Compute target weights at each rebalance ---
    target_weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    
    for i in range(first_valid, n_bars):
        if not rebal_mask.iloc[i]:
            continue
        
        ret_row = returns.iloc[i].dropna()
        if len(ret_row) < 2:
            continue
        
        # Rank assets by return (1 = highest return)
        ranks = ret_row.rank(ascending=False, method="first")
        n_valid = len(ret_row)
        
        # Long top, short bottom (equal weight)
        # Number of positions per side: max 1 if few assets, else ~1/3
        k = max(1, n_valid // 3)
        
        if regime[i] == 1:
            # Momentum: long highest returns, short lowest returns
            long_assets = ranks[ranks <= k].index
            short_assets = ranks[ranks > n_valid - k].index
        else:
            # Reversal: long lowest returns, short highest returns
            long_assets = ranks[ranks > n_valid - k].index
            short_assets = ranks[ranks <= k].index
        
        w = pd.Series(0.0, index=prices.columns)
        if len(long_assets) > 0:
            w[long_assets] = 1.0 / len(long_assets)
        if len(short_assets) > 0:
            w[short_assets] = -1.0 / len(short_assets)
        
        # Cap gross exposure at 1x
        gross = w.abs().sum()
        if gross > 1.0:
            w = w / gross
        
        target_weights.iloc[i] = w
    
    # --- Forward fill weights between rebalances ---
    # Only forward fill after first valid rebalance
    weights = target_weights.ffill()
    
    # Before first rebalance, keep NaN (hold)
    if first_valid < n_bars:
        weights.iloc[:first_valid] = np.nan
    
    # Ensure same index/columns as prices
    weights = weights.reindex(index=prices.index, columns=prices.columns)
    
    return weights
