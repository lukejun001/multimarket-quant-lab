import numpy as np
import pandas as pd

PARAM_GRID = {
    "corr_lookback": [60],
    "neg_threshold": [-0.2, -0.3],
    "pos_threshold": [0.2, 0.3],
    "confirm_lookback": [5, 10],
    "vol_lookback": [60],
}

def signal(prices, volumes, funding, params, features):
    # Output initialized to NaN (hold current position)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Need at least two instruments for correlation
    required = ["SPY", "TLT"]
    if not all(c in prices.columns for c in required):
        return out
    
    # Daily returns (uses only data up to current bar)
    returns = prices.pct_change()
    
    # Rolling correlation between SPY and TLT
    spy_ret = returns["SPY"]
    tlt_ret = returns["TLT"]
    corr = spy_ret.rolling(params["corr_lookback"]).corr(tlt_ret)
    
    # Context confirmation features (already lagged to publication date)
    context = features.get("context") if features else None
    has_yield_curve = context is not None and "yield_curve_10y_2y" in context.columns
    has_breakeven = context is not None and "breakeven_inflation_10y" in context.columns
    
    yc = context["yield_curve_10y_2y"] if has_yield_curve else pd.Series(np.nan, index=prices.index)
    be = context["breakeven_inflation_10y"] if has_breakeven else pd.Series(np.nan, index=prices.index)
    
    # Confirmation: rising over confirm_lookback (handle NaN gracefully)
    yc_rising = yc > yc.shift(params["confirm_lookback"])
    be_rising = be > be.shift(params["confirm_lookback"])
    
    # Raw regime from correlation
    neg_thresh = params["neg_threshold"]
    pos_thresh = params["pos_threshold"]
    
    raw_regime = pd.Series(0, index=prices.index, dtype=int)
    raw_regime[corr < neg_thresh] = -1   # negative correlation regime
    raw_regime[corr > pos_thresh] = 1    # positive correlation regime
    # 0 = neutral
    
    # Confirmed regime: use context if available, otherwise fall back to raw regime
    confirmed_regime = pd.Series(0, index=prices.index, dtype=int)
    
    # Negative correlation regime: require yc_rising if context available, else use raw
    neg_mask = (raw_regime == -1)
    if has_yield_curve:
        confirmed_regime[neg_mask & yc_rising] = -1
        # If context exists but confirmation fails, stay neutral for this regime
    else:
        confirmed_regime[neg_mask] = -1
    
    # Positive correlation regime: require be_rising if context available, else use raw
    pos_mask = (raw_regime == 1)
    if has_breakeven:
        confirmed_regime[pos_mask & be_rising] = 1
    else:
        confirmed_regime[pos_mask] = 1
    
    # Neutral regime (raw_regime == 0) stays 0
    
    # Detect regime changes (only trade on changes)
    regime_changes = confirmed_regime.diff().fillna(0) != 0
    change_indices = np.flatnonzero(regime_changes.to_numpy())
    
    # Volatility for equal-risk weighting
    vol = returns.rolling(params["vol_lookback"]).std()
    inv_vol = 1.0 / vol.replace(0, np.nan)
    
    # All possible instruments in our universe
    universe = ["SPY", "TLT", "GLD", "BTCUSDT"]
    available = [c for c in universe if c in prices.columns]
    
    for t in change_indices:
        # Instruments with valid prices on this bar
        price_row = prices.iloc[t]
        valid = [c for c in available if pd.notna(price_row.get(c))]
        if not valid:
            continue
        
        regime = confirmed_regime.iloc[t]
        
        # Target instruments per regime
        if regime == -1:      # negative correlation: SPY+TLT+GLD+BTC
            target_instruments = [c for c in ["SPY", "TLT", "GLD", "BTCUSDT"] if c in valid]
        elif regime == 1:     # positive correlation: GLD+BTC
            target_instruments = [c for c in ["GLD", "BTCUSDT"] if c in valid]
        else:                 # neutral: SPY+GLD
            target_instruments = [c for c in ["SPY", "GLD"] if c in valid]
        
        if not target_instruments:
            continue
        
        # Equal-risk (inverse volatility) weights among target instruments
        iv = inv_vol.iloc[t][target_instruments]
        iv = iv[pd.notna(iv)]
        if iv.empty:
            continue
        
        weights = iv / iv.sum()
        
        # Cap gross exposure at 1x
        gross = weights.abs().sum()
        if gross > 1.0:
            weights = weights / gross
        
        # Write explicit targets only on this bar (NaN elsewhere = hold)
        out.iloc[t, out.columns.get_indexer(weights.index)] = weights.values
    
    return out