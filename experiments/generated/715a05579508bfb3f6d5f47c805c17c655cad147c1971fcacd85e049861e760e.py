import numpy as np
import pandas as pd

PARAM_GRID = {
    "holding_period": [5, 7, 10],
    "min_history": [120, 252],
}

# Instrument classification per hypothesis
REAL_ASSETS = ["GC=F", "CL=F", "HG=F", "SI=F", "ZC=F"]      # Inflation-linked / real assets
DURATION_ASSETS = ["ZN=F", "ES=F", "NQ=F"]                    # Duration-sensitive assets
ALL_INSTRUMENTS = REAL_ASSETS + DURATION_ASSETS


def signal(prices, volumes, funding, params, features):
    """
    Real Yield Regime Rotation Across Futures.
    
    Uses 60-day changes in 10-year real yield (lagged to publication) to identify
    regime shifts. Top quintile -> long real assets, short duration assets.
    Bottom quintile -> reverse. Hold for holding_period days.
    """
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Extract real yield from context (already lagged to publication)
    if features is None or "context" not in features:
        return out
    context = features["context"]
    if "real_yield_10y" not in context.columns:
        return out
    
    real_yield = context["real_yield_10y"].reindex(prices.index).ffill()
    
    # Need sufficient history for 60-day change + percentile calculation
    min_hist = params["min_history"]
    if real_yield.notna().sum() < min_hist:
        return out
    
    # Compute 60-day change in real yield (uses only data up to current bar)
    ry_change = real_yield.diff(60)
    
    # Expanding quintile thresholds (20th and 80th percentiles of past changes)
    # Shift by 1 so thresholds use only strictly past data
    expanding_20 = ry_change.expanding(min_periods=min_hist).quantile(0.20).shift(1)
    expanding_80 = ry_change.expanding(min_periods=min_hist).quantile(0.80).shift(1)
    
    # Determine regime: 1 = rising (top quintile), -1 = falling (bottom quintile), 0 = neutral
    regime = pd.Series(0, index=prices.index, dtype=int)
    regime[ry_change > expanding_80] = 1
    regime[ry_change < expanding_20] = -1
    
    # Only act on regime changes to limit turnover
    regime_change = regime.diff().fillna(0) != 0
    
    holding_period = params["holding_period"]
    n_real = len(REAL_ASSETS)
    n_dur = len(DURATION_ASSETS)
    
    # Position sizing: 0.5 gross long, 0.5 gross short = 1.0 gross total
    w_real_long = 0.5 / n_real
    w_real_short = -0.5 / n_real
    w_dur_long = 0.5 / n_dur
    w_dur_short = -0.5 / n_dur
    
    # Track remaining hold days for each instrument
    hold_remaining = pd.DataFrame(0, index=prices.index, columns=prices.columns, dtype=int)
    
    for t in range(len(prices.index)):
        if t == 0:
            continue
            
        # Carry forward hold_remaining from previous bar (decrement)
        hold_remaining.iloc[t] = np.maximum(hold_remaining.iloc[t-1] - 1, 0)
        
        # Check for regime change today
        if regime_change.iloc[t]:
            new_regime = regime.iloc[t]
            
            if new_regime == 1:  # Real yields rising sharply
                # Long real assets, short duration assets
                for inst in REAL_ASSETS:
                    if inst in prices.columns:
                        out.iloc[t, prices.columns.get_loc(inst)] = w_real_long
                        hold_remaining.iloc[t, prices.columns.get_loc(inst)] = holding_period
                for inst in DURATION_ASSETS:
                    if inst in prices.columns:
                        out.iloc[t, prices.columns.get_loc(inst)] = w_dur_short
                        hold_remaining.iloc[t, prices.columns.get_loc(inst)] = holding_period
                        
            elif new_regime == -1:  # Real yields falling sharply
                # Short real assets, long duration assets
                for inst in REAL_ASSETS:
                    if inst in prices.columns:
                        out.iloc[t, prices.columns.get_loc(inst)] = w_real_short
                        hold_remaining.iloc[t, prices.columns.get_loc(inst)] = holding_period
                for inst in DURATION_ASSETS:
                    if inst in prices.columns:
                        out.iloc[t, prices.columns.get_loc(inst)] = w_dur_long
                        hold_remaining.iloc[t, prices.columns.get_loc(inst)] = holding_period
                        
            else:  # Regime returned to neutral
                # Flatten all positions
                for inst in ALL_INSTRUMENTS:
                    if inst in prices.columns:
                        out.iloc[t, prices.columns.get_loc(inst)] = 0.0
                        hold_remaining.iloc[t, prices.columns.get_loc(inst)] = 0
        
        # If holding period expired today, flatten (return to neutral)
        # This happens automatically because hold_remaining hits 0 and we don't restate weights
        # But we need explicit 0 on expiry day to close position
        expired = (hold_remaining.iloc[t-1] == 1) & (hold_remaining.iloc[t] == 0)
        if expired.any():
            for inst in prices.columns[expired.values]:
                out.iloc[t, prices.columns.get_loc(inst)] = 0.0
    
    # Cap gross leverage at 1.0 per row (should already be satisfied by construction)
    # But ensure any explicit targets don't exceed
    gross = out.abs().sum(axis=1)
    over = gross > 1.0
    if over.any():
        out.loc[over] = out.loc[over].div(gross[over], axis=0)
    
    return out