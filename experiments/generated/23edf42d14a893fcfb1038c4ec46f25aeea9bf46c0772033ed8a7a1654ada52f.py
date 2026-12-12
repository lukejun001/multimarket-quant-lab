import pandas as pd
import numpy as np


PARAM_GRID = {
    'accel_lookback': [3, 5],
    'entry_threshold': [1.0, 1.5],
    'max_hold': [12, 24]
}


def signal(prices, volumes, funding, params, features):
    """
    Cross-asset funding rate acceleration momentum on BTC/ETH perps.
    
    Goes long the asset with higher funding acceleration, short the other,
    dollar-neutral, when acceleration spread exceeds volatility-scaled threshold.
    Exits on spread reversion to zero, sign flip, or max hold.
    """
    # Extract parameters
    accel_lookback = params['accel_lookback']
    entry_threshold = params['entry_threshold']
    max_hold = params['max_hold']
    
    # Instruments (assume order matches prices columns)
    cols = prices.columns.tolist()
    if len(cols) < 2:
        return pd.DataFrame(np.nan, index=prices.index, columns=cols)
    
    # Get funding data
    if funding is None:
        return pd.DataFrame(np.nan, index=prices.index, columns=cols)
    
    # Align funding to prices index (should already be aligned)
    funding = funding.reindex(prices.index, columns=cols)
    
    # Need at least two columns with funding data
    valid_cols = [c for c in cols if c in funding.columns and funding[c].notna().any()]
    if len(valid_cols) < 2:
        return pd.DataFrame(np.nan, index=prices.index, columns=cols)
    
    # Use first two valid columns (BTC, ETH)
    c1, c2 = valid_cols[0], valid_cols[1]
    f1 = funding[c1].astype(float)
    f2 = funding[c2].astype(float)
    
    # Compute funding acceleration: second difference with lookback
    # velocity[t] = funding[t] - funding[t-lookback]
    # acceleration[t] = velocity[t] - velocity[t-1]
    # = funding[t] - funding[t-1] - funding[t-lookback] + funding[t-1-lookback]
    vel1 = f1.diff(accel_lookback)
    vel2 = f2.diff(accel_lookback)
    accel1 = vel1.diff(1)
    accel2 = vel2.diff(1)
    
    # Acceleration spread
    spread = accel1 - accel2
    
    # Rolling std of spread (volatility scaling), lagged by 1 to avoid lookahead
    vol_window = 48  # 48 hours
    spread_std = spread.rolling(window=vol_window, min_periods=12).std().shift(1)
    
    # Threshold
    threshold = entry_threshold * spread_std
    
    # Initialize targets with NaN (hold)
    targets = pd.DataFrame(np.nan, index=prices.index, columns=cols)
    
    # State machine
    position = 0  # 0: flat, 1: long c1/short c2, -1: long c2/short c1
    entry_idx = -1
    
    for i in range(len(prices)):
        # Default: if flat, cash (0); if in position, hold (NaN)
        if position == 0:
            targets.iloc[i, targets.columns.get_loc(c1)] = 0.0
            targets.iloc[i, targets.columns.get_loc(c2)] = 0.0
        else:
            targets.iloc[i, targets.columns.get_loc(c1)] = np.nan
            targets.iloc[i, targets.columns.get_loc(c2)] = np.nan
        
        # Check exit conditions first (if in position)
        if position != 0:
            hold_time = i - entry_idx
            exit_signal = False
            
            # Max hold exit
            if hold_time >= max_hold:
                exit_signal = True
            # Spread reversion / sign flip exit (need previous spread)
            elif i > 0 and not np.isnan(spread.iloc[i]) and not np.isnan(spread.iloc[i-1]):
                if spread.iloc[i] * spread.iloc[i-1] <= 0:
                    exit_signal = True
            
            if exit_signal:
                position = 0
                entry_idx = -1
                targets.iloc[i, targets.columns.get_loc(c1)] = 0.0
                targets.iloc[i, targets.columns.get_loc(c2)] = 0.0
                continue
        
        # Check entry conditions (if flat)
        if position == 0:
            # Need valid spread and threshold
            if not np.isnan(spread.iloc[i]) and not np.isnan(threshold.iloc[i]) and threshold.iloc[i] > 0:
                if spread.iloc[i] > threshold.iloc[i]:
                    # Long c1, short c2
                    position = 1
                    entry_idx = i
                    targets.iloc[i, targets.columns.get_loc(c1)] = 0.5
                    targets.iloc[i, targets.columns.get_loc(c2)] = -0.5
                elif spread.iloc[i] < -threshold.iloc[i]:
                    # Long c2, short c1
                    position = -1
                    entry_idx = i
                    targets.iloc[i, targets.columns.get_loc(c1)] = -0.5
                    targets.iloc[i, targets.columns.get_loc(c2)] = 0.5
    
    # Ensure gross exposure <= 1 (already 0.5+0.5=1)
    # Replace any remaining NaN in non-traded columns with 0
    for c in cols:
        if c not in [c1, c2]:
            targets[c] = 0.0
    
    return targets
