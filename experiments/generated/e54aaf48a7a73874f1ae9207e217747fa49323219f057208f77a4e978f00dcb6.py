import pandas as pd
import numpy as np

PARAM_GRID = {
    'lookback_hours': [48, 168],
    'entry_z': [1.5, 2.0],
    'max_hold_hours': [48, 72]
}

def signal(prices, volumes, funding, params, features):
    # Ensure we have the required instruments
    required = ['hyperliquid:BTC', 'hyperliquid:ETH']
    for col in required:
        if col not in prices.columns:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Need funding data for both
    if funding is None or not all(c in funding.columns for c in required):
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    btc_funding = funding['hyperliquid:BTC']
    eth_funding = funding['hyperliquid:ETH']
    
    # Compute funding spread: ETH - BTC
    spread = eth_funding - btc_funding
    
    # Rolling z-score
    lookback = params['lookback_hours']
    entry_z = params['entry_z']
    max_hold = params['max_hold_hours']
    
    # Need enough data for rolling stats
    min_periods = min(24, lookback // 2)
    roll_mean = spread.rolling(lookback, min_periods=min_periods).mean()
    roll_std = spread.rolling(lookback, min_periods=min_periods).std()
    
    # Avoid division by zero
    roll_std = roll_std.replace(0, np.nan)
    zscore = (spread - roll_mean) / roll_std
    
    # Initialize positions
    n = len(prices)
    pos_btc = np.zeros(n)
    pos_eth = np.zeros(n)
    
    # State tracking
    in_position = False
    position_type = 0  # 1 = long BTC/short ETH, -1 = long ETH/short BTC
    entry_idx = -1
    
    for i in range(n):
        z = zscore.iloc[i] if not pd.isna(zscore.iloc[i]) else 0.0
        
        if not in_position:
            # Check entry conditions
            if z > entry_z:
                # ETH funding expensive -> short ETH, long BTC
                position_type = 1
                in_position = True
                entry_idx = i
            elif z < -entry_z:
                # BTC funding expensive -> short BTC, long ETH
                position_type = -1
                in_position = True
                entry_idx = i
        else:
            # Check exit conditions
            hours_held = i - entry_idx
            exit_signal = False
            
            # Exit on z-score crossing zero (mean reversion)
            if position_type == 1 and z <= 0:
                exit_signal = True
            elif position_type == -1 and z >= 0:
                exit_signal = True
            
            # Exit on max hold
            if hours_held >= max_hold:
                exit_signal = True
            
            if exit_signal:
                in_position = False
                position_type = 0
                entry_idx = -1
        
        # Set positions (market neutral, 0.5 each leg = 1.0 gross)
        if in_position:
            if position_type == 1:
                pos_btc[i] = 0.5
                pos_eth[i] = -0.5
            else:
                pos_btc[i] = -0.5
                pos_eth[i] = 0.5
    
    # Build output DataFrame
    out = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    out['hyperliquid:BTC'] = pos_btc
    out['hyperliquid:ETH'] = pos_eth
    
    return out
