import pandas as pd
import numpy as np

PARAM_GRID = {
    "momentum_lookback": [24, 72],
    "momentum_z_threshold": [1.0, 1.5],
    "funding_extreme_threshold": [0.2, 0.3],
}

def signal(prices, volumes, funding, params, features):
    momentum_lookback = params["momentum_lookback"]
    momentum_z_threshold = params["momentum_z_threshold"]
    funding_extreme_threshold = params["funding_extreme_threshold"]
    
    # Fixed windows (hours)
    estimation_window = 720      # 30 days for momentum z-score estimation
    funding_percentile_window = 720  # 30 days for funding percentile
    
    # Output DataFrame with same index/columns as prices
    target = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    
    for col in prices.columns:
        price = prices[col]
        
        # 1-period log returns
        ret_1h = np.log(price / price.shift(1))
        
        # Rolling mean/std of 1h returns for z-score estimation
        roll_mean = ret_1h.rolling(window=estimation_window, min_periods=estimation_window//4).mean()
        roll_std = ret_1h.rolling(window=estimation_window, min_periods=estimation_window//4).std()
        
        # Momentum return over lookback period
        mom_ret = np.log(price / price.shift(momentum_lookback))
        
        # Expected return and std over lookback
        expected_mom = roll_mean * momentum_lookback
        std_mom = roll_std * np.sqrt(momentum_lookback)
        
        # Momentum z-score
        momentum_z = (mom_ret - expected_mom) / (std_mom + 1e-12)
        
        # Funding percentile (rolling rank)
        if funding is not None and col in funding.columns:
            fund = funding[col]
            funding_pct = fund.rolling(window=funding_percentile_window, min_periods=funding_percentile_window//4).rank(pct=True)
        else:
            funding_pct = pd.Series(0.5, index=prices.index)  # neutral if no funding data
        
        # Position sizing
        pos = pd.Series(0.0, index=prices.index)
        
        # Long: positive momentum, low funding percentile (shorts paying or low longs)
        long_mask = (momentum_z > momentum_z_threshold) & (funding_pct < (0.5 - funding_extreme_threshold))
        # Short: negative momentum, high funding percentile (crowded longs)
        short_mask = (momentum_z < -momentum_z_threshold) & (funding_pct > (0.5 + funding_extreme_threshold))
        
        # Scale by funding regime and momentum strength
        pos[long_mask] = (1 - funding_pct[long_mask]) * (momentum_z[long_mask] / momentum_z_threshold)
        pos[short_mask] = funding_pct[short_mask] * (momentum_z[short_mask] / momentum_z_threshold)
        
        # Cap individual position at 1.0
        pos = pos.clip(-1.0, 1.0)
        
        target[col] = pos
    
    # Cap gross exposure at 1x per row
    gross = target.abs().sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / gross, 1.0)
    target = target.mul(scale, axis=0)
    
    return target
