import pandas as pd
import numpy as np

PARAM_GRID = {
    "lookback_high": [20, 50],
    "volume_mult": [1.0, 1.5, 2.0],
    "atr_window": [14],
    "target_vol": [0.10],
    "allow_short": [False]
}

def signal(prices, volumes, funding, params):
    """
    Volatility-Adjusted Volume Breakout signal.
    
    Parameters
    ----------
    prices : pd.DataFrame
        Close prices, index=UTC timestamps, columns=instruments.
    volumes : pd.DataFrame or None
        Volume in units, same index/columns as prices.
    funding : pd.DataFrame or None
        Funding rates (not used).
    params : dict
        Parameters with keys: lookback_high, volume_mult, atr_window, target_vol, allow_short.
    
    Returns
    -------
    pd.DataFrame
        Target portfolio weights (fraction of equity), same index/columns as prices.
        NaN means hold current position, 0 means cash, positive means long.
    """
    lookback_high = params["lookback_high"]
    volume_mult = params["volume_mult"]
    atr_window = params["atr_window"]
    target_vol = params["target_vol"]
    allow_short = params["allow_short"]
    
    # Result initialized to NaN (hold)
    result = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    
    # If no volume data, cannot compute volume condition -> return all NaN
    if volumes is None:
        return result
    
    for col in prices.columns:
        price = prices[col]
        volume = volumes[col]
        
        # Minimum periods needed for all indicators
        min_periods = max(lookback_high, 50, atr_window)
        if price.dropna().shape[0] < min_periods:
            continue
        
        # Donchian channel on close prices (proxy for high/low)
        donchian_high = price.rolling(window=lookback_high, min_periods=lookback_high).max()
        donchian_low = price.rolling(window=lookback_high, min_periods=lookback_high).min()
        
        # 50-day average volume
        vol_ma50 = volume.rolling(window=50, min_periods=50).mean()
        
        # ATR approximation using close prices only: TR = |close - close_prev|
        tr = price.diff().abs()
        atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
        atr_pct = atr / price  # ATR as fraction of price
        
        # Position size (volatility targeting) using previous bar's ATR
        # Annualized vol estimate = atr_pct * sqrt(252)
        pos_size = target_vol / (atr_pct * np.sqrt(252))
        pos_size = pos_size.clip(upper=1.0)  # cap at 1.0x gross per asset
        
        # Shift indicators by 1 to avoid lookahead (use data up to previous bar)
        donchian_high_prev = donchian_high.shift(1)
        donchian_low_prev = donchian_low.shift(1)
        vol_ma50_prev = vol_ma50.shift(1)
        pos_size_prev = pos_size.shift(1)
        
        # Entry and exit conditions evaluated on current bar's close/volume
        entry_cond = (price > donchian_high_prev) & (volume > volume_mult * vol_ma50_prev)
        exit_cond = price < donchian_low_prev
        
        # Build position series (path-dependent but deterministic)
        position = pd.Series(0.0, index=price.index)
        current_pos = 0.0
        
        for i in range(len(price)):
            # If any required indicator is NaN, output NaN (hold)
            if (pd.isna(donchian_high_prev.iloc[i]) or pd.isna(donchian_low_prev.iloc[i])
                    or pd.isna(vol_ma50_prev.iloc[i]) or pd.isna(pos_size_prev.iloc[i])):
                position.iloc[i] = np.nan
                continue
            
            entry = bool(entry_cond.iloc[i])
            exit_signal = bool(exit_cond.iloc[i])
            
            if current_pos == 0:
                if entry:
                    current_pos = pos_size_prev.iloc[i]
            elif current_pos > 0:
                if exit_signal:
                    current_pos = 0.0
                else:
                    # Rebalance to current volatility target
                    current_pos = pos_size_prev.iloc[i]
            
            position.iloc[i] = current_pos
        
        result[col] = position
    
    # Cap gross exposure at 1.0x per row (only scale explicit targets, leave NaN)
    gross = result.abs().sum(axis=1, skipna=True)
    scale = np.minimum(1.0 / gross.replace(0, np.inf), 1.0)
    result = result.mul(scale, axis=0)
    
    return result