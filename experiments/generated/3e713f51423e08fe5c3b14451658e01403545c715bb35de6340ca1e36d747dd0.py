import pandas as pd
import numpy as np
from typing import Optional, Dict, Any


def signal(
    prices: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    funding: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> pd.DataFrame:
    """
    Volume-Weighted Moving Average (VWMA) Crossover Strategy.
    
    Computes VWMA = sum(price * volume) / sum(volume) over lookback windows.
    Long when fast VWMA crosses above slow VWMA, exit/short when fast crosses below.
    Long-only by default (allow_short=False).
    
    Parameters:
    - fast_window: int, fast VWMA window (default 20)
    - slow_window: int, slow VWMA window (default 50)
    - allow_short: bool, whether to allow short positions (default False)
    """
    # Extract parameters with defaults
    fast_window = params.get('fast_window', 20)
    slow_window = params.get('slow_window', 50)
    allow_short = params.get('allow_short', False)
    
    # Validate inputs
    if volumes is None:
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    # Ensure we have enough data
    min_periods = max(fast_window, slow_window)
    if len(prices) < min_periods:
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    # Align volumes to prices
    common_cols = prices.columns.intersection(volumes.columns)
    if len(common_cols) == 0:
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    prices_aligned = prices[common_cols]
    volumes_aligned = volumes[common_cols]
    
    # Compute VWMA for each window
    price_vol = prices_aligned * volumes_aligned
    
    # Fast VWMA
    fast_num = price_vol.rolling(window=fast_window, min_periods=fast_window).sum()
    fast_den = volumes_aligned.rolling(window=fast_window, min_periods=fast_window).sum()
    fast_vwma = fast_num / fast_den
    
    # Slow VWMA
    slow_num = price_vol.rolling(window=slow_window, min_periods=slow_window).sum()
    slow_den = volumes_aligned.rolling(window=slow_window, min_periods=slow_window).sum()
    slow_vwma = slow_num / slow_den
    
    # Previous bar values for crossover detection (no lookahead)
    fast_vwma_prev = fast_vwma.shift(1)
    slow_vwma_prev = slow_vwma.shift(1)
    
    # Initialize signal DataFrame with NaN (hold)
    signals = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    signals[common_cols] = np.nan
    
    # Long entry: fast crosses above slow
    long_entry = (fast_vwma > slow_vwma) & (fast_vwma_prev <= slow_vwma_prev)
    # Short/exit: fast crosses below slow
    short_exit = (fast_vwma < slow_vwma) & (fast_vwma_prev >= slow_vwma_prev)
    
    # Set entry/exit signals (1 for long, -1 for short, 0 for flat)
    # We'll use a state variable approach via forward fill
    raw_signal = pd.DataFrame(np.nan, index=prices.index, columns=common_cols)
    raw_signal[long_entry] = 1.0
    if allow_short:
        raw_signal[short_exit] = -1.0
    else:
        raw_signal[short_exit] = 0.0
    
    # Forward fill to maintain position
    position = raw_signal.ffill()
    
    # Before first signal, keep NaN (no position)
    for col in position.columns:
        first_valid = position[col].first_valid_index()
        if first_valid is not None:
            position.loc[:first_valid, col] = np.nan
            # The first_valid index should have the signal value
            position.loc[first_valid, col] = raw_signal.loc[first_valid, col]
    
    # Assign back to signals
    signals[common_cols] = position
    
    # Cap at 1x gross per row (values are already -1, 0, 1, or NaN)
    row_gross = signals.abs().sum(axis=1)
    if (row_gross > 1.0).any():
        signals = signals.div(row_gross.replace(0, np.nan), axis=0)
    
    # Reindex to match original prices columns
    result = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    result[common_cols] = signals[common_cols]
    
    return result


# Parameter grid for optimization (max 8 combinations)
PARAM_GRID = {
    'fast_window': [10, 20, 30],
    'slow_window': [50, 100],
    'allow_short': [False]
}
