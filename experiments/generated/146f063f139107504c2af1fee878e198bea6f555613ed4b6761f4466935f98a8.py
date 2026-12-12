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
        # If no volume data, return NaN (hold current position)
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
    
    # Align volumes to prices (handle any missing columns)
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
    # VWMA = rolling_sum(price * volume) / rolling_sum(volume)
    price_vol = prices_aligned * volumes_aligned
    
    # Fast VWMA
    fast_num = price_vol.rolling(window=fast_window, min_periods=fast_window).sum()
    fast_den = volumes_aligned.rolling(window=fast_window, min_periods=fast_window).sum()
    fast_vwma = fast_num / fast_den
    
    # Slow VWMA
    slow_num = price_vol.rolling(window=slow_window, min_periods=slow_window).sum()
    slow_den = volumes_aligned.rolling(window=slow_window, min_periods=slow_window).sum()
    slow_vwma = slow_num / slow_den
    
    # Generate signals: 1 when fast > slow, -1 when fast < slow, 0/NaN otherwise
    # Use shift(1) to avoid lookahead - signal based on completed bars
    fast_vwma_prev = fast_vwma.shift(1)
    slow_vwma_prev = slow_vwma.shift(1)
    
    # Current bar comparison (no shift - this is the signal for next bar)
    # But we need to be careful: we compute signal based on current completed bar
    # for execution on next bar. The signal function returns target for current bar.
    # Since inputs are completed bars, we use current values.
    
    # Long signal: fast crosses above slow
    long_condition = (fast_vwma > slow_vwma) & (fast_vwma_prev <= slow_vwma_prev)
    # Short/exit signal: fast crosses below slow
    short_condition = (fast_vwma < slow_vwma) & (fast_vwma_prev >= slow_vwma_prev)
    
    # Initialize signal DataFrame with NaN (hold)
    signals = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    
    # Set long signals (1.0 = 100% long)
    signals[long_condition] = 1.0
    
    # Set short/exit signals
    if allow_short:
        signals[short_condition] = -1.0  # Short
    else:
        signals[short_condition] = 0.0   # Exit to cash
    
    # Forward fill to maintain positions between crossovers
    # But only forward fill from the first valid signal
    signals = signals.ffill()
    
    # Before first signal, keep as NaN (hold/no position)
    # Find first non-NaN per column and set prior to NaN
    for col in signals.columns:
        first_valid = signals[col].first_valid_index()
        if first_valid is not None:
            signals.loc[:first_valid, col] = np.nan
            # Set the first valid to the signal value (already set)
    
    # Cap at 1x gross per row (already satisfied as values are -1, 0, 1, or NaN)
    # But ensure no row exceeds 1.0 gross exposure
    row_sums = signals.abs().sum(axis=1)
    if (row_sums > 1.0).any():
        # Scale down proportionally (shouldn't happen with single asset per column)
        signals = signals.div(row_sums.replace(0, np.nan), axis=0)
    
    # Reindex to match original prices columns (in case some were missing from volumes)
    result = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    result[common_cols] = signals[common_cols]
    
    return result


# Parameter grid for optimization
PARAM_GRID = {
    'fast_window': [10, 20, 30],
    'slow_window': [50, 100, 150],
    'allow_short': [False]
}
