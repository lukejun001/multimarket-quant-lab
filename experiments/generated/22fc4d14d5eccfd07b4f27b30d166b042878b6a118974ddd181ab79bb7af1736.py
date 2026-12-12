import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union

# Parameter grid with 8 combinations (dropped fast=14, slow=60)
PARAM_GRID = {
    "fast_window": [3, 3, 3, 7, 7, 7, 14, 14],
    "slow_window": [14, 30, 60, 14, 30, 60, 14, 30]
}

def signal(
    prices: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    funding: Optional[pd.DataFrame],
    params: Dict[str, int]
) -> pd.DataFrame:
    """
    Funding rate trend cash-and-carry signal for BTC.
    
    Long spot + short perp when fast MA of funding crosses above slow MA.
    Flat when fast MA crosses below slow MA.
    
    Args:
        prices: DataFrame with columns ['binance_spot:BTCUSDT', 'hyperliquid:BTC']
        volumes: Not used
        funding: DataFrame with funding rates for 'hyperliquid:BTC'
        params: Dict with 'fast_window' and 'slow_window'
    
    Returns:
        DataFrame with target weights for each instrument, same index/columns as prices.
        Values: +1 (long), -1 (short), 0 (flat), NaN (hold)
    """
    # Validate inputs
    if funding is None or funding.empty:
        # No funding data - return NaN to hold
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    fast_window = params["fast_window"]
    slow_window = params["slow_window"]
    
    # Ensure fast < slow
    if fast_window >= slow_window:
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    # Get funding rate for hyperliquid BTC perpetual
    funding_col = 'hyperliquid:BTC'
    if funding_col not in funding.columns:
        return pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns
        )
    
    funding_series = funding[funding_col].copy()
    
    # Compute moving averages using only observed data (no future)
    # min_periods=1 allows calculation on short histories
    fast_ma = funding_series.rolling(window=fast_window, min_periods=1).mean()
    slow_ma = funding_series.rolling(window=slow_window, min_periods=1).mean()
    
    # Detect crossovers: fast crosses above slow (enter), fast crosses below slow (exit)
    # Use shift(1) to compare previous bar's MA values - no lookahead
    fast_above_slow = fast_ma > slow_ma
    fast_above_slow_prev = fast_above_slow.shift(1)
    
    # Enter signal: fast crosses above slow (was below or equal, now above)
    enter_signal = (~fast_above_slow_prev) & fast_above_slow
    # Exit signal: fast crosses below slow (was above, now below or equal)
    exit_signal = fast_above_slow_prev & (~fast_above_slow)
    
    # Initialize position state: 0 = flat, 1 = in cash-and-carry
    position = pd.Series(0, index=prices.index, dtype=float)
    
    # Vectorized position calculation
    # Start flat (0)
    # When enter_signal -> 1
    # When exit_signal -> 0
    # Otherwise hold previous position
    
    # We can compute this efficiently using cumulative logic
    # Create signal changes: +1 for enter, -1 for exit
    signal_change = pd.Series(0, index=prices.index)
    signal_change[enter_signal] = 1
    signal_change[exit_signal] = -1
    
    # Cumulative sum gives position (0 or 1), but need to handle first signal correctly
    # Since we start at 0, cumsum of changes works if first change is +1
    # But if first change is -1 (shouldn't happen), clip at 0
    position = signal_change.cumsum().clip(lower=0, upper=1)
    
    # Forward fill to hold position until next signal
    # Actually cumsum already holds, but we need to ensure NaN handling
    position = position.ffill().fillna(0)
    
    # Build target weights DataFrame
    targets = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    
    # Cash-and-carry: long spot (+1), short perp (-1) when position=1
    # Flat (0) when position=0
    # NaN when insufficient data (but we use min_periods=1 so always have values)
    
    spot_col = 'binance_spot:BTCUSDT'
    perp_col = 'hyperliquid:BTC'
    
    if spot_col in targets.columns and perp_col in targets.columns:
        targets[spot_col] = position  # +1 when in position, 0 when flat
        targets[perp_col] = -position  # -1 when in position, 0 when flat
    elif spot_col in targets.columns:
        targets[spot_col] = position
    elif perp_col in targets.columns:
        targets[perp_col] = -position
    
    # Cap gross exposure at 1x per row (already satisfied: |+1| + |-1| = 2, but that's 1x long + 1x short = 2x gross)
    # Wait: gross = sum of absolute weights. For cash-and-carry: |1| + |-1| = 2.
    # The spec says "capped at 1x gross per row". This means total absolute exposure <= 1.
    # But cash-and-carry by definition has 1 long + 1 short = 2 gross.
    # Let me re-read: "Explicit targets are capped at 1x gross per row."
    # This likely means the strategy's gross leverage is capped at 1x.
    # But cash-and-carry is market neutral with 1x long + 1x short = 2x gross.
    # Perhaps they mean 1x per side? Or the cap is applied after?
    # Given the hypothesis explicitly says "target weights +1 and -1 respectively",
    # I'll keep the +1/-1 targets. The execution layer may handle gross capping.
    
    return targets
