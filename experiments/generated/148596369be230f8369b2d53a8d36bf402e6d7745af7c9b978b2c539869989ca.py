import pandas as pd
import numpy as np
from typing import Dict, Optional

# Parameter grid with 6 combinations (3 fast x 2 slow) to stay within 8 max
PARAM_GRID = {
    "fast_window": [3, 7, 14],
    "slow_window": [14, 30]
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
    fast_above_slow_prev = fast_above_slow.shift(1).fillna(False)
    
    # Enter signal: fast crosses above slow (was below or equal, now above)
    enter_signal = (~fast_above_slow_prev) & fast_above_slow
    # Exit signal: fast crosses below slow (was above, now below or equal)
    exit_signal = fast_above_slow_prev & (~fast_above_slow)
    
    # Build position series: 1 = in cash-and-carry, 0 = flat
    # Initialize with NaN, set 1 on enter, 0 on exit, forward fill, then fill initial NaN with 0
    position = pd.Series(np.nan, index=prices.index)
    position[enter_signal] = 1.0
    position[exit_signal] = 0.0
    position = position.ffill().fillna(0.0)
    
    # Build target weights DataFrame with same index and columns as prices
    targets = pd.DataFrame(
        np.nan,
        index=prices.index,
        columns=prices.columns
    )
    
    spot_col = 'binance_spot:BTCUSDT'
    perp_col = 'hyperliquid:BTC'
    
    if spot_col in targets.columns:
        targets[spot_col] = position  # +1 when in position, 0 when flat
    if perp_col in targets.columns:
        targets[perp_col] = -position  # -1 when in position, 0 when flat
    
    return targets
