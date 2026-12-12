import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

PARAM_GRID = {
    "lookback": [20, 60, 120, 250],
    "allow_short": [False, True]
}

def signal(
    prices: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    funding: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> pd.DataFrame:
    """
    Residual Momentum: Sector-Specific Trends Orthogonal to Market Factor
    
    Compute equal-weight portfolio of all 9 sector ETFs as market proxy.
    For each sector, calculate daily excess return over proxy (residual return).
    Apply time-series momentum on residual returns: if cumulative residual
    return over lookback window is positive, target long; otherwise flat
    (or short if allow_short=true). Weight active sectors equally and scale
    to 1x gross exposure.
    """
    lookback = params["lookback"]
    allow_short = params["allow_short"]
    
    # Ensure we have the expected columns in order
    expected_cols = ["yahoo:XLB", "yahoo:XLE", "yahoo:XLF", "yahoo:XLI",
                     "yahoo:XLK", "yahoo:XLP", "yahoo:XLU", "yahoo:XLV", "yahoo:XLY"]
    
    # Reindex to ensure correct column order (in case some are missing)
    prices = prices.reindex(columns=expected_cols)
    
    # Calculate daily returns for each sector
    returns = prices.pct_change()
    
    # Compute equal-weight market proxy return (expanding mean of available sectors each day)
    # This uses only observed data up to each day for prefix consistency
    proxy_returns = returns.mean(axis=1, skipna=True)
    
    # Calculate residual returns (excess over proxy)
    # For each sector: residual = sector_return - proxy_return
    residual_returns = returns.sub(proxy_returns, axis=0)
    
    # Calculate cumulative residual return over lookback window
    # Using rolling sum of residual returns (equivalent to log return approx for small returns)
    # We use min_periods=1 to work on short histories, but signal will be NaN until enough data
    cum_residual = residual_returns.rolling(window=lookback, min_periods=1).sum()
    
    # Generate raw signals: +1 if positive cumulative residual, -1 if negative (and allow_short), else 0
    raw_signal = pd.DataFrame(0, index=prices.index, columns=prices.columns, dtype=float)
    
    # Long signal where cumulative residual > 0
    long_mask = cum_residual > 0
    raw_signal[long_mask] = 1.0
    
    # Short signal where cumulative residual < 0 and allow_short is True
    if allow_short:
        short_mask = cum_residual < 0
        raw_signal[short_mask] = -1.0
    # If not allow_short, short_mask stays 0 (flat)
    
    # Count active positions per row (non-zero signals)
    active_count = (raw_signal != 0).sum(axis=1)
    
    # Equal weight active sectors, scale to 1x gross exposure
    # Gross exposure = sum of absolute weights = 1.0
    target_weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns, dtype=float)
    
    for idx in prices.index:
        n_active = active_count.loc[idx]
        if n_active > 0:
            weight_per_sector = 1.0 / n_active
            target_weights.loc[idx] = raw_signal.loc[idx] * weight_per_sector
        # else remains 0 (cash)
    
    # Where we have no price data (NaN), output NaN to hold current position
    # But only if the price is NaN for that specific instrument
    price_nan_mask = prices.isna()
    target_weights[price_nan_mask] = np.nan
    
    # Ensure output has exactly prices.index and prices.columns in same order
    target_weights = target_weights.reindex(index=prices.index, columns=prices.columns)
    
    return target_weights