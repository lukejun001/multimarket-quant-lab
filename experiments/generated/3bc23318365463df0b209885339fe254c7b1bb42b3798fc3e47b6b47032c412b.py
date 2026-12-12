import pandas as pd
import numpy as np


PARAM_GRID = {
    "funding_threshold_pctile": [75, 90],
    "vol_lookback": [30, 60],
}


def signal(prices, volumes, funding, params, features):
    """
    ETH cash-and-carry conditioned on implied volatility regime.
    
    Long spot ETH, short ETH perp when:
    1. Funding rate > rolling percentile threshold
    2. ETH implied vol < rolling median of implied vol
    
    Returns target weights: +1 for spot, -1 for perp when conditions met, else 0.
    """
    # Initialize output with zeros (flat)
    out = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Identify spot and perp columns
    spot_col = None
    perp_col = None
    for col in prices.columns:
        if 'spot' in col.lower() or 'binance' in col.lower():
            spot_col = col
        elif 'perp' in col.lower() or 'hyperliquid' in col.lower():
            perp_col = col
    
    # Fallback: assume first is spot, second is perp
    if spot_col is None and len(prices.columns) >= 1:
        spot_col = prices.columns[0]
    if perp_col is None and len(prices.columns) >= 2:
        perp_col = prices.columns[1]
    elif perp_col is None and len(prices.columns) >= 1:
        perp_col = prices.columns[0]
    
    if spot_col is None or perp_col is None:
        return out
    
    # Get funding rate for perp (funding is positive = longs pay shorts)
    # We short perp when funding > 0, so we want funding rate for the perp instrument
    if funding is not None and perp_col in funding.columns:
        funding_series = funding[perp_col].copy()
    else:
        # No funding data available
        return out
    
    # Compute rolling percentile threshold for funding rate
    # Use expanding window with min_periods to avoid lookahead
    funding_threshold_pctile = params.get("funding_threshold_pctile", 75)
    vol_lookback = params.get("vol_lookback", 60)
    
    # Rolling percentile of funding rate (using expanding then rolling)
    # We compute the threshold as the historical percentile up to each point
    funding_threshold = funding_series.expanding(min_periods=vol_lookback).quantile(funding_threshold_pctile / 100.0)
    
    # Get ETH implied volatility from context
    eth_iv = None
    if features is not None and 'context' in features and features['context'] is not None:
        ctx = features['context']
        if 'eth_implied_vol' in ctx.columns:
            eth_iv = ctx['eth_implied_vol'].reindex(prices.index, method='ffill')
    
    # Fallback to realized volatility from spot prices
    if eth_iv is None or eth_iv.isna().all():
        spot_returns = prices[spot_col].pct_change()
        # 30-day realized vol (annualized)
        realized_vol = spot_returns.rolling(window=30, min_periods=10).std() * np.sqrt(252)
        eth_iv = realized_vol
    
    # Compute rolling median of implied/realized vol
    vol_median = eth_iv.rolling(window=vol_lookback, min_periods=vol_lookback//2).median()
    
    # Conditions for entering the trade
    # 1. Funding rate exceeds its rolling percentile threshold
    cond_funding = funding_series > funding_threshold
    
    # 2. Implied vol is below its rolling median (low vol regime)
    cond_vol = eth_iv < vol_median
    
    # Both conditions must be true
    enter = cond_funding & cond_vol
    
    # Set positions: long spot (+1), short perp (-1) when enter is True
    out.loc[enter, spot_col] = 1.0
    out.loc[enter, perp_col] = -1.0
    
    # Cap gross exposure at 1x per row (already satisfied as |1| + |-1| = 2, but each leg is 1x)
    # The contract says "capped at 1x gross per row" - this means sum of absolute weights <= 1
    # But cash-and-carry is a hedge: long 1 spot, short 1 perp = 2x gross
    # However, the contract says "target fractions of equity" and "capped at 1x gross per row"
    # For a market-neutral hedge, we should scale to 0.5 each to keep gross = 1
    # But typically cash-and-carry is expressed as 1x each leg. Let me re-read...
    # "Explicit targets are capped at 1x gross per row" - so sum(|weights|) <= 1
    # Therefore we need to scale: 0.5 long spot, -0.5 short perp
    
    # Scale to 1x gross
    gross = out.abs().sum(axis=1)
    scale = np.where(gross > 1, 1.0 / gross, 1.0)
    out = out.mul(scale, axis=0)
    
    return out
