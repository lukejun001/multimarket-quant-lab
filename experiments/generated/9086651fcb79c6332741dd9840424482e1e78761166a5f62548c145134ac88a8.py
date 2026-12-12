import pandas as pd
import numpy as np

PARAM_GRID = {
    "lookback": [60, 120],
    "weighting": ["equal", "vol"]
}

def signal(prices, volumes, funding, params):
    """
    Risk-On/Risk-Off regime switch via SPY vs TLT relative momentum.
    
    Parameters:
    - lookback: 60 or 120 days for relative momentum calculation
    - weighting: 'equal' (1/3 each) or 'vol' (inverse volatility weighted)
    
    Returns DataFrame of target weights with same index/columns as prices.
    NaN means hold current position, 0 means cash, negative means short.
    Gross exposure capped at 1x. One-bar execution lag applied.
    """
    lookback = params.get("lookback", 60)
    weighting = params.get("weighting", "equal")
    
    # Identify asset columns (handle prefixes like 'yahoo:SPY')
    cols = prices.columns.tolist()
    spy_col = next((c for c in cols if "SPY" in c.upper()), None)
    tlt_col = next((c for c in cols if "TLT" in c.upper()), None)
    gld_col = next((c for c in cols if "GLD" in c.upper()), None)
    btc_col = next((c for c in cols if "BTC" in c.upper()), None)
    
    # If any required asset missing, return all NaN (hold)
    if any(c is None for c in [spy_col, tlt_col, gld_col, btc_col]):
        return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Daily returns for volatility calculation
    returns = prices.pct_change()
    
    # Lookback-period total returns for regime determination
    spy_mom = prices[spy_col] / prices[spy_col].shift(lookback) - 1
    tlt_mom = prices[tlt_col] / prices[tlt_col].shift(lookback) - 1
    
    # Regime: risk-on when SPY outperforms TLT
    risk_on = spy_mom > tlt_mom  # NaN where insufficient history
    
    # Initialize weights with NaN (hold)
    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Risk-off regime: 100% TLT
    risk_off_mask = (~risk_on) & risk_on.notna()
    weights.loc[risk_off_mask, tlt_col] = 1.0
    
    # Risk-on regime: allocate to SPY, GLD, BTCUSDT
    risk_on_mask = risk_on & risk_on.notna()
    if risk_on_mask.any():
        if weighting == "equal":
            weights.loc[risk_on_mask, [spy_col, gld_col, btc_col]] = 1.0 / 3.0
        else:  # volatility-weighted
            # Expanding window volatility with minimum 60 periods ("60-day volatility")
            vol_min_periods = 60
            spy_vol = returns[spy_col].expanding(min_periods=vol_min_periods).std()
            gld_vol = returns[gld_col].expanding(min_periods=vol_min_periods).std()
            btc_vol = returns[btc_col].expanding(min_periods=vol_min_periods).std()
            
            # Inverse volatility weights normalized to sum to 1
            inv_spy = 1.0 / spy_vol
            inv_gld = 1.0 / gld_vol
            inv_btc = 1.0 / btc_vol
            total_inv = inv_spy + inv_gld + inv_btc
            
            w_spy = inv_spy / total_inv
            w_gld = inv_gld / total_inv
            w_btc = inv_btc / total_inv
            
            # Assign only where risk-on and all vol weights are valid
            assign_mask = risk_on_mask & w_spy.notna() & w_gld.notna() & w_btc.notna()
            weights.loc[assign_mask, spy_col] = w_spy[assign_mask]
            weights.loc[assign_mask, gld_col] = w_gld[assign_mask]
            weights.loc[assign_mask, btc_col] = w_btc[assign_mask]
            # Risk-on days with insufficient vol history remain NaN (hold)
    
    # One-bar execution lag (rebalance at next close)
    weights = weights.shift(1)
    
    # Cap gross exposure at 1x (long-only strategy, but safety check)
    gross = weights.abs().sum(axis=1, skipna=True)
    weights = weights.div(gross.clip(lower=1.0), axis=0)
    
    # Ensure column order matches input
    return weights[prices.columns]