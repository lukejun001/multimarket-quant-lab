import numpy as np
import pandas as pd

PARAM_GRID = {
    "regime_lookback": [30, 60],
    "momentum_lookback": [30, 60],
}

def signal(prices, volumes, funding, params, features):
    # Identify BTC and alt columns from the universe
    btc_col = None
    alt_cols = []
    for col in prices.columns:
        if 'BTC' in col.upper():
            btc_col = col
        else:
            alt_cols.append(col)
    
    if btc_col is None or len(alt_cols) == 0:
        return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    regime_lb = params["regime_lookback"]
    mom_lb = params["momentum_lookback"]
    max_lb = max(regime_lb, mom_lb)
    
    # Insufficient history
    if len(prices) <= max_lb:
        return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Regime: BTC return minus equal-weight alt return over regime_lookback
    # Positive = BTC season (dominance rising), Negative = alt season (dominance falling)
    btc_ret = prices[btc_col].pct_change(regime_lb)
    alt_rets = prices[alt_cols].pct_change(regime_lb)
    ew_alt_ret = alt_rets.mean(axis=1)
    regime_signal = btc_ret - ew_alt_ret
    
    # Cross-sectional momentum for alts over momentum_lookback
    mom = prices[alt_cols].pct_change(mom_lb)
    
    # Output: NaN = hold current position, explicit values = target weights
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Rebalance schedule: monthly (first trading day) OR regime sign change
    if features and "calendar" in features and features["calendar"] is not None:
        cal = features["calendar"]
        if "trading_day_of_month" in cal.columns:
            monthly_rebal = (cal["trading_day_of_month"] == 1).values
        else:
            monthly_rebal = np.zeros(len(prices), dtype=bool)
            monthly_rebal[0] = True
    else:
        months = prices.index.month.to_numpy()
        monthly_rebal = np.r_[True, months[1:] != months[:-1]]
    
    # Regime sign change (only when both current and previous are valid)
    regime_valid = regime_signal.notna().values
    regime_sign = np.sign(regime_signal.fillna(0).values)
    regime_change = np.r_[False,
        (regime_sign[1:] != regime_sign[:-1]) & regime_valid[1:] & regime_valid[:-1]]
    
    do_rebalance = monthly_rebal | regime_change
    
    # Process each rebalance day
    for t in np.flatnonzero(do_rebalance):
        # Skip if regime signal not yet available
        if np.isnan(regime_signal.iloc[t]):
            continue
        
        # Valid altcoins: have price and momentum on this bar
        mom_row = mom.iloc[t]
        valid_mask = mom_row.notna().values
        n_valid = valid_mask.sum()
        
        if n_valid < 2:
            continue
        
        valid_alts = np.array(alt_cols)[valid_mask]
        mom_vals = mom_row.values[valid_mask]
        
        # Rank momentum (rank 1 = highest momentum)
        ranks = pd.Series(mom_vals, index=valid_alts).rank(ascending=False, method='first')
        
        reg = regime_signal.iloc[t]
        
        if reg < 0:  # Alt season: long top momentum, short bottom momentum
            long_alt = ranks.idxmin()   # highest momentum
            short_alt = ranks.idxmax()  # lowest momentum
            
            # Equal weight long/short, gross leverage = 1
            out.iloc[t, out.columns.get_loc(long_alt)] = 0.5
            out.iloc[t, out.columns.get_loc(short_alt)] = -0.5
            # BTC flat
            out.iloc[t, out.columns.get_loc(btc_col)] = 0.0
            
        else:  # BTC season: flatten all positions
            for alt in valid_alts:
                out.iloc[t, out.columns.get_loc(alt)] = 0.0
            out.iloc[t, out.columns.get_loc(btc_col)] = 0.0
    
    return out