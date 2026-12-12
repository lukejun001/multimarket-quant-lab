import pandas as pd
import numpy as np

PARAM_GRID = {}

def signal(prices, volumes, funding, params, features):
    # Initialize signal with 0 (cash)
    sig = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    if features is None or 'calendar' not in features:
        return sig
    
    cal = features['calendar']
    
    # Check required columns exist
    required = ['trading_days_to_fomc', 'fomc_day', 'fomc_statement_out', 'session_last_bar']
    if not all(c in cal.columns for c in required):
        return sig
    
    # Align calendar to prices index (should already be aligned)
    cal = cal.reindex(prices.index)
    
    # Entry: last bar of day before FOMC (trading_days_to_fomc == 1 and session_last_bar == 1)
    entry_mask = (cal['trading_days_to_fomc'] == 1) & (cal['session_last_bar'] == 1)
    sig.loc[entry_mask] = 1.0
    
    # On FOMC day: hold while statement not out, exit when statement out
    fomc_mask = (cal['fomc_day'] == 1)
    statement_out = (cal['fomc_statement_out'] == 1)
    
    # On FOMC day, signal = 1 where statement not out, 0 where statement out
    sig.loc[fomc_mask & ~statement_out] = 1.0
    sig.loc[fomc_mask & statement_out] = 0.0
    
    # Ensure no NaN (fill with 0)
    sig = sig.fillna(0.0)
    
    # Cap at 1x gross per row (sum of absolute weights <= 1)
    gross = sig.abs().sum(axis=1)
    if (gross > 1).any():
        sig = sig.div(gross.replace(0, 1), axis=0)
    
    return sig
