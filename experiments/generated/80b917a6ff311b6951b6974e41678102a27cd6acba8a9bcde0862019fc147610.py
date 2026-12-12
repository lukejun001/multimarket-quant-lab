import pandas as pd
import numpy as np

PARAM_GRID = {
    'min_window': [100, 150],
    'cost_threshold': [0.0005, 0.001],
    'vix_lookback_days': [126, 252],
}

def signal(prices, volumes, funding, params, features):
    required = ['SPY', 'QQQ', 'IWM', 'TLT', 'GLD']
    for col in required:
        if col not in prices.columns:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    equities = ['SPY', 'QQQ', 'IWM']
    leaders = ['TLT', 'GLD']
    
    returns = prices[required].pct_change()
    
    macro_ok = pd.Series(False, index=prices.index)
    if features is not None and 'context' in features and features['context'] is not None:
        context = features['context']
        needed = ['vix', 'yield_curve_10y_2y', 'dollar_index']
        if all(col in context.columns for col in needed):
            daily_vix = context['vix']
            daily_vix_median = daily_vix.rolling(
                window=params['vix_lookback_days'],
                min_periods=params['vix_lookback_days']
            ).median()
            daily_yield_curve = context['yield_curve_10y_2y']
            daily_dollar = context['dollar_index']
            daily_dollar_change = daily_dollar.diff()
            
            daily_cond = (daily_vix > daily_vix_median) & (daily_yield_curve > 0) & (daily_dollar_change < 0)
            macro_ok = daily_cond.reindex(prices.index, method='ffill').fillna(False)
    
    forecasts = pd.DataFrame(index=prices.index, columns=equities, dtype=float)
    
    for eq in equities:
        df = pd.DataFrame({
            'y': returns[eq],
            'TLT_lag': returns['TLT'].shift(1),
            'GLD_lag': returns['GLD'].shift(1)
        }).dropna()
        
        if len(df) < params['min_window'] + 1:
            continue
        
        valid_idx = df.index
        y_vals = df['y'].values
        X_vals = df[['TLT_lag', 'GLD_lag']].values
        
        for i in range(params['min_window'], len(df) - 1):
            X_fit = X_vals[:i+1]
            y_fit = y_vals[:i+1]
            X_fit_int = np.column_stack([np.ones(len(X_fit)), X_fit])
            try:
                coef = np.linalg.lstsq(X_fit_int, y_fit, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            
            X_next = X_vals[i+1]
            if np.isnan(X_next).any():
                continue
            X_next_int = np.concatenate([[1], X_next])
            forecast = np.dot(X_next_int, coef)
            forecasts.loc[valid_idx[i], eq] = forecast
    
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    forecast_times = forecasts.dropna(how='all').index
    for t in forecast_times:
        if not macro_ok.loc[t]:
            continue
        f = forecasts.loc[t, equities]
        active = f.abs() > params['cost_threshold']
        if not active.any():
            continue
        f_active = f[active]
        f_demeaned = f_active - f_active.mean()
        gross = f_demeaned.abs().sum()
        if gross > 0:
            w = f_demeaned / gross
            weights.loc[t, w.index] = w.values
    
    return weights