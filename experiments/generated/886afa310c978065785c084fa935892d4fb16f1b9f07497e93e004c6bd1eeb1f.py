import numpy as np
import pandas as pd

PARAM_GRID = {
    "attention_measure": ["abs_return", "volume"],
    "attention_quantile": [0.9, 0.8],
    "overnight_quantile": [0.9, 0.8],
}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    if features is None or "calendar" not in features or "open" not in features:
        return out
    
    cal = features["calendar"]
    session_first = cal.get("session_first_bar")
    session_last = cal.get("session_last_bar")
    opens = features["open"]
    
    if session_first is None or session_last is None:
        return out
    
    # Identify first and last bar of each session
    first_bar_mask = (session_first == 1)
    last_bar_mask = (session_last == 1)
    
    if not first_bar_mask.any() or not last_bar_mask.any():
        return out
    
    first_bar_idx = first_bar_mask[first_bar_mask].index
    last_bar_idx = last_bar_mask[last_bar_mask].index
    
    n_days = min(len(first_bar_idx), len(last_bar_idx))
    if n_days < 3:
        return out
    
    first_bar_idx = first_bar_idx[:n_days]
    last_bar_idx = last_bar_idx[:n_days]
    
    for i in range(1, n_days):
        curr_first_idx = first_bar_idx[i]
        curr_last_idx = last_bar_idx[i]
        prev_last_idx = last_bar_idx[i-1]
        prev_first_idx = first_bar_idx[i-1]
        
        # Overnight return: current open / previous close - 1
        curr_open = opens.loc[curr_first_idx]
        prev_close = prices.loc[prev_last_idx]
        overnight_ret = (curr_open - prev_close) / prev_close
        overnight_ret = overnight_ret.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Attention from previous day
        if params["attention_measure"] == "abs_return":
            if i >= 2:
                prev_prev_last_idx = last_bar_idx[i-2]
                prev_prev_close = prices.loc[prev_prev_last_idx]
                attention = abs((prev_close - prev_prev_close) / prev_prev_close)
            else:
                attention = pd.Series(np.nan, index=prices.columns)
        else:  # volume
            if volumes is not None:
                day_bars = prices.loc[prev_first_idx:prev_last_idx].index
                if len(day_bars) > 0:
                    attention = volumes.loc[day_bars].sum()
                else:
                    attention = pd.Series(np.nan, index=prices.columns)
            else:
                attention = pd.Series(np.nan, index=prices.columns)
        
        attention = attention.replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(attention) < 10 or len(overnight_ret) < 10:
            continue
        
        # High attention stocks
        attn_thresh = attention.quantile(params["attention_quantile"])
        high_attn = attention[attention >= attn_thresh].index
        
        # Overnight return among high attention
        valid_overnight = overnight_ret[overnight_ret.index.isin(high_attn)].dropna()
        if len(valid_overnight) < 10:
            continue
        
        overnight_thresh = valid_overnight.quantile(params["overnight_quantile"])
        short_stocks = valid_overnight[valid_overnight >= overnight_thresh].index
        
        if len(short_stocks) == 0:
            continue
        
        weight = -1.0 / len(short_stocks)
        
        # Enter on first bar (signal set on first bar, executes at close of second bar)
        for stock in short_stocks:
            if stock in out.columns:
                out.loc[curr_first_idx, stock] = weight
        
        # Exit on second-to-last bar (signal set to 0, executes at close of last bar)
        day_bars = prices.loc[curr_first_idx:curr_last_idx].index
        if len(day_bars) >= 3:
            second_to_last_idx = day_bars[-2]
            for stock in short_stocks:
                if stock in out.columns:
                    out.loc[second_to_last_idx, stock] = 0.0
    
    return out
