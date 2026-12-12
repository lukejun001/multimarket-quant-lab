import numpy as np
import pandas as pd

PARAM_GRID = {
    "attention_measure": ["abs_return", "volume"],
    "attention_quantile": [0.7, 0.8],
    "overnight_quantile": [0.7, 0.8],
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
    
    # Get indices where session_first_bar == 1 and session_last_bar == 1
    first_bar_mask = (session_first == 1)
    last_bar_mask = (session_last == 1)
    
    first_bar_indices = first_bar_mask[first_bar_mask].index
    last_bar_indices = last_bar_mask[last_bar_mask].index
    
    if len(first_bar_indices) < 2 or len(last_bar_indices) < 2:
        return out
    
    # Build day mapping: each day has a first_bar and last_bar
    # Since data is hourly within session only, they should align 1:1
    n_days = min(len(first_bar_indices), len(last_bar_indices))
    first_bar_indices = first_bar_indices[:n_days]
    last_bar_indices = last_bar_indices[:n_days]
    
    # Need at least 2 days to have a "previous day"
    for day_idx in range(1, n_days):
        curr_first = first_bar_indices[day_idx]
        curr_last = last_bar_indices[day_idx]
        prev_last = last_bar_indices[day_idx - 1]
        prev_first = first_bar_indices[day_idx - 1]
        
        # Current day's open prices (first bar)
        curr_open = opens.loc[curr_first]
        # Previous day's close prices (last bar)
        prev_close = prices.loc[prev_last]
        
        # Overnight return: (open - prev_close) / prev_close
        overnight_ret = (curr_open - prev_close) / prev_close
        overnight_ret = overnight_ret.replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(overnight_ret) < 5:
            continue
        
        # Attention from previous day
        if params["attention_measure"] == "abs_return":
            # Previous day's absolute return: |(prev_close - prev_prev_close) / prev_prev_close|
            if day_idx >= 2:
                prev_prev_last = last_bar_indices[day_idx - 2]
                prev_prev_close = prices.loc[prev_prev_last]
                attention = abs((prev_close - prev_prev_close) / prev_prev_close)
            else:
                attention = pd.Series(np.nan, index=prices.columns)
        else:  # volume
            if volumes is not None:
                # Sum volume over previous day's bars
                day_bars = prices.loc[prev_first:prev_last].index
                if len(day_bars) > 0:
                    attention = volumes.loc[day_bars].sum()
                else:
                    attention = pd.Series(np.nan, index=prices.columns)
            else:
                attention = pd.Series(np.nan, index=prices.columns)
        
        attention = attention.replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(attention) < 5:
            continue
        
        # Intersect valid stocks
        common_stocks = overnight_ret.index.intersection(attention.index)
        if len(common_stocks) < 5:
            continue
        
        overnight_ret = overnight_ret.loc[common_stocks]
        attention = attention.loc[common_stocks]
        
        # High attention stocks (top quantile)
        attn_thresh = attention.quantile(params["attention_quantile"])
        high_attn_stocks = attention[attention >= attn_thresh].index
        
        if len(high_attn_stocks) < 3:
            continue
        
        # Among high attention, find largest overnight gainers (top quantile)
        high_attn_overnight = overnight_ret.loc[high_attn_stocks].dropna()
        if len(high_attn_overnight) < 3:
            continue
        
        overnight_thresh = high_attn_overnight.quantile(params["overnight_quantile"])
        short_stocks = high_attn_overnight[high_attn_overnight >= overnight_thresh].index
        
        if len(short_stocks) == 0:
            continue
        
        # Equal weight short
        weight = -1.0 / len(short_stocks)
        
        # ENTER: Signal on first bar (executes at close of second bar = 10:30-11:00)
        # This means we short after seeing the open, holding for rest of day
        for stock in short_stocks:
            if stock in out.columns:
                out.loc[curr_first, stock] = weight
        
        # EXIT: Signal 0 on second-to-last bar (executes at close of last bar = 15:30-16:00)
        # Get all bars for current day
        day_bars = prices.loc[curr_first:curr_last].index
        if len(day_bars) >= 3:
            # Second to last bar index
            exit_idx = day_bars[-2]
            for stock in short_stocks:
                if stock in out.columns:
                    out.loc[exit_idx, stock] = 0.0
    
    return out