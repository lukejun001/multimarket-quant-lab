import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [60, 120],
    "threshold_pct": [90, 95],
    "n_sectors": [2, 3],
}

def signal(prices, volumes, funding, params, features):
    # Output: NaN everywhere (hold), explicit targets only on entry/exit bars
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    
    # Required data
    if features is None or "calendar" not in features or "open" not in features:
        return out
    cal = features["calendar"]
    opens = features["open"]
    
    # Need session_first_bar to identify day starts
    if "session_first_bar" not in cal.columns:
        return out
    
    # Align opens to prices index (should already be aligned)
    opens = opens.reindex(prices.index)
    
    # Identify first-bar indices (entry bars)
    first_bar_mask = cal["session_first_bar"].astype(bool).to_numpy()
    first_bar_idx = np.flatnonzero(first_bar_mask)
    if len(first_bar_idx) == 0:
        return out
    
    # Instruments: SPY + 9 sectors
    spy_col = "alpaca:SPY"
    sector_cols = [c for c in prices.columns if c != spy_col and c.startswith("alpaca:XL")]
    if spy_col not in prices.columns or len(sector_cols) != 9:
        return out
    all_cols = [spy_col] + sector_cols
    
    # Precompute daily cross-sectional std of relative overnight gaps
    # For each first bar, we need previous bar (prev day's last bar) close and current open
    daily_std = pd.Series(index=prices.index, dtype=float)
    daily_relative_gaps = {}  # store for entry days
    
    for d_idx in first_bar_idx:
        # Previous bar is previous day's last bar (since only session bars)
        prev_idx = d_idx - 1
        if prev_idx < 0:
            continue
        
        # Get opens for current first bar (9:30 open)
        open_now = opens.iloc[d_idx][all_cols].to_numpy(dtype=float)
        # Get closes for previous day's last bar (16:00 close)
        close_prev = prices.iloc[prev_idx][all_cols].to_numpy(dtype=float)
        
        if not (np.isfinite(open_now).all() and np.isfinite(close_prev).all()):
            continue
        
        # Overnight log returns
        overnight = np.log(open_now) - np.log(close_prev)
        spy_overnight = overnight[0]
        sector_overnight = overnight[1:]
        relative_gaps = sector_overnight - spy_overnight  # 9 values
        
        cross_std = np.nanstd(relative_gaps)
        daily_std.iloc[d_idx] = cross_std
        daily_relative_gaps[d_idx] = relative_gaps
    
    # Rolling threshold: 60-day (or param lookback) 90th percentile of cross_std
    # Use only past days (expanding up to current day)
    lookback = params["lookback"]
    threshold_pct = params["threshold_pct"]
    n_sectors = params["n_sectors"]
    
    # Compute rolling percentile on daily_std at first-bar indices
    # We need a series indexed by first_bar_idx with values
    std_series = daily_std.dropna()
    if len(std_series) < lookback + 1:
        return out
    
    # For each entry day, compute threshold from prior days
    for d_idx in first_bar_idx:
        if d_idx not in daily_relative_gaps:
            continue
        
        # Prior first-bar indices strictly before d_idx
        prior_idx = std_series.index[std_series.index < d_idx]
        if len(prior_idx) < lookback:
            continue
        
        # Use last `lookback` prior days
        recent_std = std_series.loc[prior_idx[-lookback:]]
        threshold = np.percentile(recent_std, threshold_pct)
        
        current_std = daily_std.iloc[d_idx]
        if current_std <= threshold:
            continue  # regime not extreme enough
        
        # --- Construct weights ---
        rel_gaps = daily_relative_gaps[d_idx]  # 9 sectors
        # Rank sectors: most negative (long) to most positive (short)
        ranked = np.argsort(rel_gaps)  # ascending
        long_idx = ranked[:n_sectors]
        short_idx = ranked[-n_sectors:]
        
        # Weights proportional to gap magnitude (absolute relative gap)
        long_gaps = rel_gaps[long_idx]
        short_gaps = rel_gaps[short_idx]
        
        # Long weight = -gap (since gap negative, -gap positive), normalized
        # Short weight = -gap (since gap positive, -gap negative), normalized
        # We want gross exposure = 1 across sectors, then SPY offsets
        long_weights = -long_gaps
        short_weights = -short_gaps
        
        # Normalize so sum of absolute sector weights = 1
        sector_weights = np.zeros(9)
        sector_weights[long_idx] = long_weights
        sector_weights[short_idx] = short_weights
        gross = np.nansum(np.abs(sector_weights))
        if gross == 0:
            continue
        sector_weights = sector_weights / gross
        
        # SPY weight for dollar neutrality (beta ~1 assumption)
        spy_weight = -np.nansum(sector_weights)
        
        # Full weight vector
        weights = np.zeros(len(all_cols))
        weights[0] = spy_weight
        weights[1:] = sector_weights
        
        # --- Entry: set on first bar (d_idx) ---
        # This trades at close of d_idx+1 (11:30)
        out.iloc[d_idx, :] = weights
        
        # --- Exit: set on bar d_idx + 6 (7th bar of day, ~14:30-15:30) ---
        # This trades at close of d_idx+7 (16:00)
        exit_idx = d_idx + 6
        if exit_idx < len(prices):
            # Verify it's same day (session_last_bar or minutes_to_close small)
            # But per spec, just use bar 6
            out.iloc[exit_idx, :] = 0.0  # flat
    
    return out.astype(float)