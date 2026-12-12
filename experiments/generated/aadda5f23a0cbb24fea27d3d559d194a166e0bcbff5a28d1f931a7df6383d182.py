import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [30, 60],
    "entry_z": [2.0, 2.5],
    "max_hold": [10, 20]
}

def signal(prices, volumes, funding, params, features):
    """
    Cross-DEX statistical arbitrage on identical ETH/USDC pairs across 4 chains.
    Goes long cheaper venue / short expensive venue when log-price ratio z-score
    exceeds entry threshold, holds until mean reversion (z-score crosses 0) or
    max holding period. Each pair trade is dollar-neutral with fixed 1/6 gross
    allocation per pair (6 unique pairs), so portfolio gross never exceeds 1x.
    """
    n = len(prices.columns)
    if n < 2:
        return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    n_pairs = len(pairs)

    lookback = params["lookback"]
    entry_z = params["entry_z"]
    max_hold = params["max_hold"]
    exit_z = 0.0  # mean reversion target

    # Log prices and pairwise log ratios
    log_prices = np.log(prices.values)  # (T, n), NaN where prices are NaN
    T = len(prices)

    # Rolling z-scores for each pair (trailing window, no lookahead)
    z_scores = np.full((T, n_pairs), np.nan)
    min_periods = max(lookback // 2, 2)
    for p_idx, (i, j) in enumerate(pairs):
        ratio = log_prices[:, i] - log_prices[:, j]
        ratio_series = pd.Series(ratio, index=prices.index)
        roll_mean = ratio_series.rolling(lookback, min_periods=min_periods).mean()
        roll_std = ratio_series.rolling(lookback, min_periods=min_periods).std()
        z = (ratio_series - roll_mean) / roll_std.replace(0, np.nan)
        z_scores[:, p_idx] = z.values

    # State variables
    positions = np.zeros(n_pairs, dtype=int)   # 0 flat, 1 long i/short j, -1 short i/long j
    days_held = np.zeros(n_pairs, dtype=int)
    ideal_weights = np.zeros((T, n))

    pair_gross = 1.0 / n_pairs
    leg_weight = 0.5 * pair_gross

    for t in range(T):
        exited_this_bar = np.zeros(n_pairs, dtype=bool)

        # Exit logic: mean reversion or max hold
        for p_idx in range(n_pairs):
            if positions[p_idx] != 0:
                days_held[p_idx] += 1
                z = z_scores[t, p_idx]
                if np.isfinite(z):
                    if positions[p_idx] == 1 and z >= -exit_z:
                        positions[p_idx] = 0
                        days_held[p_idx] = 0
                        exited_this_bar[p_idx] = True
                    elif positions[p_idx] == -1 and z <= exit_z:
                        positions[p_idx] = 0
                        days_held[p_idx] = 0
                        exited_this_bar[p_idx] = True
                    elif days_held[p_idx] >= max_hold:
                        positions[p_idx] = 0
                        days_held[p_idx] = 0
                        exited_this_bar[p_idx] = True

        # Entry logic: only if flat and didn't just exit
        for p_idx in range(n_pairs):
            if positions[p_idx] == 0 and not exited_this_bar[p_idx]:
                z = z_scores[t, p_idx]
                if np.isfinite(z):
                    if z > entry_z:
                        positions[p_idx] = -1   # short expensive i, long cheap j
                        days_held[p_idx] = 1
                    elif z < -entry_z:
                        positions[p_idx] = 1    # long cheap i, short expensive j
                        days_held[p_idx] = 1

        # Compute ideal target weights for this bar
        w = np.zeros(n)
        for p_idx, (i, j) in enumerate(pairs):
            if positions[p_idx] == 1:
                w[i] += leg_weight
                w[j] -= leg_weight
            elif positions[p_idx] == -1:
                w[i] -= leg_weight
                w[j] += leg_weight
        ideal_weights[t] = w

    # Output explicit weights only when target changes; NaN holds position
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    prev_ideal = np.zeros(n)
    for t in range(T):
        curr_ideal = ideal_weights[t]
        if not np.allclose(curr_ideal, prev_ideal, atol=1e-12):
            out.iloc[t] = curr_ideal
            prev_ideal = curr_ideal

    return out