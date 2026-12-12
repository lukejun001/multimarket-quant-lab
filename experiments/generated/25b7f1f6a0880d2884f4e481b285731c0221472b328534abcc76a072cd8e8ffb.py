import numpy as np
import pandas as pd

PARAM_GRID = {
    "funding_lookback": [30, 60],
    "funding_pct_threshold": [80, 90],
    "iv_lookback": [60],
    "iv_pct_threshold": [65, 75]
}

def _rolling_percentile_excl_current(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Percentile of current value in the previous `window` observations (excludes current)."""
    if min_periods is None:
        min_periods = window // 2
    result = pd.Series(np.nan, index=series.index)
    vals = series.to_numpy(dtype=float)
    for i in range(window, len(vals)):
        window_vals = vals[i - window:i]
        window_vals = window_vals[~np.isnan(window_vals)]
        if len(window_vals) >= min_periods:
            curr = vals[i]
            if not np.isnan(curr):
                result.iloc[i] = (curr > window_vals).mean() * 100.0
    return result


def signal(prices: pd.DataFrame, volumes: pd.DataFrame | None, funding: pd.DataFrame | None,
           params: dict, features: dict | None) -> pd.DataFrame:
    # Default: hold (NaN everywhere)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    # Require funding and BTC implied vol
    if funding is None:
        return out
    if features is None or "context" not in features or features["context"] is None:
        return out
    context = features["context"]
    if "btc_implied_vol" not in context.columns:
        return out

    # Align funding to price index; mask funding where price is NaN (delisted)
    funding = funding.reindex(prices.index)
    valid_price = prices.notna()
    funding_valid = funding.where(valid_price)

    # BTC implied vol (context already lagged to publication)
    btc_iv = context["btc_implied_vol"].reindex(prices.index)

    # Parameters
    funding_lookback = params["funding_lookback"]
    funding_pct_threshold = params["funding_pct_threshold"]
    iv_lookback = params["iv_lookback"]
    iv_pct_threshold = params["iv_pct_threshold"]

    # Daily cross-sectional funding spread (max - min) among instruments with prices
    valid_count = funding_valid.notna().sum(axis=1)
    spread = funding_valid.max(axis=1) - funding_valid.min(axis=1)
    spread = spread.where(valid_count >= 2)

    # Percentile of today's spread/IV in the trailing window (excludes today)
    spread_pct = _rolling_percentile_excl_current(spread, funding_lookback)
    iv_pct = _rolling_percentile_excl_current(btc_iv, iv_lookback)

    # Signal fires when funding spread is extreme AND IV regime is defined
    signal_condition = (spread_pct > funding_pct_threshold) & iv_pct.notna() & (valid_count >= 2)

    # Precompute the target weights for each signal day (top/bottom 1 by funding)
    signal_weights: dict[pd.Timestamp, dict[str, float]] = {}

    for t_idx in np.flatnonzero(signal_condition.to_numpy()):
        t = prices.index[t_idx]
        price_row = prices.iloc[t_idx].dropna()
        fund_row = funding_valid.iloc[t_idx].dropna()

        # Only instruments with both price and funding
        common = price_row.index.intersection(fund_row.index)
        if len(common) < 2:
            continue
        fund_row = fund_row.loc[common]

        # Rank funding descending (1 = highest funding)
        ranked = fund_row.rank(ascending=False, method="first")
        top_inst = ranked.idxmin()    # highest funding (crowded longs)
        bottom_inst = ranked.idxmax() # lowest funding (crowded shorts)

        # IV regime: high IV -> mean reversion; low IV -> momentum
        high_iv = iv_pct.iloc[t_idx] > iv_pct_threshold

        if high_iv:
            # Mean reversion: short crowded longs, long crowded shorts
            weights = {top_inst: -0.5, bottom_inst: 0.5}
        else:
            # Momentum: follow the funding trend
            weights = {top_inst: 0.5, bottom_inst: -0.5}

        signal_weights[t] = weights

    # Build daily target portfolio
    # On day t: apply today's signal (opens at t+1 close) and close yesterday's signal positions not re-opened today
    for t_idx in range(len(prices.index)):
        t = prices.index[t_idx]
        row_weights: dict[str, float] = {}

        # Today's signal -> new positions
        if t in signal_weights:
            row_weights.update(signal_weights[t])

        # Yesterday's signal -> close any legs not re-opened today
        if t_idx > 0:
            t_prev = prices.index[t_idx - 1]
            if t_prev in signal_weights:
                for inst, w in signal_weights[t_prev].items():
                    if inst not in row_weights:
                        row_weights[inst] = 0.0

        # Write to output
        for inst, w in row_weights.items():
            if inst in out.columns:
                out.iloc[t_idx, out.columns.get_loc(inst)] = w

    return out