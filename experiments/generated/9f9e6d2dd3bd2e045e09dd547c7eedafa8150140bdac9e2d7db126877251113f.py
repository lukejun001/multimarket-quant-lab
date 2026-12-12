import pandas as pd
import numpy as np

PARAM_GRID = {
    "entry_pctile": [75, 85],
    "exit_pctile": [40, 60],
    "vol_lookback": [30, 60],
}

def signal(prices, volumes, funding, params):
    """
    Cash-and-carry strategy based on funding rate percentile rank with volatility scaling.
    
    Long binance_spot:BTCUSDT (+1) and short hyperliquid:BTC (-1) when Hyperliquid BTC
    perpetual funding rate percentile rank (60-day lookback) exceeds entry_pctile.
    Flatten when percentile rank falls below exit_pctile.
    Position size scaled by inverse of funding rate rolling volatility (vol_lookback days)
    with expanding minimum normalization so max scale = 1.0.
    Gross exposure capped at 1x per row.
    """
    entry_pctile = params["entry_pctile"]
    exit_pctile = params["exit_pctile"]
    vol_lookback = params["vol_lookback"]
    pctile_lookback = 60  # fixed

    spot_col = "binance_spot:BTCUSDT"
    perp_col = "hyperliquid:BTC"

    # If funding panel missing or perp column missing, return zero weights
    if funding is None or perp_col not in funding.columns:
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    funding_series = funding[perp_col]

    # Rolling percentile rank of current funding rate within 60-day window (expanding warmup)
    def _pctile_rank_last(window):
        current = window.iloc[-1]
        if pd.isna(current):
            return np.nan
        return (window <= current).mean() * 100

    pctile_rank = funding_series.rolling(
        window=pctile_lookback, min_periods=1
    ).apply(_pctile_rank_last, raw=False)

    # Rolling funding rate volatility (std) with expanding warmup, population std (ddof=0)
    funding_vol = funding_series.rolling(
        window=vol_lookback, min_periods=1
    ).std(ddof=0)

    # Expanding minimum of funding_vol for normalization constant k
    k = funding_vol.expanding().min()

    # Scale = min(1.0, k / (funding_vol + eps))
    scale = np.minimum(1.0, k / (funding_vol + 1e-6))
    scale = scale.fillna(0.0)  # first bar where vol=0 -> scale=0

    # Convert to numpy for fast state iteration
    pctile_vals = pctile_rank.values
    scale_vals = scale.values
    n = len(pctile_vals)

    target_spot = np.zeros(n)
    target_perp = np.zeros(n)
    pos = 0  # 0 = flat, 1 = long spot / short perp

    for i in range(n):
        pct = pctile_vals[i]
        sc = scale_vals[i]

        if pos == 0:
            if not np.isnan(pct) and pct > entry_pctile:
                pos = 1
        elif pos == 1:
            if not np.isnan(pct) and pct < exit_pctile:
                pos = 0

        w_spot = pos * sc
        w_perp = -pos * sc

        # Cap gross exposure at 1x per row
        gross = abs(w_spot) + abs(w_perp)
        if gross > 1.0:
            factor = 1.0 / gross
            w_spot *= factor
            w_perp *= factor

        target_spot[i] = w_spot
        target_perp[i] = w_perp

    out = pd.DataFrame({
        spot_col: target_spot,
        perp_col: target_perp
    }, index=prices.index)

    # Ensure column order matches prices
    out = out[prices.columns]
    return out
