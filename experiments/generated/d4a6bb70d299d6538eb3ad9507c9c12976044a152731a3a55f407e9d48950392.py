import numpy as np
import pandas as pd

PARAM_GRID = {
    "window": [30, 60, 90],
    "entry": [0.75, 1.25],
}

K = 0.5


def _find_col(cols, token):
    for c in cols:
        if token in str(c):
            return c
    return None


def _align(series, index):
    s = series.copy()
    if index.tz is not None and s.index.tz is None:
        s.index = s.index.tz_localize(index.tz)
    elif index.tz is None and s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    return s.reindex(index, method="ffill")


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    eth_col = _find_col(prices.columns, "ETH")
    btc_col = _find_col(prices.columns, "BTC")
    if eth_col is None or btc_col is None:
        return out

    if features is None:
        return out
    ctx = features.get("context")
    if not isinstance(ctx, pd.DataFrame):
        return out
    if "eth_implied_vol" not in ctx.columns or "btc_implied_vol" not in ctx.columns:
        return out

    window = int(params.get("window", 60))
    entry = float(params.get("entry", 1.0))

    eth_iv = pd.to_numeric(ctx["eth_implied_vol"], errors="coerce")
    btc_iv = pd.to_numeric(ctx["btc_implied_vol"], errors="coerce")
    spread = (eth_iv - btc_iv).dropna().sort_index()

    if len(spread) < window:
        return out

    roll_mean = spread.rolling(window, min_periods=window).mean()
    roll_std = spread.rolling(window, min_periods=window).std()
    z = (spread - roll_mean) / roll_std.where(roll_std > 0)

    z_hourly = _align(z, prices.index)

    long_eth = z_hourly < -entry
    short_eth = z_hourly > entry

    out.loc[long_eth, eth_col] = K
    out.loc[long_eth, btc_col] = -K
    out.loc[short_eth, eth_col] = -K
    out.loc[short_eth, btc_col] = K

    return out
