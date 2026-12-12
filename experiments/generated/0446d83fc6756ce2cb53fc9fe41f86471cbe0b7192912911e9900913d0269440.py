import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [1, 3, 6, 12],
    "deadband": [0.0, 0.002],
}


def signal(prices, volumes, funding, params, features):
    cols = list(prices.columns)
    btc_col = next((c for c in cols if "btc" in c.lower()), None)
    eth_col = next((c for c in cols if "eth" in c.lower()), None)

    out = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    if btc_col is None or eth_col is None or btc_col == eth_col:
        return out

    lookback = int(params.get("lookback", 1))
    deadband = float(params.get("deadband", 0.0))

    btc = prices[btc_col].astype(float)
    btc_ret = btc.pct_change(lookback)

    s = np.where(
        btc_ret > deadband, 1.0,
        np.where(btc_ret < -deadband, -1.0, 0.0),
    )
    s = pd.Series(s, index=prices.index)

    out[eth_col] = 0.5 * s
    out[btc_col] = -0.5 * s

    return out
