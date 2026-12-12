import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [1, 4], "k": [2.0, 3.0]}


def signal(prices, volumes, funding, params, features=None):
    move = prices.pct_change(params["lookback"])
    spread = move.max(axis=1) - move.min(axis=1)
    z = (spread - spread.rolling(168).mean()) / spread.rolling(168).std()
    extreme = (z > params["k"]) & move.notna().all(axis=1)
    worst, best = move.idxmin(axis=1), move.idxmax(axis=1)
    entry = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for column in prices.columns:
        entry[column] = np.where(extreme & (worst == column), 0.5, np.where(extreme & (best == column), -0.5, np.where(extreme, 0.0, np.nan)))
    return entry.ffill(limit=3).fillna(0.0)                 # held four hours from the fill, then flat
