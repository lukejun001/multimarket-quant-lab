import numpy as np
import pandas as pd

PARAM_GRID = {"min_move_bps": [0, 30, 60]}


def signal(prices, volumes, funding, params, features=None):
    day = np.asarray(prices.index.date)
    hour = np.asarray(prices.index.hour)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)
    first = (prices / prev_close - 1.0).where(pd.Series(hour == 0, index=prices.index), axis=0).groupby(day).ffill()
    side = np.sign(first).where(first.abs() > params["min_move_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series(hour == 21, index=prices.index)                                 # decided at 22:00, filled 23:00, flat at 24:00
    return side.where(hold, 0.0) / len(prices.columns)
