import numpy as np
import pandas as pd

PARAM_GRID = {"min_move_bps": [50, 100, 150]}

def _session(prices):
    t = prices.index.tz_convert("America/New_York")
    day = np.asarray(t.date)
    minute = np.asarray(t.hour * 60 + t.minute)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)     # yesterday's last regular-session price
    return day, minute, prev_close


def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    move = (prices / prev_close - 1.0).where(pd.Series(minute == 900, index=prices.index), axis=0)       # the day so far, at 15:15
    side = np.sign(move).where(move.abs() > params["min_move_bps"] / 1e4, 0.0)
    side = side.groupby(day).ffill(limit=1).fillna(0.0)                              # carried over the 15:15 bar, then dropped
    hold = pd.Series((minute == 900) | (minute == 915), index=prices.index)
    return side.where(hold, 0.0) / len(prices.columns)
