import numpy as np
import pandas as pd

PARAM_GRID = {"min_move_bps": [0, 10, 25]}

def _session(prices):
    t = prices.index.tz_convert("America/New_York")
    day = np.asarray(t.date)
    minute = np.asarray(t.hour * 60 + t.minute)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)     # yesterday's last regular-session price
    return day, minute, prev_close


def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    at_ten = prices.where(pd.Series(minute == 585, index=prices.index), axis=0).groupby(day).ffill()     # the 09:45 bar closes at 10:00
    first = at_ten / prev_close - 1.0
    side = np.sign(first).where(first.abs() > params["min_move_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series((minute == 900) | (minute == 915), index=prices.index)        # decided at 15:15, filled 15:30, flat by 16:00
    return side.where(hold, 0.0) / len(prices.columns)
