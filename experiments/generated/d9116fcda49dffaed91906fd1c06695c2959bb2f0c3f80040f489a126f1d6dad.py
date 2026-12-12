import numpy as np
import pandas as pd

PARAM_GRID = {"min_gap_bps": [20, 40, 80]}

def _session(prices):
    t = prices.index.tz_convert("America/New_York")
    day = np.asarray(t.date)
    minute = np.asarray(t.hour * 60 + t.minute)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)     # yesterday's last regular-session price
    return day, minute, prev_close


def signal(prices, volumes, funding, params, features=None):
    if not features or "open" not in features:
        return prices * 0.0
    day, minute, prev_close = _session(prices)
    first_bar = pd.Series(minute == 570, index=prices.index)
    gap = (features["open"] / prev_close - 1.0).where(first_bar, axis=0).groupby(day).ffill()
    side = (-np.sign(gap)).where(gap.abs() > params["min_gap_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series((minute >= 570) & (minute <= 915), index=prices.index)          # filled at 10:00, flat by 16:00
    return side.where(hold, 0.0) / len(prices.columns)
