import numpy as np
import pandas as pd

PARAM_GRID = {"k": [0.5, 1.0]}

def _session(prices):
    t = prices.index.tz_convert("America/New_York")
    day = np.asarray(t.date)
    minute = np.asarray(t.hour * 60 + t.minute)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)     # yesterday's last regular-session price
    return day, minute, prev_close


def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    stock = next(c for c in prices.columns if c.endswith("SPY"))
    bond = next(c for c in prices.columns if c.endswith("TLT"))
    closes = prices.groupby(day).last()
    daily_vol = closes.pct_change().rolling(20).std().shift(1).reindex(day).set_axis(prices.index)       # known before today opens
    morning = (prices / prev_close - 1.0).where(pd.Series(minute == 660, index=prices.index), axis=0)     # the 11:00 bar closes at noon
    risk_off = (morning[stock] < -params["k"] * daily_vol[stock]) & (morning[bond] > 0)
    risk_on = (morning[stock] > params["k"] * daily_vol[stock]) & (morning[bond] < 0)
    side = pd.Series(np.where(risk_off, -1.0, np.where(risk_on, 1.0, np.nan)), index=prices.index)
    side = side.groupby(day).ffill(limit=2).fillna(0.0)                              # filled at 13:00, flat by 16:00
    hold = pd.Series((minute >= 660) & (minute <= 780), index=prices.index)
    side = side.where(hold, 0.0)
    return pd.DataFrame({stock: 0.5 * side, bond: -0.5 * side}, index=prices.index)[list(prices.columns)]
