import numpy as np
import pandas as pd

PARAM_GRID = {"days": [20, 40], "t_bar": [2.5, 3.0]}

def _latest_stat_by_slot(returns, slot, n):
    """For every bar and every slot of the day: the t-statistic of that slot's return over its last n occurrences
    up to and including this bar. One column per slot, carried forward, so nothing later than the bar is used."""
    mean = returns.groupby(slot).transform(lambda s: s.rolling(n).mean())
    std = returns.groupby(slot).transform(lambda s: s.rolling(n).std())
    t = mean / (std / np.sqrt(n))
    wide = pd.DataFrame({s: t.where(slot == s) for s in np.unique(slot)}, index=returns.index)
    return wide.ffill()


def signal(prices, volumes, funding, params, features=None):
    t = prices.index.tz_convert("America/New_York")
    minute = np.asarray(t.hour * 60 + t.minute)
    target = minute + 30                                   # decided now, filled at the next close, earned over the bar after that
    out = {}
    for column in prices.columns:
        table = _latest_stat_by_slot(prices[column].pct_change(), minute, params["days"])
        picked = np.array([table.at[ts, slot] if slot in table.columns else np.nan for ts, slot in zip(prices.index, target)], dtype=float)
        usable = (target >= 600) & (target <= 945)          # not the opening half hour, and inside the session
        out[column] = np.where(usable & (np.abs(picked) > params["t_bar"]), np.sign(picked), 0.0)
    return pd.DataFrame(out, index=prices.index).fillna(0.0) / len(prices.columns)
