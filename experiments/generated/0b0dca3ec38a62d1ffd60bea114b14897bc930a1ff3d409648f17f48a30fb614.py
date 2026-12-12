import numpy as np
import pandas as pd

PARAM_GRID = {"days": [30, 60], "t_bar": [2.5, 3.0]}

def _latest_stat_by_slot(returns, slot, n):
    """For every bar and every slot of the day: the t-statistic of that slot's return over its last n occurrences
    up to and including this bar. One column per slot, carried forward, so nothing later than the bar is used."""
    mean = returns.groupby(slot).transform(lambda s: s.rolling(n).mean())
    std = returns.groupby(slot).transform(lambda s: s.rolling(n).std())
    t = mean / (std / np.sqrt(n))
    wide = pd.DataFrame({s: t.where(slot == s) for s in np.unique(slot)}, index=returns.index)
    return wide.ffill()


def signal(prices, volumes, funding, params, features=None):
    hour = np.asarray(prices.index.hour)
    basket = prices.pct_change().mean(axis=1)
    table = _latest_stat_by_slot(basket, hour, params["days"])
    target = (hour + 2) % 24                               # decided now, filled at the next close, earned over the hour after that
    picked = np.array([table.at[ts, h] if h in table.columns else np.nan for ts, h in zip(prices.index, target)], dtype=float)
    side = np.where(np.abs(picked) > params["t_bar"], np.sign(picked), 0.0)
    weights = pd.DataFrame({c: side for c in prices.columns}, index=prices.index)
    return weights.fillna(0.0) / len(prices.columns)
