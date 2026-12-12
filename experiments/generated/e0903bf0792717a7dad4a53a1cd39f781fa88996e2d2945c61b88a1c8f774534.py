import numpy as np
import pandas as pd

PARAM_GRID = {"hold": [10, 20]}


def signal(prices, volumes, funding, params, features):
    H = int(params["hold"])
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    if n < 7:
        return out

    has = prices.notna().to_numpy()
    prev = np.vstack([np.zeros((1, has.shape[1]), dtype=bool), has[:-1]])
    added = has & ~prev
    added[:5, :] = False  # initial members of the panel are not additions

    idx = np.arange(n)[:, None]
    last_add = np.maximum.accumulate(np.where(added, idx, -1), axis=0)
    age = idx - last_add
    in_basket = has & (last_add >= 0) & (age <= H)

    dow = np.asarray(prices.index.dayofweek)
    new_week = np.r_[False, dow[1:] < dow[:-1]]

    invested = False
    for t in np.flatnonzero(new_week):
        if t < 5:
            continue
        member = has[t]
        basket = in_basket[t]
        longs = member & ~basket
        nb = int(basket.sum())
        nl = int(longs.sum())
        if nb > 0 and nl > 0:
            w = np.zeros(has.shape[1], dtype=float)
            w[basket] = -0.5 / nb
            w[longs] = 0.5 / nl
            out.iloc[t] = w
            invested = True
        else:
            if invested:
                out.iloc[t] = 0.0
                invested = False
    return out
