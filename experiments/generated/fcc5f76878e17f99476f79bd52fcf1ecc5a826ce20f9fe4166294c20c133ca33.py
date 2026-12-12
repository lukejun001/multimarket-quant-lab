import numpy as np
import pandas as pd

PARAM_GRID = {"copper_lookback": [5, 10], "entry_z": [1.0, 1.5]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)

    def _base(col):
        s = str(col).upper()
        for sep in ("=", ":", "-", "."):
            if sep in s:
                s = s.split(sep)[0]
        return s

    bases = {_base(c): c for c in prices.columns}

    def _find(key, exact=True):
        if exact and key in bases:
            return bases[key]
        for b, c in bases.items():
            if key in b:
                return c
        return None

    hg = _find("HG")
    es = _find("ES")
    nq = _find("NQ")
    zn = _find("ZN")
    if hg is None or es is None or nq is None or zn is None:
        return out

    lookback = int(params["copper_lookback"])
    entry_z = float(params["entry_z"])

    ret = prices[hg].astype(float).pct_change(lookback)
    expanding = ret.expanding(min_periods=250)
    sd = expanding.std()
    z = (ret - expanding.mean()) / sd.where(sd > 0)
    zv = z.to_numpy(dtype=float)

    px = prices.to_numpy(dtype=float)
    col_pos = {c: i for i, c in enumerate(prices.columns)}
    j_es, j_nq, j_zn = col_pos[es], col_pos[nq], col_pos[zn]

    long_row = np.zeros(px.shape[1], dtype=float)
    short_row = np.zeros(px.shape[1], dtype=float)
    long_row[j_es] = 1.0 / 3.0
    long_row[j_nq] = 1.0 / 3.0
    long_row[j_zn] = -1.0 / 3.0
    short_row[j_es] = -1.0 / 3.0
    short_row[j_nq] = -1.0 / 3.0
    short_row[j_zn] = 1.0 / 3.0

    state = 0
    for t in range(len(zv)):
        zt = zv[t]
        if not np.isfinite(zt):
            continue
        if zt >= entry_z:
            new_state = 1
        elif zt <= -entry_z:
            new_state = -1
        else:
            new_state = state  # inside the band: do nothing
        if new_state != state:
            state = new_state
            row = long_row if state == 1 else short_row
            finite = np.isfinite(px[t])
            out.iloc[t] = np.where(finite, row, 0.0)
    return out
