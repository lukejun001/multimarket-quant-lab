import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if features is None:
        return out

    comm = features.get("cot_comm_net_share")
    if comm is None:
        return out

    oi = features.get("cot_open_interest")

    if not isinstance(comm, pd.DataFrame):
        comm = pd.DataFrame(comm, index=prices.index, columns=prices.columns)
    comm = comm.reindex(index=prices.index, columns=prices.columns)

    comm_prev = comm.shift(1)
    changed = comm.notna() & (comm_prev.isna() | comm.ne(comm_prev))

    if oi is not None:
        if not isinstance(oi, pd.DataFrame):
            oi = pd.DataFrame(oi, index=prices.index, columns=prices.columns)
        oi = oi.reindex(index=prices.index, columns=prices.columns)
        oi_prev = oi.shift(1)
        oi_changed = oi.notna() & (oi_prev.isna() | oi.ne(oi_prev))
        changed = changed | oi_changed

    update = changed.any(axis=1)

    price_vals = prices.to_numpy(dtype=float)
    comm_vals = comm.to_numpy(dtype=float)

    for t in np.flatnonzero(update.to_numpy()):
        row = comm_vals[t]
        valid = np.isfinite(row) & np.isfinite(price_vals[t])
        idxs = np.flatnonzero(valid)
        if idxs.size < 4:
            continue

        order = idxs[np.argsort(row[idxs], kind="mergesort")]

        out.iloc[t, :] = 0.0
        out.iloc[t, order[:2]] = 0.25
        out.iloc[t, order[-2:]] = -0.25

    return out
