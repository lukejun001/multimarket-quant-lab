import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [126, 252],
    "entry_z": [0.0, 0.75],
}

RISK_ASSETS = ["SPY", "QQQ", "IWM", "EEM", "EFA"]
DURATION = ["TLT", "IEF"]


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    if n == 0 or len(prices.columns) == 0:
        return out
    if features is None:
        return out
    ctx = features.get("context")
    if not isinstance(ctx, pd.DataFrame):
        return out
    if "vix" not in ctx.columns or "vix3m" not in ctx.columns:
        return out

    lookback = int(params["lookback"])
    entry_z = float(params["entry_z"])

    try:
        ratio = ctx["vix"].astype(float) / ctx["vix3m"].astype(float)
        ratio = ratio.replace([np.inf, -np.inf], np.nan)
        ri = ratio.index
        pi = prices.index
        if getattr(pi, "tz", None) is not None and getattr(ri, "tz", None) is None:
            ri = ri.tz_localize(pi.tz)
        elif getattr(pi, "tz", None) is None and getattr(ri, "tz", None) is not None:
            ri = ri.tz_convert(None)
        ratio.index = ri
        ratio = ratio[~ratio.index.duplicated(keep="last")].sort_index()
        ratio = ratio.reindex(prices.index, method="ffill")
    except Exception:
        return out

    mean = ratio.rolling(lookback, min_periods=lookback).mean()
    std = ratio.rolling(lookback, min_periods=lookback).std()
    z = (ratio - mean) / std.replace(0.0, np.nan)

    rets = prices.pct_change(fill_method=None)
    vol = rets.rolling(60, min_periods=20).std()

    cols = list(prices.columns)
    col_pos = {c: i for i, c in enumerate(cols)}
    risk_ix = [col_pos[c] for c in RISK_ASSETS if c in col_pos]
    dur_ix = [col_pos[c] for c in DURATION if c in col_pos]

    idx = prices.index
    try:
        iso = idx.isocalendar()
        week = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
        new_week = np.empty(n, dtype=bool)
        new_week[0] = True
        new_week[1:] = week[1:] != week[:-1]
    except Exception:
        new_week = np.zeros(n, dtype=bool)
        prev = None
        for i, ts in enumerate(idx):
            key = (ts.isocalendar()[0], ts.isocalendar()[1])
            new_week[i] = (prev is None) or (key != prev)
            prev = key

    prices_np = prices.to_numpy(dtype=float)
    vol_np = vol.to_numpy(dtype=float)

    def build_leg(ixs, t):
        valid = []
        ivs = []
        for j in ixs:
            if np.isfinite(prices_np[t, j]) and np.isfinite(vol_np[t, j]) and vol_np[t, j] > 0:
                valid.append(j)
                ivs.append(1.0 / vol_np[t, j])
        if not valid:
            return None
        ivs = np.asarray(ivs, dtype=float)
        w = ivs / ivs.sum() * 0.5
        return valid, w

    state = 0

    for t in np.flatnonzero(new_week):
        zv = z.iloc[t]
        if not np.isfinite(zv):
            continue
        new_state = state
        if state == 0:
            if zv <= -entry_z:
                new_state = 1
            elif zv >= entry_z:
                new_state = -1
        elif state == 1:
            if zv >= entry_z:
                new_state = -1
        else:
            if zv <= -entry_z:
                new_state = 1
        if new_state == state:
            continue
        risk = build_leg(risk_ix, t)
        dur = build_leg(dur_ix, t)
        if risk is None or dur is None:
            continue
        row = np.zeros(len(cols), dtype=float)
        sign = 1.0 if new_state == 1 else -1.0
        rv, rw = risk
        dv, dw = dur
        for j, w in zip(rv, rw):
            row[j] = sign * w
        for j, w in zip(dv, dw):
            row[j] = -sign * w
        gross = np.abs(row).sum()
        if gross > 1.0:
            row = row / gross
        out.iloc[t] = row
        state = new_state

    return out
