import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [126, 252],
    "entry_z": [0.0, 0.75],
}

RISK_ASSETS = ["SPY", "QQQ", "IWM", "EEM", "EFA"]
DURATION = ["TLT", "IEF"]


def _align_daily_to_bars(series, prices_index):
    pi = prices_index
    n = len(pi)
    if n == 0:
        return pd.Series(dtype=float, index=pi)

    try:
        p_dates = (pi.tz_convert(None) if getattr(pi, "tz", None) is not None else pi).normalize()
    except Exception:
        p_dates = pd.DatetimeIndex(pi).normalize()

    ci = series.index
    try:
        c_dates = (ci.tz_convert(None) if getattr(ci, "tz", None) is not None else ci).normalize()
    except Exception:
        c_dates = pd.DatetimeIndex(ci).normalize()

    s = pd.Series(series.to_numpy(dtype=float), index=c_dates)
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return pd.Series(np.nan, index=pi)
    s = s[~s.index.duplicated(keep="last")].sort_index()

    uniq = np.sort(np.unique(p_dates.to_numpy()))
    filled = s.reindex(pd.DatetimeIndex(uniq), method="ffill").to_numpy(dtype=float)

    pos = np.searchsorted(uniq, p_dates.to_numpy(), side="right") - 1
    clipped = np.clip(pos, 0, len(uniq) - 1)
    vals = np.where(pos >= 0, filled[clipped], np.nan)
    return pd.Series(vals, index=pi)


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    ncol = len(prices.columns)
    if n == 0 or ncol == 0 or features is None:
        return out

    ctx = features.get("context")
    if not isinstance(ctx, pd.DataFrame):
        return out
    if "vix" not in ctx.columns or "vix3m" not in ctx.columns:
        return out

    lookback = int(params["lookback"])
    entry_z = float(params["entry_z"])

    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_ratio = ctx["vix"].astype(float) / ctx["vix3m"].astype(float)
        ratio = _align_daily_to_bars(raw_ratio, prices.index)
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
    if not risk_ix or not dur_ix:
        return out

    idx = prices.index
    try:
        iso = idx.isocalendar()
        year = np.asarray(iso["year"])
        week = np.asarray(iso["week"])
        wk = year * 100 + week
        new_week = np.empty(n, dtype=bool)
        new_week[0] = True
        new_week[1:] = wk[1:] != wk[:-1]
    except Exception:
        new_week = np.zeros(n, dtype=bool)
        prev = None
        for i, ts in enumerate(idx):
            try:
                c = ts.isocalendar()
                key = (c[0], c[1])
            except Exception:
                key = None
            new_week[i] = (prev is None) or (key != prev)
            prev = key

    prices_np = prices.to_numpy(dtype=float)
    vol_np = vol.to_numpy(dtype=float)

    def build_leg(ixs, t):
        valid = []
        invs = []
        for j in ixs:
            v = vol_np[t, j]
            if np.isfinite(prices_np[t, j]) and np.isfinite(v) and v > 0:
                valid.append(j)
                invs.append(1.0 / v)
        if not valid:
            return None
        invs = np.asarray(invs, dtype=float)
        w = invs / invs.sum() * 0.5
        return valid, w

    state = 0

    for t in np.flatnonzero(new_week):
        zv = z.iloc[t]
        if not np.isfinite(zv):
            continue

        if state == 0:
            if zv <= -entry_z:
                new_state = 1
            elif zv >= entry_z:
                new_state = -1
            else:
                new_state = 0
        elif state == 1:
            new_state = -1 if zv >= entry_z else 1
        else:
            new_state = 1 if zv <= -entry_z else -1

        if new_state == state:
            continue

        risk = build_leg(risk_ix, t)
        dur = build_leg(dur_ix, t)
        if risk is None or dur is None:
            continue

        row = np.zeros(ncol, dtype=float)
        sign = 1.0 if new_state == 1 else -1.0
        rv, rw = risk
        dv, dw = dur
        row[rv] = sign * rw
        row[dv] = -sign * dw

        gross = np.abs(row).sum()
        if gross > 1.0 and gross > 0:
            row = row / gross

        out.iloc[t] = row
        state = new_state

    return out
