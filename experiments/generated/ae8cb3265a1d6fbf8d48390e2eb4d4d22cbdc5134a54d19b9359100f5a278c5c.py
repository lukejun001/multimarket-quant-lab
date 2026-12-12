import numpy as np
import pandas as pd

PARAM_GRID = {
    "entry_z": [1.0, 1.5, 2.0],
    "hold_days": [15, 30],
}


def _norm_dates(index):
    dt = pd.to_datetime(index)
    try:
        if getattr(dt, "tz", None) is not None:
            dt = dt.tz_convert("UTC").tz_localize(None)
    except Exception:
        pass
    return pd.DatetimeIndex(dt).normalize()


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n, m = prices.shape
    if n == 0 or m == 0:
        return out

    cols = list(prices.columns)

    def find_col(cands):
        for c in cols:
            name = str(c).upper()
            for cand in cands:
                if cand in name:
                    return c
        return None

    gold = find_col(["GC=F", "GC", "GOLD"])
    copper = find_col(["HG=F", "HG", "COPPER"])
    if gold is None and len(cols) >= 1:
        gold = cols[0]
    if copper is None and len(cols) >= 2:
        copper = cols[1]
    if gold is None or copper is None or gold == copper:
        return out

    gi = cols.index(gold)
    ci = cols.index(copper)

    px = prices.to_numpy(dtype=float)
    g_px = px[:, gi]
    c_px = px[:, ci]

    series = None
    if features is not None:
        context = features.get("context")
        if context is not None and len(context) > 0:
            pidx = _norm_dates(prices.index)

            def align(col):
                raw = pd.Series(
                    pd.to_numeric(context[col], errors="coerce").to_numpy(dtype=float),
                    index=_norm_dates(context.index),
                )
                raw = raw[~raw.index.duplicated(keep="last")].sort_index()
                return pd.Series(
                    raw.reindex(pidx).to_numpy(dtype=float), index=prices.index
                )

            bond = align("bond_vol_move") if "bond_vol_move" in context.columns else None
            vix = align("vix") if "vix" in context.columns else None

            if bond is not None and vix is not None:
                series = bond.where(bond.notna(), vix)
            elif bond is not None:
                series = bond
            elif vix is not None:
                series = vix

    if series is None:
        return out

    win = 126
    minp = 60
    mu = series.rolling(win, min_periods=minp).mean()
    sd = series.rolling(win, min_periods=minp).std(ddof=0)
    z = (series - mu) / sd
    z = z.replace([np.inf, -np.inf], np.nan)
    z = z.to_numpy(dtype=float)

    entry_z = float(params["entry_z"])
    hold_days = int(params["hold_days"])

    out_vals = out.to_numpy(dtype=float)
    pos = 0
    entry_t = -10**9

    for t in range(n):
        zt = z[t]
        zp = z[t - 1] if t > 0 else np.nan

        if pos != 0 and (t - entry_t) >= hold_days:
            if np.isfinite(g_px[t]):
                out_vals[t, gi] = 0.0
            if np.isfinite(c_px[t]):
                out_vals[t, ci] = 0.0
            pos = 0

        if np.isfinite(zt) and np.isfinite(zp):
            if zp <= entry_z and zt > entry_z:
                if pos != 1 and np.isfinite(g_px[t]) and np.isfinite(c_px[t]):
                    out_vals[t, gi] = 0.5
                    out_vals[t, ci] = -0.5
                    pos = 1
                    entry_t = t
            elif zp >= -entry_z and zt < -entry_z:
                if pos != -1 and np.isfinite(g_px[t]) and np.isfinite(c_px[t]):
                    out_vals[t, gi] = -0.5
                    out_vals[t, ci] = 0.5
                    pos = -1
                    entry_t = t

    return pd.DataFrame(out_vals, index=prices.index, columns=prices.columns)
