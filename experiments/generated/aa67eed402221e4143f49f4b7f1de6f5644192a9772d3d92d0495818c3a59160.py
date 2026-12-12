import numpy as np
import pandas as pd


PARAM_GRID = {
    "entry_z": [2.0, 3.0],
    "size": [0.1, 0.2],
}


def _calendar(features):
    if isinstance(features, dict):
        cal = features.get("calendar")
        if isinstance(cal, pd.DataFrame):
            return cal
    return None


def _session_first(idx, cal):
    n = len(idx)
    first = np.zeros(n, dtype=bool)
    if n == 0:
        return first
    if cal is not None and "session_first_bar" in cal.columns:
        arr = cal["session_first_bar"].reindex(idx).to_numpy(dtype=float)
        finite = np.isfinite(arr)
        if finite.mean() > 0.5 and (arr[finite] > 0.5).any():
            first[finite] = arr[finite] > 0.5
            first[~finite] = False
            return first
    first[0] = True
    try:
        dates = idx.normalize()
        if n > 1:
            first[1:] = np.asarray(dates[1:] != dates[:-1])
    except Exception:
        pass
    return first


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    n = len(idx)
    m = len(cols)
    out_arr = np.full((n, m), np.nan)
    if n == 0 or m == 0:
        return pd.DataFrame(out_arr, index=idx, columns=cols)

    px = prices.to_numpy(dtype=float)
    px_df = pd.DataFrame(px, index=idx, columns=cols)

    if volumes is not None:
        vol_df = volumes.reindex(index=idx, columns=cols).astype(float)
        have_vol = True
    else:
        vol_df = pd.DataFrame(1.0, index=idx, columns=cols)
        have_vol = False

    cal = _calendar(features)
    first = _session_first(idx, cal)
    sess_id = np.cumsum(first.astype(np.int64))

    mtc = None
    if cal is not None and "minutes_to_close" in cal.columns:
        mtc = cal["minutes_to_close"].reindex(idx).to_numpy(dtype=float)

    if mtc is not None and np.isfinite(mtc).any():
        near_close = np.where(np.isfinite(mtc), mtc <= 61.0, False)
    else:
        try:
            hours = np.asarray(idx.hour)
        except Exception:
            hours = np.zeros(n, dtype=int)
        near_close = hours >= 20

    tp_df = px_df
    if isinstance(features, dict):
        hi = features.get("high")
        lo = features.get("low")
        if isinstance(hi, pd.DataFrame) and isinstance(lo, pd.DataFrame):
            hi_df = hi.reindex(index=idx, columns=cols).astype(float)
            lo_df = lo.reindex(index=idx, columns=cols).astype(float)
            tp_df = (hi_df + lo_df + px_df) / 3.0

    w = vol_df.where(np.isfinite(vol_df), 0.0)
    pv = (tp_df * w)
    pv = pv.where(np.isfinite(pv), 0.0)
    cum_pv = pv.groupby(sess_id).cumsum()
    cum_w = w.groupby(sess_id).cumsum()
    vwap = cum_pv / cum_w.replace(0.0, np.nan)
    dev_df = px_df / vwap - 1.0

    ret = px_df.pct_change()
    ret.iloc[np.flatnonzero(first)] = np.nan
    rvol = ret.rolling(20, min_periods=10).std()

    bars_since = pd.Series(
        np.arange(n), index=idx
    ).groupby(sess_id).cumcount().to_numpy()

    denom = rvol.mul(np.sqrt(np.maximum(bars_since, 1).astype(float)), axis=0)
    z_df = dev_df / denom

    if have_vol:
        vmed = vol_df.rolling(20, min_periods=10).median().shift(1)
        lowvol_df = vol_df < vmed
    else:
        lowvol_df = pd.DataFrame(True, index=idx, columns=cols)

    devv = dev_df.to_numpy(dtype=float)
    zv = z_df.to_numpy(dtype=float)
    lowv = lowvol_df.to_numpy(dtype=bool)
    volv = vol_df.to_numpy(dtype=float)

    entry_z = float(params["entry_z"])
    size = float(params["size"])
    exit_z = 0.5
    min_bars = 2
    min_weight = 0.02

    pos = np.zeros(m, dtype=float)
    se = np.zeros(m, dtype=float)
    last_entry_sess = np.full(m, -1, dtype=np.int64)

    for t in range(n):
        flat_before = pos == 0.0
        near = bool(near_close[t])
        bs = bars_since[t]
        sid = sess_id[t]

        newpos = pos.copy()
        changed = np.zeros(m, dtype=bool)
        entry_s = np.zeros(m, dtype=float)

        for i in range(m):
            p = px[t, i]
            if not np.isfinite(p):
                if pos[i] != 0.0 or newpos[i] != 0.0:
                    pos[i] = 0.0
                    newpos[i] = 0.0
                    se[i] = 0.0
                continue

            if near:
                if pos[i] != 0.0:
                    newpos[i] = 0.0
                    se[i] = 0.0
                    changed[i] = True
                continue

            zz = zv[t, i]
            if pos[i] != 0.0:
                if np.isfinite(zz):
                    if abs(zz) < exit_z or (zz * se[i] < 0.0):
                        newpos[i] = 0.0
                        se[i] = 0.0
                        changed[i] = True
                continue

            if bs < min_bars:
                continue
            if not np.isfinite(zz) or abs(zz) <= entry_z:
                continue
            if not lowv[t, i]:
                continue
            if sid == last_entry_sess[i]:
                continue
            d = devv[t, i]
            if not np.isfinite(d) or d == 0.0:
                continue
            if have_vol:
                vv = volv[t, i]
                if not np.isfinite(vv) or vv <= 0.0:
                    continue
            s = 1.0 if d > 0.0 else -1.0
            newpos[i] = -size * s
            entry_s[i] = s
            changed[i] = True

        entry_idx = [
            i for i in range(m)
            if changed[i] and flat_before[i] and newpos[i] != 0.0
        ]
        if entry_idx:
            fixed = newpos.copy()
            for i in entry_idx:
                fixed[i] = 0.0
            gross_fixed = float(np.abs(fixed).sum())
            remaining = max(0.0, 1.0 - gross_fixed)
            total_entry = float(sum(abs(newpos[i]) for i in entry_idx))
            if total_entry > remaining:
                factor = 0.0 if remaining <= 0.0 else remaining / total_entry
                for i in entry_idx:
                    newpos[i] *= factor
            for i in entry_idx:
                if abs(newpos[i]) < min_weight:
                    newpos[i] = 0.0
                    changed[i] = False
                    se[i] = 0.0
                else:
                    se[i] = entry_s[i]
                    last_entry_sess[i] = sid

        for i in range(m):
            if changed[i]:
                out_arr[t, i] = newpos[i]

        pos = newpos

    return pd.DataFrame(out_arr, index=idx, columns=cols)
