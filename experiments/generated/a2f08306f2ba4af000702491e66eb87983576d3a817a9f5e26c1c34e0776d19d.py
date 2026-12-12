import numpy as np
import pandas as pd

PARAM_GRID = {"buffer": [0.0, 0.1, 0.25]}


def signal(prices, volumes, funding, params, features):
    idx = prices.index
    cols = prices.columns
    n = len(idx)
    out = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)

    if n == 0:
        return out

    buffer = float(params.get("buffer", 0.0))
    feats = features if features is not None else {}
    cal = feats.get("calendar", None)

    def _col(df, name):
        if df is None or name not in getattr(df, "columns", []):
            return None
        return df[name].reindex(idx)

    first = None
    mtc = None
    if cal is not None:
        f = _col(cal, "session_first_bar")
        if f is not None:
            first = f.to_numpy(dtype=float)
        m = _col(cal, "minutes_to_close")
        if m is not None:
            mtc = m.to_numpy(dtype=float)

    if first is None:
        try:
            tidx = idx
            if getattr(tidx, "tz", None) is None:
                tidx = tidx.tz_localize("UTC")
            local = tidx.tz_convert("America/New_York")
            dvals = local.normalize().to_numpy()
        except Exception:
            dvals = np.array([str(x)[:10] for x in idx])
        first = np.zeros(n, dtype=float)
        first[0] = 1.0
        if n > 1:
            first[1:] = (dvals[1:] != dvals[:-1]).astype(float)
        if mtc is None:
            try:
                mins = local.hour.to_numpy() * 60 + local.minute.to_numpy()
                mtc = 16 * 60 - mins
            except Exception:
                mtc = np.full(n, np.nan)

    if mtc is None:
        mtc = np.full(n, np.nan)

    close = prices.to_numpy(dtype=float)

    high_df = feats.get("high", None)
    low_df = feats.get("low", None)
    if high_df is not None:
        high = high_df.reindex(idx).reindex(columns=cols).to_numpy(dtype=float)
    else:
        high = close.copy()
    if low_df is not None:
        low = low_df.reindex(idx).reindex(columns=cols).to_numpy(dtype=float)
    else:
        low = close.copy()

    ncols = len(cols)
    size = 1.0 / 3.0

    hi = np.full(ncols, np.nan)
    lo = np.full(ncols, np.nan)
    entered = np.zeros(ncols, dtype=bool)
    pos = np.zeros(ncols, dtype=int)
    prev_mtc = np.full(ncols, np.nan)

    for t in range(n):
        is_first = bool(np.isfinite(first[t]) and first[t] > 0.5)
        curr_mtc = mtc[t]

        for j in range(ncols):
            if is_first:
                h = high[t, j]
                l = low[t, j]
                c = close[t, j]
                if not np.isfinite(h):
                    h = c
                if not np.isfinite(l):
                    l = c
                if np.isfinite(h) and np.isfinite(l):
                    hi[j] = h
                    lo[j] = l
                else:
                    hi[j] = np.nan
                    lo[j] = np.nan
                entered[j] = False
                pos[j] = 0
                prev_mtc[j] = curr_mtc if np.isfinite(curr_mtc) else np.nan
                continue

            c = close[t, j]
            if not np.isfinite(c):
                if np.isfinite(curr_mtc):
                    prev_mtc[j] = curr_mtc
                continue

            step = np.nan
            if np.isfinite(curr_mtc) and np.isfinite(prev_mtc[j]):
                step = prev_mtc[j] - curr_mtc

            penultimate = bool(
                np.isfinite(curr_mtc)
                and np.isfinite(step)
                and curr_mtc > 0
                and abs(curr_mtc - step) < 1e-6
            )
            too_late = bool(
                (not np.isfinite(curr_mtc))
                or (np.isfinite(step) and curr_mtc <= step + 1e-9)
            )

            rng = hi[j] - lo[j]

            if pos[j] != 0:
                if penultimate:
                    out.iat[t, j] = 0.0
                    pos[j] = 0
                elif pos[j] > 0 and np.isfinite(lo[j]) and c < lo[j]:
                    out.iat[t, j] = 0.0
                    pos[j] = 0
                elif pos[j] < 0 and np.isfinite(hi[j]) and c > hi[j]:
                    out.iat[t, j] = 0.0
                    pos[j] = 0
            else:
                if (
                    not entered[j]
                    and not penultimate
                    and not too_late
                    and np.isfinite(hi[j])
                    and np.isfinite(lo[j])
                    and rng >= 0
                ):
                    upper = hi[j] + buffer * rng
                    lower = lo[j] - buffer * rng
                    if c > upper:
                        out.iat[t, j] = size
                        pos[j] = 1
                        entered[j] = True
                    elif c < lower:
                        out.iat[t, j] = -size
                        pos[j] = -1
                        entered[j] = True

            if np.isfinite(curr_mtc):
                prev_mtc[j] = curr_mtc

    return out
