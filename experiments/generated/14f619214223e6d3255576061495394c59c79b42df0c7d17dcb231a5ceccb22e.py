import numpy as np
import pandas as pd

PARAM_GRID = {
    "window": [126, 252],
    "hyst": [0.25, 0.5],
}


def _find_column(columns, token):
    for c in columns:
        if token.lower() in str(c).lower():
            return c
    return None


def _align_causal(series, target_index):
    s = series.dropna()
    if len(s) == 0:
        return np.full(len(target_index), np.nan)
    try:
        si = s.index
        ti = target_index
        s_tz = getattr(si, "tz", None)
        t_tz = getattr(ti, "tz", None)
        if s_tz is not None and t_tz is None:
            ti = ti.tz_localize(s_tz)
        elif s_tz is None and t_tz is not None:
            si = si.tz_localize(t_tz)
        order = si.argsort()
        si = si[order]
        vals = s.to_numpy(dtype=float)[order]
        pos = si.searchsorted(ti, side="right") - 1
        out = np.full(len(target_index), np.nan)
        ok = pos >= 0
        out[ok] = vals[pos[ok]]
        return out
    except Exception:
        try:
            aligned = series.reindex(target_index, method="ffill")
            return aligned.to_numpy(dtype=float)
        except Exception:
            return np.full(len(target_index), np.nan)


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    gld = _find_column(prices.columns, "GLD")
    tlt = _find_column(prices.columns, "TLT")
    if gld is None or tlt is None:
        return out

    if features is None:
        return out
    context = features.get("context")
    if context is None or "breakeven_inflation_10y" not in context.columns:
        return out

    breakeven = _align_causal(context["breakeven_inflation_10y"], prices.index)
    be = pd.Series(breakeven, index=prices.index)

    window = int(params["window"])
    hyst = float(params["hyst"])

    mean = be.rolling(window, min_periods=60).mean()
    std = be.rolling(window, min_periods=60).std()
    z = (be - mean) / std.replace(0.0, np.nan)
    z_arr = z.to_numpy(dtype=float)

    gld_pos = prices.columns.get_loc(gld)
    tlt_pos = prices.columns.get_loc(tlt)
    px = prices[[gld, tlt]].to_numpy(dtype=float)

    idx = prices.index
    ym = idx.year.to_numpy() * 12 + idx.month.to_numpy()

    side = 0
    last_month = None
    decided = False

    for t in range(len(px)):
        cur_month = ym[t]
        if cur_month != last_month:
            last_month = cur_month
            decided = False

        if decided:
            continue

        g = px[t, 0]
        l = px[t, 1]
        if not (np.isfinite(g) and np.isfinite(l)):
            continue

        zt = z_arr[t]
        if not np.isfinite(zt):
            continue

        decided = True

        if zt >= hyst:
            new_side = 1
        elif zt <= -hyst:
            new_side = -1
        else:
            new_side = side

        if new_side != side:
            side = new_side
            out.iloc[t] = 0.0
            out.iloc[t, gld_pos] = 0.5 * side
            out.iloc[t, tlt_pos] = -0.5 * side

    return out
