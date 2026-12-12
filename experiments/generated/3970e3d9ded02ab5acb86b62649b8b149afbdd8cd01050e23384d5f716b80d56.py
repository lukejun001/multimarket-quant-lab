import numpy as np
import pandas as pd

PARAM_GRID = {
    "hold_days": [4, 7],
    "dispersion_lookback_months": [6, 12],
}


def _opex_flags(index, features):
    n = len(index)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags

    cal = None
    if features is not None:
        try:
            cal = features.get("calendar")
        except AttributeError:
            cal = None

    used = False
    if cal is not None and hasattr(cal, "columns") and "opex_day" in cal.columns:
        col = cal["opex_day"].reindex(index)
        vals = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(vals).any():
            flags = np.nan_to_num(vals, nan=0.0) > 0.5
            used = True
    if used:
        return flags

    dates = pd.DatetimeIndex(index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dates = dates.normalize()

    for p in dates.to_period("M").unique():
        third_friday = None
        for day in range(15, 22):
            try:
                cand = pd.Timestamp(year=p.year, month=p.month, day=day)
            except ValueError:
                continue
            if cand.weekday() == 4:
                third_friday = cand
                break
        if third_friday is None:
            continue
        monday = third_friday - pd.Timedelta(days=4)
        pos = int(dates.searchsorted(third_friday, side="right")) - 1
        if pos < 0:
            continue
        if dates[pos] >= monday:
            flags[pos] = True

    return flags


def signal(prices, volumes, funding, params, features):
    hold_days = int(params["hold_days"])
    lookback = int(params["dispersion_lookback_months"])

    n, m = prices.shape
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if n < 4 or m < 2:
        return out

    px = prices.to_numpy(dtype=float)
    opex = _opex_flags(prices.index, features)

    dates = pd.DatetimeIndex(prices.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dates = dates.normalize()

    disp_history = []

    for j in np.flatnonzero(opex):
        j = int(j)
        if j + 1 >= n:
            continue

        day = dates[j]
        monday = day - pd.Timedelta(days=day.weekday())
        k = int(dates.searchsorted(monday, side="left"))
        if k <= 0 or k > j:
            k = max(1, j - 4)
        base = k - 1
        if base < 0 or base >= j:
            disp_history.append(np.nan)
            continue

        p_end = px[j]
        p_base = px[base]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = p_end / p_base - 1.0
        valid = np.isfinite(r)

        if valid.sum() >= 3:
            rel = r[valid] - np.mean(r[valid])
            disp = float(np.std(rel))
        else:
            disp = np.nan

        gate = False
        if np.isfinite(disp) and lookback > 0:
            hist = np.asarray(disp_history[-lookback:], dtype=float)
            hist = hist[np.isfinite(hist)]
            if hist.size >= 3:
                gate = disp > float(np.median(hist))

        disp_history.append(disp)

        if not gate:
            continue

        t = j + 1
        if t >= n:
            continue

        price_now = np.isfinite(px[t])
        sel = valid & price_now
        if sel.sum() < 2:
            continue

        mean_sel = np.mean(r[sel])
        rel_all = r - mean_sel
        losers = sel & (rel_all < 0)
        winners = sel & (rel_all > 0)
        nl = int(losers.sum())
        nw = int(winners.sum())
        if nl == 0 or nw == 0:
            continue

        w = np.zeros(m, dtype=float)
        w[losers] = 0.5 / nl
        w[winners] = -0.5 / nw

        out.iloc[t] = np.where(price_now, w, np.nan)

        e = t + hold_days
        if e < n:
            out.iloc[e] = np.where(np.isfinite(px[e]), 0.0, np.nan)

    return out
