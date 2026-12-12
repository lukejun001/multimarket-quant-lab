import numpy as np
import pandas as pd

PARAM_GRID = {
    "z_window": [40, 80],
    "z_enter": [1.0, 1.5],
}

_DEFENSIVE = ("XLP", "XLU", "XLV")
_CYCLICAL = ("XLK", "XLI", "XLY")


def _naive_dates(index):
    idx = pd.DatetimeIndex(index)
    try:
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
    except Exception:
        pass
    try:
        idx = idx.normalize()
    except Exception:
        pass
    return idx


def _align_calendar(calendar, index):
    if calendar is None or not isinstance(calendar, pd.DataFrame):
        return None
    if calendar.index.equals(index):
        return calendar
    try:
        aligned = calendar.reindex(index)
        if (
            "session_first_bar" in aligned.columns
            and aligned["session_first_bar"].notna().any()
        ):
            return aligned
    except Exception:
        pass
    if len(calendar) == len(index):
        aligned = calendar.copy()
        aligned.index = index
        return aligned
    try:
        return calendar.reindex(index)
    except Exception:
        return calendar


def _column_positions(columns):
    positions = {}
    for i, c in enumerate(columns):
        name = str(c)
        candidates = [name]
        for sep in (":", "/", "."):
            if sep in name:
                candidates.append(name.split(sep)[-1])
        for key in candidates:
            positions.setdefault(key, i)
    return positions


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n_bars = prices.shape[0]
    if n_bars == 0 or features is None:
        return out

    context = features.get("context")
    calendar = features.get("calendar")
    if not isinstance(context, pd.DataFrame) or not isinstance(calendar, pd.DataFrame):
        return out
    if "btc_implied_vol" not in context.columns or "vix" not in context.columns:
        return out
    if "session_first_bar" not in calendar.columns:
        return out

    z_window = int(params.get("z_window", 60))
    z_enter = float(params.get("z_enter", 1.0))
    if z_window < 2:
        return out

    ctx = context.sort_index()
    btc = pd.to_numeric(ctx["btc_implied_vol"], errors="coerce")
    vix = pd.to_numeric(ctx["vix"], errors="coerce")
    prem = (btc - vix).replace([np.inf, -np.inf], np.nan).dropna()
    if prem.shape[0] < 3:
        return out

    min_periods = max(5, z_window // 2)
    mu = prem.rolling(z_window, min_periods=min_periods).mean()
    sd = prem.rolling(z_window, min_periods=min_periods).std()
    z_raw = (prem - mu) / sd
    z_raw = z_raw.replace([np.inf, -np.inf], np.nan)
    z_use = z_raw.shift(1).dropna()
    if z_use.shape[0] == 0:
        return out

    z_daily = pd.Series(z_use.to_numpy(dtype=float), index=_naive_dates(z_use.index))
    z_daily = z_daily[~z_daily.index.duplicated(keep="last")].sort_index()
    if z_daily.shape[0] == 0:
        return out

    src = z_daily.index.values.astype("datetime64[ns]")
    z_val = z_daily.to_numpy(dtype=float)
    bar_dates = _naive_dates(prices.index)
    tgt = bar_dates.values.astype("datetime64[ns]")
    pos = np.searchsorted(src, tgt, side="right") - 1
    z_bar = np.full(n_bars, np.nan, dtype=float)
    valid = pos >= 0
    if np.any(valid):
        z_bar[valid] = z_val[pos[valid]]

    cal = _align_calendar(calendar, prices.index)
    if cal is None or "session_first_bar" not in cal.columns or len(cal) != n_bars:
        return out
    sfb = pd.to_numeric(cal["session_first_bar"], errors="coerce").to_numpy(dtype=float)
    sfb = np.nan_to_num(sfb, nan=0.0)
    sfb[~np.isfinite(sfb)] = 0.0
    is_first_bar = sfb == 1.0

    week_start = bar_dates - pd.to_timedelta(bar_dates.dayofweek, unit="D")
    ws_np = week_start.values.astype("datetime64[ns]")

    decisions = []
    last_week = None
    for t in np.flatnonzero(is_first_bar):
        ws = ws_np[t]
        if last_week is None or ws != last_week:
            decisions.append(int(t))
            last_week = ws

    cols = list(prices.columns)
    col_pos = _column_positions(cols)
    try:
        px = prices.to_numpy(dtype=float)
    except Exception:
        px = prices.astype("float64").to_numpy()

    direction = 0
    for t in decisions:
        z = z_bar[t]
        if not np.isfinite(z):
            continue
        if z >= z_enter:
            new_dir = 1
        elif z <= -z_enter:
            new_dir = -1
        else:
            continue
        if new_dir == direction:
            continue
        direction = new_dir

        w = np.zeros(len(cols), dtype=float)
        if direction > 0:
            longs, shorts = _DEFENSIVE, _CYCLICAL
        else:
            longs, shorts = _CYCLICAL, _DEFENSIVE
        for c in longs:
            i = col_pos.get(c)
            if i is not None:
                w[i] += 1.0 / 6.0
        for c in shorts:
            i = col_pos.get(c)
            if i is not None:
                w[i] -= 1.0 / 6.0
        for i in range(len(cols)):
            if w[i] != 0.0 and not np.isfinite(px[t, i]):
                w[i] = 0.0
        out.iloc[t] = w

    return out
