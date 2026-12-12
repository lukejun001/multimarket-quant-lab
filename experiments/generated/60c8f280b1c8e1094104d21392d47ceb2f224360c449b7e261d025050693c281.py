import numpy as np
import pandas as pd

PARAM_GRID = {}


def _find_col(columns, token):
    token = token.upper()
    for c in columns:
        if str(c).upper() == token:
            return c
    for c in columns:
        if token in str(c).upper():
            return c
    return None


def _ny_clock_minutes(idx):
    try:
        di = pd.DatetimeIndex(idx)
        if di.tz is None:
            di = di.tz_localize("UTC")
        ny = di.tz_convert("America/New_York")
        return ny.hour.to_numpy() * 60 + ny.minute.to_numpy()
    except Exception:
        return None


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if prices is None or len(prices) == 0 or prices.shape[1] == 0:
        return out

    spy = _find_col(prices.columns, "SPY")
    iwm = _find_col(prices.columns, "IWM")
    if spy is None or iwm is None:
        return out

    idx = prices.index
    n = len(prices)
    cols = list(prices.columns)
    spy_j = cols.index(spy)
    iwm_j = cols.index(iwm)

    spy_px = pd.to_numeric(prices[spy], errors="coerce").to_numpy(dtype=float)
    iwm_px = pd.to_numeric(prices[iwm], errors="coerce").to_numpy(dtype=float)

    features = features or {}
    cal = features.get("calendar")
    open_df = features.get("open")

    if open_df is not None and spy in open_df.columns:
        spy_op = pd.to_numeric(open_df[spy].reindex(idx), errors="coerce").to_numpy(dtype=float)
    else:
        spy_op = spy_px.copy()

    if cal is not None and "session_first_bar" in cal.columns:
        first = pd.to_numeric(cal["session_first_bar"].reindex(idx), errors="coerce").fillna(0).to_numpy()
        first = first == 1
    else:
        first = np.zeros(n, dtype=bool)
        if n:
            first[0] = True
        try:
            dates = pd.DatetimeIndex(idx).normalize()
            if n > 1:
                first[1:] = dates[1:] != dates[:-1]
        except Exception:
            pass

    if cal is not None and "minutes_since_open" in cal.columns:
        mso = pd.to_numeric(cal["minutes_since_open"].reindex(idx), errors="coerce").to_numpy(dtype=float)
    else:
        mso = None

    if cal is not None and "minutes_to_close" in cal.columns:
        mtc = pd.to_numeric(cal["minutes_to_close"].reindex(idx), errors="coerce").to_numpy(dtype=float)
    else:
        mtc = None

    sid = np.cumsum(first) - 1

    sess_open = np.full(n, np.nan, dtype=float)
    cur_open = np.nan
    for i in range(n):
        if first[i]:
            v = spy_op[i]
            if not np.isfinite(v):
                v = spy_px[i]
            cur_open = v
        sess_open[i] = cur_open

    if mso is not None:
        prev_mso = np.r_[np.nan, mso[:-1]]
        entry = (mso >= 60.0) & (first | (~(prev_mso >= 60.0)))
        entry = np.where(np.isfinite(mso), entry, False)
    else:
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[i] = 0 if first[i] else (pos[i - 1] + 1)
        entry = pos == 3

    if mtc is not None:
        penult = (mtc > 0.0) & (mtc <= 15.0)
        penult = np.where(np.isfinite(mtc), penult, False)
    else:
        mins = _ny_clock_minutes(idx)
        if mins is not None:
            penult = (mins >= 15 * 60 + 30) & (mins < 15 * 60 + 45)
        else:
            penult = np.zeros(n, dtype=bool)

    w = np.full((n, len(cols)), np.nan, dtype=float)
    hist = []
    last_entry_sid = -999

    for i in range(n):
        if entry[i] and sid[i] != last_entry_sid:
            last_entry_sid = sid[i]
            r = np.nan
            if np.isfinite(spy_px[i]) and np.isfinite(sess_open[i]) and sess_open[i] != 0.0:
                r = spy_px[i] / sess_open[i] - 1.0
            if np.isfinite(r):
                if len(hist) >= 20:
                    thr = float(np.std(np.asarray(hist[-20:], dtype=float)))
                else:
                    thr = np.nan

                can_enter = np.isfinite(spy_px[i]) and np.isfinite(iwm_px[i])
                if mtc is not None:
                    can_enter = can_enter and np.isfinite(mtc[i]) and mtc[i] > 60.0

                if can_enter and np.isfinite(thr) and thr > 0.0 and abs(r) > thr:
                    if r > 0.0:
                        w[i, iwm_j] = 0.5
                        w[i, spy_j] = -0.5
                    else:
                        w[i, iwm_j] = -0.5
                        w[i, spy_j] = 0.5
                hist.append(r)

        if penult[i]:
            if np.isfinite(iwm_px[i]):
                w[i, iwm_j] = 0.0
            if np.isfinite(spy_px[i]):
                w[i, spy_j] = 0.0

    return pd.DataFrame(w, index=prices.index, columns=prices.columns)
