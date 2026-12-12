import numpy as np
import pandas as pd

PARAM_GRID = {"hold_days": [2, 3], "threshold": [0.01, 0.03]}


def _find_col(columns, token):
    for c in columns:
        if token.lower() in str(c).lower():
            return c
    return None


def _mtd_return(prices, col):
    idx = prices.index
    try:
        per = pd.PeriodIndex(idx, freq="M")
    except Exception:
        per = pd.PeriodIndex(pd.to_datetime(idx, utc=True), freq="M")

    s = prices[col].astype(float)
    tmp = pd.DataFrame({"p": s.to_numpy(dtype=float), "m": per})
    monthly_last = tmp.groupby("m")["p"].last()
    prev = monthly_last.shift(1)
    prev_map = prev.to_dict()
    anchor = np.array([prev_map.get(p, np.nan) for p in per], dtype=float)

    px = s.to_numpy(dtype=float)
    ok = np.isfinite(anchor) & (anchor != 0)
    r = np.full(len(px), np.nan, dtype=float)
    r[ok] = px[ok] / anchor[ok] - 1.0
    return r


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    cal = None
    if isinstance(features, dict):
        cal = features.get("calendar")
    if cal is None or "trading_days_to_month_end" not in getattr(cal, "columns", []):
        return out

    tdme = pd.to_numeric(
        cal["trading_days_to_month_end"].reindex(prices.index), errors="coerce"
    ).to_numpy(dtype=float)

    spy = _find_col(prices.columns, "SPY")
    tlt = _find_col(prices.columns, "TLT")
    if spy is None or tlt is None:
        if prices.shape[1] < 2:
            return out
        spy, tlt = prices.columns[0], prices.columns[1]

    r_spy = _mtd_return(prices, spy)
    r_tlt = _mtd_return(prices, tlt)
    d = r_spy - r_tlt

    p_spy = prices[spy].to_numpy(dtype=float)
    p_tlt = prices[tlt].to_numpy(dtype=float)

    cols = list(prices.columns)
    i_spy = cols.index(spy)
    i_tlt = cols.index(tlt)

    hold_days = int(params["hold_days"])
    thr = float(params["threshold"])
    entry_day = hold_days + 1

    for t in range(len(prices.index)):
        x = tdme[t]
        if not np.isfinite(x):
            continue
        xr = int(round(x))

        if xr == entry_day:
            if (
                np.isfinite(p_spy[t])
                and np.isfinite(p_tlt[t])
                and np.isfinite(d[t])
                and abs(d[t]) > thr
            ):
                if d[t] > 0.0:
                    out.iat[t, i_spy] = -0.5
                    out.iat[t, i_tlt] = 0.5
                else:
                    out.iat[t, i_spy] = 0.5
                    out.iat[t, i_tlt] = -0.5
        elif xr == 1:
            out.iat[t, i_spy] = 0.0
            out.iat[t, i_tlt] = 0.0

    return out
