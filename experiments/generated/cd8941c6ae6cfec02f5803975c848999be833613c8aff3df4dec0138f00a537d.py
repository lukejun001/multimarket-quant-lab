import numpy as np
import pandas as pd

PARAM_GRID = {}


def _find_col(columns, ticker):
    ticker = ticker.upper()
    labels = [str(c).upper() for c in columns]
    for i, s in enumerate(labels):
        if s == ticker:
            return i
    for i, s in enumerate(labels):
        if s.endswith(":" + ticker) or s.endswith("." + ticker):
            return i
    for i, s in enumerate(labels):
        if ticker in s:
            return i
    return None


def _trading_day_of_month(prices, features):
    cal = None
    if features is not None:
        cal = features.get("calendar")
    if cal is not None and "trading_day_of_month" in cal.columns:
        s = cal["trading_day_of_month"].reindex(prices.index)
        return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    try:
        idx = pd.DatetimeIndex(prices.index)
        ym = pd.MultiIndex.from_arrays([idx.year, idx.month])
        s = pd.Series(1, index=prices.index).groupby(ym).cumcount() + 1
        return s.to_numpy(dtype=float)
    except Exception:
        return np.full(len(prices), np.nan)


def _finite(x):
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices) == 0:
        return out

    tlt = _find_col(prices.columns, "TLT")
    ief = _find_col(prices.columns, "IEF")
    if tlt is None or ief is None:
        return out

    tdm = _trading_day_of_month(prices, features)
    triggers = np.flatnonzero(np.isin(tdm, (2.0, 5.0, 8.0)))

    for t in triggers:
        day = tdm[t]
        row = np.zeros(len(prices.columns), dtype=float)

        if day == 2.0:
            if _finite(prices.iloc[t, tlt]) and _finite(prices.iloc[t, ief]):
                row[tlt] = -0.3
                row[ief] = 0.7
            out.iloc[t] = row

        elif day == 5.0:
            if _finite(prices.iloc[t, tlt]) and _finite(prices.iloc[t, ief]):
                row[tlt] = 0.3
                row[ief] = -0.7
            out.iloc[t] = row

        elif day == 8.0:
            out.iloc[t] = row

    return out
