import numpy as np
import pandas as pd

PARAM_GRID = {}


def _good_friday(year):
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day) - pd.Timedelta(days=2)


def _juneteenth_observed(year):
    if year < 2022:
        return None
    d = pd.Timestamp(year=year, month=6, day=19)
    wd = d.dayofweek
    if wd == 5:
        return d - pd.Timedelta(days=1)
    if wd == 6:
        return d + pd.Timedelta(days=1)
    return d


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    n_bars = len(prices)
    if n_bars == 0 or len(prices.columns) == 0:
        return out

    idx = pd.DatetimeIndex(prices.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    dates = idx.normalize()

    holiday_dates = []
    for year in np.unique(dates.year):
        year = int(year)
        holiday_dates.append(_good_friday(year))
        j = _juneteenth_observed(year)
        if j is not None:
            holiday_dates.append(j)
    holiday_arr = np.array([h.to_datetime64() for h in holiday_dates]).astype("datetime64[D]")

    dow = dates.dayofweek.to_numpy()
    plus1 = dates + pd.Timedelta(days=1)
    plus2 = dates + pd.Timedelta(days=2)
    plus8 = dates + pd.Timedelta(days=8)

    def third_friday(dti):
        return (
            (dti.dayofweek.to_numpy() == 4)
            & (dti.day.to_numpy() >= 15)
            & (dti.day.to_numpy() <= 21)
        )

    tf1 = third_friday(plus1)
    tf2 = third_friday(plus2)
    tf8 = third_friday(plus8)

    hol1 = np.isin(plus1.values.astype("datetime64[D]"), holiday_arr)
    hol2 = np.isin(plus2.values.astype("datetime64[D]"), holiday_arr)

    entry_mask = (dow == 3) & tf8
    exit_mask = ((dow == 3) & tf1 & (~hol1)) | ((dow == 2) & tf2 & hol2)

    price_arr = prices.to_numpy(dtype=float)
    alive = np.isfinite(price_arr)

    for t in np.flatnonzero(entry_mask):
        live = alive[t]
        count = int(live.sum())
        if count > 0:
            out.iloc[t, np.flatnonzero(live)] = 1.0 / count

    for t in np.flatnonzero(exit_mask):
        out.iloc[t, :] = 0.0

    return out
