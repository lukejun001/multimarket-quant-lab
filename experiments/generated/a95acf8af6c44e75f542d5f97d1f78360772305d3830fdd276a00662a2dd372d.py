import numpy as np
import pandas as pd

PARAM_GRID = {"zthr": [1.5, 2.0], "hold": [5, 10]}

PAIRS = [
    ("XLE", "XLI"),
    ("XLB", "XLI"),
    ("XLE", "XLF"),
    ("XLB", "XLY"),
    ("XLI", "XLY"),
    ("XLF", "XLY"),
    ("XLP", "XLU"),
    ("XLV", "XLU"),
]


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    if n == 0:
        return out

    zthr = float(params["zthr"])
    hold = int(params["hold"])
    short = 3
    zw = 60
    zmin = 30

    cols = list(prices.columns)
    pos = {c: i for i, c in enumerate(cols)}

    def find_col(ticker):
        if ticker in pos:
            return ticker
        for c in cols:
            s = str(c)
            if s == ticker or s.endswith(":" + ticker) or s.endswith("/" + ticker):
                return c
        return None

    px = prices.astype(float)
    P = px.to_numpy(dtype=float)
    rshort = px.pct_change(short)

    pairs = []
    for a, b in PAIRS:
        ca = find_col(a)
        cb = find_col(b)
        if ca is None or cb is None:
            continue
        d = rshort[ca].to_numpy(dtype=float) - rshort[cb].to_numpy(dtype=float)
        ds = pd.Series(d, index=prices.index, dtype=float)
        mean = ds.rolling(zw, min_periods=zmin).mean()
        std = ds.rolling(zw, min_periods=zmin).std(ddof=1)
        z = ((ds - mean) / std.replace(0.0, np.nan)).to_numpy(dtype=float)
        pairs.append((pos[ca], pos[cb], z))

    if not pairs:
        return out

    for t in range(0, n, hold):
        if t < short + zmin:
            continue

        valid = np.isfinite(P[t])
        if not valid.any():
            continue

        weights = np.zeros(len(cols), dtype=float)
        lo = max(0, t - hold + 1)

        for ia, ib, z in pairs:
            if not (valid[ia] and valid[ib]):
                continue

            zwin = z[lo:t + 1]
            finite = np.isfinite(zwin)
            if not finite.any():
                continue

            absz = np.where(finite, np.abs(zwin), 0.0)
            zv = zwin[int(np.argmax(absz))]
            if not np.isfinite(zv) or abs(zv) < zthr:
                continue

            sgn = 1.0 if zv > 0.0 else -1.0
            weights[ia] += -0.5 * sgn
            weights[ib] += 0.5 * sgn

        gross = float(np.abs(weights[valid]).sum())
        if gross > 1.0:
            weights = weights / gross

        row = np.where(valid, 0.0, np.nan)
        row[valid] = weights[valid]
        out.iloc[t] = row

    return out
