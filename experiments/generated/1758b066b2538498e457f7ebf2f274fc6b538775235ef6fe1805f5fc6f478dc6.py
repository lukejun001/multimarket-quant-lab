import numpy as np
import pandas as pd

PARAM_GRID = {
    "lower": [0.92, 0.95],
    "upper": [1.05, 1.08],
}

_LEGS = (
    (("AUDUSD", "AUD"), 1.0),
    (("NZDUSD", "NZD"), 1.0),
    (("CAD", "USDCAD"), -1.0),
    (("JPY", "USDJPY"), 1.0),
    (("CHF", "USDCHF"), 1.0),
    (("EURUSD", "EUR"), -1.0),
)


def _norm(name):
    text = str(name).upper().strip()
    if text.startswith("YAHOO:"):
        text = text[6:]
    for token in ("=X", "=F", " CURNCY"):
        text = text.replace(token, "")
    return "".join(ch for ch in text if ch.isalnum())


def _align(series, index):
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if s.index.equals(index):
        return s
    if not s.index.is_monotonic_increasing:
        s = s.sort_index()
    if s.index.has_duplicates:
        s = s[~s.index.duplicated(keep="last")]
    try:
        return s.reindex(index, method="ffill").astype(float)
    except Exception:
        return s.reindex(index).astype(float)


def _context_series(features, index, name):
    if not features:
        return None
    context = features.get("context")
    if not isinstance(context, pd.DataFrame) or name not in context.columns:
        return None
    return _align(context[name], index)


def _leg_weights(columns):
    weights = np.zeros(len(columns), dtype=float)
    used = set()
    for aliases, sign in _LEGS:
        for j, column in enumerate(columns):
            if j in used:
                continue
            if _norm(column) in aliases:
                weights[j] = sign / 6.0
                used.add(j)
                break
    return weights


def _rolling_pct(series):
    def pct_last(values):
        current = values[-1]
        if not np.isfinite(current):
            return np.nan
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.nan
        return float(np.count_nonzero(finite <= current) / finite.size)

    return series.rolling(252, min_periods=60).apply(pct_last, raw=True)


def _decision_mask(index, features):
    mask = np.zeros(len(index), dtype=bool)
    if len(index) == 0:
        return mask

    months = index.month.to_numpy()
    fallback = np.r_[True, months[1:] != months[:-1]]

    calendar = None
    if features:
        calendar = features.get("calendar")

    if isinstance(calendar, pd.DataFrame) and "trading_days_to_month_end" in calendar.columns:
        aligned = _align(calendar["trading_days_to_month_end"], index)
        if aligned is not None:
            values = aligned.to_numpy(dtype=float)
            known = np.isfinite(values)
            return (known & (values == 1.0)) | (~known & fallback)

    return fallback


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if prices.shape[0] == 0 or prices.shape[1] == 0:
        return out

    if params is None:
        params = {}

    lower = params.get("lower", 0.95)
    upper = params.get("upper", 1.05)

    try:
        lower = float(lower)
    except Exception:
        lower = 0.95

    try:
        upper = float(upper)
    except Exception:
        upper = 1.05

    if not np.isfinite(lower):
        lower = 0.95
    if not np.isfinite(upper):
        upper = 1.05
    if lower > upper:
        lower, upper = upper, lower

    index = prices.index
    n = len(index)
    direction = np.zeros(n, dtype=float)
    covered = np.zeros(n, dtype=bool)

    vix = _context_series(features, index, "vix")
    vix3m = _context_series(features, index, "vix3m")

    if vix is not None and vix3m is not None:
        ratio = vix / vix3m.where(vix3m != 0.0)
        values = ratio.to_numpy(dtype=float)
        known = np.isfinite(values)
        direction[known & (values <= lower)] = 1.0
        direction[known & (values >= upper)] = -1.0
        covered |= known

    if vix is not None:
        pct = _rolling_pct(vix).to_numpy(dtype=float)
        known = np.isfinite(pct) & ~covered
        direction[known & (pct <= 0.40)] = 1.0
        direction[known & (pct >= 0.80)] = -1.0
        covered |= known

    high_yield = _context_series(features, index, "high_yield_spread")

    if high_yield is not None:
        pct = _rolling_pct(high_yield).to_numpy(dtype=float)
        known = np.isfinite(pct) & ~covered
        direction[known & (pct <= 0.40)] = 1.0
        direction[known & (pct >= 0.80)] = -1.0
        covered |= known

    decisions = _decision_mask(index, features)
    leg_weights = _leg_weights(prices.columns)

    for t in np.flatnonzero(decisions):
        d = direction[t]
        if d == 0.0 or not np.isfinite(d):
            continue

        price_row = prices.iloc[t].to_numpy(dtype=float)
        for j in np.flatnonzero(np.isfinite(price_row)):
            w = leg_weights[j]
            if w != 0.0:
                out.iat[t, j] = d * w

    return out
