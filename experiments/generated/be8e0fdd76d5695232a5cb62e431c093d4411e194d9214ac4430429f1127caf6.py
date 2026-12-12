import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [10, 20],
    "threshold": [0.5, 1.0],
}

_CYCLICALITY = {
    "XLP": -1.0,
    "XLU": -1.0,
    "XLV": -1.0,
    "XLE": 1.0,
    "XLF": 1.0,
    "XLI": 1.0,
    "XLK": 1.0,
    "XLB": 1.0,
    "XLY": 1.0,
}


def _ticker(column):
    text = str(column).strip().upper()
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    if " " in text:
        text = text.split(" ", 1)[0]
    if "." in text:
        text = text.split(".", 1)[0]
    return text


def _align_column(frame, column, index):
    if not isinstance(frame, pd.DataFrame) or column not in frame.columns:
        return None
    series = frame[column]
    if not isinstance(series, pd.Series):
        return None
    try:
        aligned = series.reindex(index, method="ffill")
    except Exception:
        try:
            left = index
            right = series.index
            if isinstance(left, pd.DatetimeIndex) and left.tz is not None:
                left = left.tz_localize(None)
            if isinstance(right, pd.DatetimeIndex) and right.tz is not None:
                right = right.tz_localize(None)
            ordered = pd.Series(series.to_numpy(), index=right)
            ordered = ordered[~ordered.index.duplicated(keep="last")].sort_index()
            aligned = ordered.reindex(left, method="ffill")
            aligned.index = index
        except Exception:
            return None
    try:
        return pd.to_numeric(aligned, errors="coerce").astype(float)
    except Exception:
        return None


def _zscore(series, window, min_periods):
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std(ddof=0)
    std = std.where(std > 0.0)
    return (series - mean) / std


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if len(prices) == 0 or len(prices.columns) == 0:
        return out

    lookback = int(params.get("lookback", 20))
    threshold = float(params.get("threshold", 1.0))
    if lookback < 1 or not np.isfinite(threshold) or threshold < 0.0:
        return out

    context = features.get("context") if isinstance(features, dict) else None
    high_yield = _align_column(context, "high_yield_spread", prices.index)
    credit_hyg = _align_column(context, "credit_hyg", prices.index)

    z_primary = None
    z_proxy = None
    if high_yield is not None:
        z_primary = _zscore(high_yield.diff(lookback), 252, 126)
    if credit_hyg is not None:
        proxy_change = credit_hyg / credit_hyg.shift(lookback) - 1.0
        z_proxy = _zscore(-proxy_change, 252, 126)

    if z_primary is None and z_proxy is None:
        return out

    n = len(prices)
    dow = None
    if isinstance(features, dict):
        calendar = features.get("calendar")
        if isinstance(calendar, pd.DataFrame) and "day_of_week" in calendar.columns:
            if len(calendar) == n and calendar.index.equals(prices.index):
                dow = pd.to_numeric(calendar["day_of_week"], errors="coerce").to_numpy(dtype=float)
            else:
                try:
                    dow_series = calendar["day_of_week"].reindex(prices.index)
                    dow = pd.to_numeric(dow_series, errors="coerce").to_numpy(dtype=float)
                except Exception:
                    dow = None

    if (dow is None or not np.isfinite(dow).any()) and isinstance(prices.index, pd.DatetimeIndex):
        dow = prices.index.dayofweek.to_numpy(dtype=float)
    if dow is None:
        return out

    decision = np.isfinite(dow) & (dow == 0.0)
    if not decision.any():
        return out

    tickers = np.array([_ticker(column) for column in prices.columns], dtype=object)
    cyclicality = np.array([_CYCLICALITY.get(ticker, np.nan) for ticker in tickers], dtype=float)
    previous_regime = 0

    for t in np.flatnonzero(decision):
        z_value = None
        if z_primary is not None:
            candidate = z_primary.iloc[t]
            if np.isfinite(candidate):
                z_value = float(candidate)
        if z_value is None and z_proxy is not None:
            candidate = z_proxy.iloc[t]
            if np.isfinite(candidate):
                z_value = float(candidate)
        if z_value is None:
            continue

        if z_value > threshold:
            regime = 1
        elif z_value < -threshold:
            regime = -1
        else:
            regime = previous_regime

        if regime != previous_regime and regime != 0:
            prices_now = pd.to_numeric(prices.iloc[t], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(prices_now) & np.isfinite(cyclicality)
            if valid.sum() >= 2 and np.any(cyclicality[valid] < 0.0) and np.any(cyclicality[valid] > 0.0):
                raw = -float(regime) * cyclicality[valid]
                raw = raw - raw.mean()
                gross = np.abs(raw).sum()
                if np.isfinite(gross) and gross > 0.0:
                    weights = raw / gross
                    row = np.full(len(prices.columns), np.nan, dtype=float)
                    row[valid] = weights
                    out.iloc[t] = row

        previous_regime = regime

    return out
