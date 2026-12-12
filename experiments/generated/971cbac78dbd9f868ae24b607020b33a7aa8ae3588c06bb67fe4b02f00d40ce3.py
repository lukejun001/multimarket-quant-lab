import numpy as np
import pandas as pd

PARAM_GRID = {
    "window": [40, 60],
    "lookback": [5, 10],
    "entry": [1.0, 1.5],
}

_EXIT = 0.5
_MAX_PER_SIDE = 8


def _session_last_mask(index, features):
    calendar = None
    if isinstance(features, dict):
        calendar = features.get("calendar")

    if calendar is not None and hasattr(calendar, "columns"):
        if "session_last_bar" in calendar.columns:
            try:
                column = calendar["session_last_bar"].reindex(index)
                if column.notna().any():
                    values = pd.to_numeric(column, errors="coerce").fillna(0.0).to_numpy()
                    return values > 0.5
            except Exception:
                pass

    try:
        if not isinstance(index, pd.DatetimeIndex):
            index = pd.DatetimeIndex(index)
        if index.tz is None:
            eastern = index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            eastern = index.tz_convert("America/New_York")
        minutes = eastern.hour.to_numpy() * 60 + eastern.minute.to_numpy()
        return minutes >= (15 * 60 + 30)
    except Exception:
        return np.zeros(len(index), dtype=bool)


def signal(prices, volumes, funding, params, features):
    index = prices.index
    columns = prices.columns
    n_rows = len(index)
    n_cols = len(columns)
    output = np.full((n_rows, n_cols), np.nan)
    if n_rows == 0 or n_cols == 0:
        return pd.DataFrame(output, index=index, columns=columns)

    px = prices.astype(float)
    returns = px.div(px.shift(1)) - 1.0
    returns = returns.replace([np.inf, -np.inf], np.nan)

    window = int(params["window"])
    lookback = int(params["lookback"])
    entry = float(params["entry"])

    market = returns.mean(axis=1, skipna=True)
    variance = market.rolling(window, min_periods=window).var()
    covariance = returns.rolling(window, min_periods=window).cov(market)
    beta = covariance.div(variance, axis=0).replace([np.inf, -np.inf], np.nan)
    residual = returns.sub(beta.mul(market, axis=0)).replace([np.inf, -np.inf], np.nan)
    cumulative = residual.rolling(lookback, min_periods=lookback).sum()
    scale = cumulative.rolling(window, min_periods=window).std()
    score = cumulative.div(scale).replace([np.inf, -np.inf], np.nan)

    score_values = score.to_numpy(dtype=float)
    price_values = px.to_numpy(dtype=float)
    decision_bars = np.flatnonzero(_session_last_mask(index, features))
    if decision_bars.size == 0:
        return pd.DataFrame(output, index=index, columns=columns)

    target = np.zeros(n_cols, dtype=float)
    weight = 0.5 / _MAX_PER_SIDE

    for bar in decision_bars:
        row_score = score_values[bar]
        price_ok = np.isfinite(price_values[bar])
        score_ok = np.isfinite(row_score)

        desired = target.copy()
        missing_price = ~price_ok
        desired[missing_price] = 0.0

        held_long = target > 0.0
        held_short = target < 0.0
        exit_long = held_long & price_ok & score_ok & (row_score >= -_EXIT)
        exit_short = held_short & price_ok & score_ok & (row_score <= _EXIT)
        desired[exit_long] = 0.0
        desired[exit_short] = 0.0

        long_count = int(np.count_nonzero(desired > 0.0))
        short_count = int(np.count_nonzero(desired < 0.0))

        flat = (target == 0.0) & price_ok & score_ok
        long_candidates = np.flatnonzero(flat & (row_score <= -entry))
        short_candidates = np.flatnonzero(flat & (row_score >= entry))

        if long_count < _MAX_PER_SIDE and long_candidates.size:
            order = np.argsort(row_score[long_candidates], kind="stable")
            for position in order[: _MAX_PER_SIDE - long_count]:
                desired[long_candidates[position]] = weight

        if short_count < _MAX_PER_SIDE and short_candidates.size:
            order = np.argsort(-row_score[short_candidates], kind="stable")
            for position in order[: _MAX_PER_SIDE - short_count]:
                desired[short_candidates[position]] = -weight

        target[missing_price] = 0.0
        changed = desired != target
        if changed.any():
            output[bar, changed] = desired[changed]
        target = desired

    return pd.DataFrame(output, index=index, columns=columns)
