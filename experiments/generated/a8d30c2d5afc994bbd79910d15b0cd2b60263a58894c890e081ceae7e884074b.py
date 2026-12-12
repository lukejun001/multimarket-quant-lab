import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [21, 63]}


def _find_column(columns, token):
    for column in columns:
        if token in str(column).upper():
            return column
    return None


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if len(prices.index) == 0 or len(prices.columns) == 0:
        return out
    if features is None:
        return out

    nq = _find_column(prices.columns, "NQ")
    es = _find_column(prices.columns, "ES")
    if nq is None or es is None or nq == es:
        return out

    context = features.get("context")
    if not isinstance(context, pd.DataFrame) or context.empty:
        return out

    level = None
    for name in ("real_yield_10y", "us10y_yield", "yield_curve_10y_2y"):
        if name in context.columns:
            level = pd.to_numeric(context[name], errors="coerce")
            break
    if level is None:
        return out

    try:
        level = level.reindex(prices.index, method="ffill")
    except (TypeError, ValueError):
        return out

    lookback = int(params["lookback"])
    change = level - level.shift(lookback)

    months = prices.index.month.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    nq_loc = prices.columns.get_loc(nq)
    es_loc = prices.columns.get_loc(es)

    for t in np.flatnonzero(new_month):
        out.iloc[t] = 0.0

        dy = change.iloc[t]
        if pd.isna(dy):
            continue
        if not (np.isfinite(prices.iloc[t, nq_loc]) and np.isfinite(prices.iloc[t, es_loc])):
            continue

        if dy < 0:
            out.iloc[t, nq_loc] = 0.5
            out.iloc[t, es_loc] = -0.5
        elif dy > 0:
            out.iloc[t, nq_loc] = -0.5
            out.iloc[t, es_loc] = 0.5

    return out
