import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if features is None:
        return out

    calendar = features.get("calendar")
    if not isinstance(calendar, pd.DataFrame):
        return out
    if "fomc_day" not in calendar.columns or "trading_days_to_fomc" not in calendar.columns:
        return out

    n = len(prices)
    if n == 0 or len(prices.columns) == 0:
        return out

    calendar = calendar.reindex(prices.index)
    fomc_day = pd.to_numeric(calendar["fomc_day"], errors="coerce").to_numpy(dtype=float)
    days_to_fomc = pd.to_numeric(
        calendar["trading_days_to_fomc"], errors="coerce"
    ).to_numpy(dtype=float)

    decision = (fomc_day == 1.0) | (days_to_fomc == 0.0)
    bar = np.arange(n, dtype=np.int64)
    last_decision = np.maximum.accumulate(np.where(decision, bar, -1))

    held_bar = bar + 2
    near_decision = (
        np.isfinite(days_to_fomc)
        & (days_to_fomc >= 0.0)
        & (days_to_fomc <= 2.0)
    )

    anchor = np.full(n, -2, dtype=np.int64)
    if near_decision.any():
        offset = np.rint(days_to_fomc[near_decision]).astype(np.int64)
        anchor[near_decision] = bar[near_decision] + offset - 1

    has_last = (~near_decision) & (last_decision >= 0)
    anchor[has_last] = last_decision[has_last] - 1

    valid = near_decision | has_last
    target = np.zeros(n, dtype=float)
    if valid.any():
        week = np.floor_divide(held_bar[valid] - anchor[valid], 5)
        target[valid] = np.where((week % 2) == 0, 1.0, 0.0)

    changed = np.empty(n, dtype=bool)
    changed[0] = target[0] != 0.0
    if n > 1:
        changed[1:] = target[1:] != target[:-1]

    if changed.any():
        weight = 1.0 / len(prices.columns)
        out.iloc[changed, :] = target[changed][:, None] * weight

    return out
