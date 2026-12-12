"""Dollar-cycle conditioned EM-versus-DM spread.

Hypothesis: trailing momentum of the dollar index is a slow macro state
variable that negatively predicts the subsequent EEM-EFA spread (dollar-
denominated EM debt + commodity-heavy EM earnings). Long EEM / short EFA
when trailing dollar momentum is sufficiently negative, reversed when it is
sufficiently positive, flat inside a deadband. Explicit targets are emitted
only on bars where the desired state changes; every other bar returns NaN
(hold), so turnover is limited to state flips. Only information observed at
or before the current bar is used (publication-lagged context, causal
shift/ffill), so weights are prefix-stable.
"""

import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [42, 63], "deadband": [0.0, 0.02]}  # 4 trials


def _find_column(columns, ticker):
    """Return the prices column whose ticker (text after ':') matches."""
    want = str(ticker).strip().upper()
    for c in columns:
        tail = str(c).split(":")[-1].strip().upper()
        if tail == want:
            return c
    return None


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)

    # ---- macro input: publication-lagged dollar index from the context panel ----
    ctx = features.get("context") if isinstance(features, dict) else None
    if not isinstance(ctx, pd.DataFrame) or "dollar_index" not in ctx.columns:
        return out  # no dollar data -> hold everything

    eem_col = _find_column(prices.columns, "EEM")
    efa_col = _find_column(prices.columns, "EFA")
    if eem_col is None or efa_col is None:
        return out  # universe does not contain the pair -> hold everything

    lookback = max(1, int(params.get("lookback", 63)))
    deadband = float(params.get("deadband", 0.0))

    dx = pd.to_numeric(ctx["dollar_index"], errors="coerce").dropna()
    if dx.empty:
        return out
    dx = dx[~dx.index.duplicated(keep="last")].sort_index()

    # Align the daily macro series onto the price bars using only values
    # stamped at or before each bar (causal forward fill, no backfill).
    try:
        dx_al = dx.reindex(prices.index).ffill()
    except (TypeError, ValueError):
        return out  # incompatible indices -> hold rather than risk leakage

    mom = (dx_al / dx_al.shift(lookback) - 1.0).to_numpy(dtype=float)

    eem_px = prices[eem_col].to_numpy(dtype=float)
    efa_px = prices[efa_col].to_numpy(dtype=float)
    eem_i = prices.columns.get_loc(eem_col)
    efa_i = prices.columns.get_loc(efa_col)

    w = out.to_numpy(copy=True)
    prev_s = 0  # the book starts flat

    for t in range(len(mom)):
        m = mom[t]
        if not np.isfinite(m):
            continue  # missing macro input -> NaN (hold)
        if m < -deadband:
            s = 1  # dollar falling -> long EM, short DM
        elif m > deadband:
            s = -1  # dollar rising -> short EM, long DM
        else:
            s = 0  # inside deadband -> flat
        if s == prev_s:
            continue  # no state change -> NaN (hold, no rebalancing turnover)
        if not (np.isfinite(eem_px[t]) and np.isfinite(efa_px[t])):
            continue  # a leg has no price this bar; retry on the next bar
        if s == 1:
            w[t, eem_i] = 0.5
            w[t, efa_i] = -0.5
        elif s == -1:
            w[t, eem_i] = -0.5
            w[t, efa_i] = 0.5
        else:
            w[t, eem_i] = 0.0
            w[t, efa_i] = 0.0
        prev_s = s

    return pd.DataFrame(w, index=prices.index, columns=prices.columns)
