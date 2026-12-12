import numpy as np
import pandas as pd


PARAM_GRID = {"n_side": [1, 2]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    if features is None:
        return out
    cal = features.get("calendar")
    if cal is None or not isinstance(cal, pd.DataFrame):
        return out

    required = ["fomc_statement_out", "fomc_day", "minutes_to_close"]
    if any(c not in cal.columns for c in required):
        return out

    cal = cal.reindex(prices.index)
    n = len(prices)
    if n < 3 or prices.shape[1] == 0:
        return out

    if "session_first_bar" in cal.columns:
        sfb = pd.to_numeric(cal["session_first_bar"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        new_session = sfb > 0.0
        new_session[0] = True
    else:
        try:
            day = prices.index.normalize().to_numpy()
        except Exception:
            day = prices.index.to_numpy()
        new_session = np.r_[True, day[1:] != day[:-1]]
    session_id = np.cumsum(new_session)

    stmt_out = pd.to_numeric(cal["fomc_statement_out"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.0
    fomc_day = pd.to_numeric(cal["fomc_day"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.0
    prev_out = np.r_[False, stmt_out[:-1]]
    stmt_first = stmt_out & (~prev_out) & fomc_day

    sess = pd.Series(session_id, index=prices.index)
    has_stmt = pd.Series(stmt_first, index=prices.index)
    sess_any = has_stmt.groupby(sess).transform("any")
    sess_summary = sess_any.groupby(sess).first()
    prev_session_has = sess.map(sess_summary.shift(1)).fillna(False).astype(bool).to_numpy()

    mtc = pd.to_numeric(cal["minutes_to_close"], errors="coerce").to_numpy(dtype=float)
    exit_mask = prev_session_has & np.isfinite(mtc) & (mtc > 0.0) & (mtc <= 60.0)

    n_side = int(params.get("n_side", 1)) if params is not None else 1
    ret = prices / prices.shift(1) - 1.0

    entry_set = set()
    for t in np.flatnonzero(stmt_first):
        cur = prices.iloc[t].to_numpy(dtype=float)
        r = ret.iloc[t].to_numpy(dtype=float)
        valid = np.isfinite(cur) & np.isfinite(r)
        k = int(valid.sum())
        if k < 2:
            continue
        idx = np.flatnonzero(valid)
        order = idx[np.argsort(r[idx], kind="stable")]
        n_eff = min(n_side, k // 2)
        if n_eff < 1:
            continue
        w = np.zeros(prices.shape[1], dtype=float)
        w[order[:n_eff]] = 0.5 / n_eff
        w[order[-n_eff:]] = -0.5 / n_eff
        out.iloc[t, :] = w
        entry_set.add(int(t))

    for e in np.flatnonzero(exit_mask):
        if int(e) not in entry_set:
            out.iloc[e, :] = 0.0

    return out
