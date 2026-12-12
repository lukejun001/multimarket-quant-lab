import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback_days": [10, 20],
    "band_mult": [1.0, 1.5],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if features is None:
        return out

    cal = features.get("calendar")
    open_df = features.get("open")
    if cal is None or open_df is None:
        return out

    need = ["session_first_bar", "session_last_bar",
            "minutes_since_open", "minutes_to_close"]
    if any(name not in cal.columns for name in need):
        return out

    cal = cal.reindex(prices.index)
    open_df = open_df.reindex(index=prices.index, columns=prices.columns)

    first_raw = cal["session_first_bar"].to_numpy(dtype=float)
    first = np.isfinite(first_raw) & (first_raw > 0.5)
    ms_open = cal["minutes_since_open"].to_numpy(dtype=float)
    ms_close = cal["minutes_to_close"].to_numpy(dtype=float)

    session_id = np.cumsum(first)
    n = len(prices)

    L = int(params["lookback_days"])
    m = float(params["band_mult"])

    for jcol, col in enumerate(prices.columns):
        price = prices[col].to_numpy(dtype=float)
        op = open_df[col].to_numpy(dtype=float)

        sess_open = pd.Series(np.where(first, op, np.nan)).ffill().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            r = price / sess_open - 1.0
        r[~np.isfinite(r)] = np.nan

        tmp = pd.DataFrame({
            "sid": session_id,
            "slot": ms_open,
            "absr": np.abs(r),
        })
        tmp = tmp[(tmp["sid"] > 0) & tmp["slot"].notna() & tmp["absr"].notna()]
        if tmp.empty:
            continue

        piv = tmp.pivot_table(index="sid", columns="slot",
                              values="absr", aggfunc="mean")
        band_mat = piv.shift(1).rolling(window=L, min_periods=5).mean()

        band_vals = np.full(n, np.nan)
        if not band_mat.empty:
            stacked = band_mat.stack()
            keys = pd.MultiIndex.from_arrays([session_id, ms_open])
            try:
                band_vals = stacked.reindex(keys).to_numpy(dtype=float)
            except Exception:
                row_pos = {s: i for i, s in enumerate(band_mat.index)}
                col_pos = {k: j for j, k in enumerate(band_mat.columns)}
                b_arr = band_mat.to_numpy(dtype=float)
                for i in range(n):
                    s = session_id[i]
                    k = ms_open[i]
                    if s in row_pos and k in col_pos:
                        band_vals[i] = b_arr[row_pos[s], col_pos[k]]

        w = np.full(n, np.nan)
        pos = 0
        entered = False
        current_sid = 0

        for i in range(n):
            s = session_id[i]
            if s == 0:
                continue
            if s != current_sid:
                current_sid = s
                pos = 0
                entered = False
            if not np.isfinite(price[i]):
                continue

            bt = band_vals[i]
            rt = r[i]
            mc = ms_close[i]

            if pos != 0 and np.isfinite(mc) and 0.0 < mc <= 20.0:
                w[i] = 0.0
                pos = 0
                continue

            if pos != 0 and np.isfinite(bt) and np.isfinite(rt):
                if pos == 1 and rt < bt:
                    w[i] = 0.0
                    pos = 0
                elif pos == -1 and rt > -bt:
                    w[i] = 0.0
                    pos = 0

            if pos == 0 and not entered and np.isfinite(mc) and mc > 45.0:
                if i > 0 and session_id[i - 1] == s:
                    rt_prev = r[i - 1]
                    bt_prev = band_vals[i - 1]
                    if (np.isfinite(rt) and np.isfinite(bt)
                            and np.isfinite(rt_prev) and np.isfinite(bt_prev)):
                        if rt_prev <= m * bt_prev and rt > m * bt:
                            w[i] = 1.0 / 3.0
                            pos = 1
                            entered = True
                        elif rt_prev >= -m * bt_prev and rt < -m * bt:
                            w[i] = -1.0 / 3.0
                            pos = -1
                            entered = True

        out.iloc[:, jcol] = w

    return out
