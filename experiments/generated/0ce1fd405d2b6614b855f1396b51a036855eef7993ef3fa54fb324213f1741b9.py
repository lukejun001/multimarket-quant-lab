import numpy as np
import pandas as pd

PARAM_GRID = {
    "lookback": [10, 20],
    "k_entry": [1.75, 2.25],
    "k_exit": [0.4],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if features is None or "calendar" not in features:
        return out
    cal = features.get("calendar")
    if cal is None:
        return out
    if not cal.index.equals(prices.index):
        cal = cal.reindex(prices.index)
    if "session_first_bar" not in cal.columns or "session_last_bar" not in cal.columns:
        return out

    cols = list(prices.columns)

    def base(c):
        return str(c).split(":")[-1].upper()

    bases = [base(c) for c in cols]
    spy_hits = [i for i, b in enumerate(bases) if b == "SPY"]
    if not spy_hits:
        return out
    spy_i = spy_hits[0]

    sector_names = {"XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"}
    sector_i = np.array([i for i, b in enumerate(bases) if b in sector_names], dtype=int)
    if len(sector_i) < 7:
        return out

    pv = prices.to_numpy(dtype=float)
    n = pv.shape[0]
    if n == 0:
        return out

    fb = pd.to_numeric(cal["session_first_bar"], errors="coerce").fillna(0).to_numpy() == 1
    lb = pd.to_numeric(cal["session_last_bar"], errors="coerce").fillna(0).to_numpy() == 1

    if "minutes_since_open" in cal.columns:
        mins = pd.to_numeric(cal["minutes_since_open"], errors="coerce").to_numpy(dtype=float)
    else:
        mins = None

    if "minutes_to_close" in cal.columns:
        mtc = pd.to_numeric(cal["minutes_to_close"], errors="coerce").to_numpy(dtype=float)
    else:
        mtc = None

    starts = np.flatnonzero(fb)
    if len(starts) == 0:
        return out

    lookback = int(params["lookback"])
    k_entry = float(params["k_entry"])
    k_exit = float(params["k_exit"])
    bar_len = 60.0

    segments = []
    for k, s in enumerate(starts):
        stop = int(starts[k + 1]) if k + 1 < len(starts) else n
        pos = np.flatnonzero(lb[s:stop])
        end = int(s + pos[-1]) if len(pos) else None
        segments.append((int(s), stop, end))

    eod_rates = []
    last_session_len = None

    for s, stop, end in segments:
        open_row = pv[s]
        active = False
        traded = False
        sess_len = last_session_len if mtc is None else None

        for t in range(s, stop):
            if mins is not None:
                m_t = mins[t]
            else:
                m_t = float((t - s + 1) * 60.0)
            m_ok = np.isfinite(m_t) and m_t > 0

            if mtc is not None:
                mtc_t = mtc[t]
            elif sess_len is not None:
                mtc_t = sess_len - m_t
            else:
                mtc_t = np.nan

            near_close = bool(np.isfinite(mtc_t) and mtc_t <= bar_len)

            p_t = pv[t]
            spy_ok = (
                np.isfinite(p_t[spy_i])
                and np.isfinite(open_row[spy_i])
                and p_t[spy_i] > 0
                and open_row[spy_i] > 0
            )

            live = []
            ok = False
            rate = np.nan

            if spy_ok:
                spy_ret = np.log(p_t[spy_i] / open_row[spy_i])
                for j in sector_i:
                    if (
                        np.isfinite(p_t[j])
                        and np.isfinite(open_row[j])
                        and p_t[j] > 0
                        and open_row[j] > 0
                    ):
                        live.append(int(j))
                if len(live) >= 7:
                    ok = True
                    rets = np.array([np.log(p_t[j] / open_row[j]) for j in live], dtype=float)
                    dev = spy_ret - rets.mean()
                    if m_ok:
                        rate = dev / np.sqrt(m_t)

            z = np.nan
            if np.isfinite(rate) and len(eod_rates) >= 5:
                ref = np.array(eod_rates[-lookback:], dtype=float)
                ref = ref[np.isfinite(ref)]
                if len(ref) >= 5:
                    mu = ref.mean()
                    sdv = ref.std()
                    if sdv > 1e-8:
                        z = (rate - mu) / sdv

            if active:
                if near_close or (np.isfinite(z) and abs(z) < k_exit):
                    out.iloc[t, :] = 0.0
                    active = False
            else:
                if (
                    not traded
                    and not near_close
                    and ok
                    and m_ok
                    and np.isfinite(z)
                    and abs(z) > k_entry
                ):
                    sign = 1.0 if z > 0 else -1.0
                    nlive = len(live)
                    out.iloc[t, :] = 0.0
                    out.iloc[t, spy_i] = -0.45 * sign
                    wsec = (0.45 * sign) / nlive
                    for j in live:
                        out.iloc[t, j] = wsec
                    active = True
                    traded = True

        if mins is not None and stop > s:
            seg_m = mins[s:stop]
            seg_m = seg_m[np.isfinite(seg_m)]
            if len(seg_m):
                last_session_len = float(seg_m.max())

        if end is not None:
            if mins is not None:
                me = mins[end]
            else:
                me = float((end - s + 1) * 60.0)
            p_e = pv[end]
            if (
                np.isfinite(p_e[spy_i])
                and np.isfinite(open_row[spy_i])
                and p_e[spy_i] > 0
                and open_row[spy_i] > 0
                and np.isfinite(me)
                and me > 0
            ):
                spy_ret_e = np.log(p_e[spy_i] / open_row[spy_i])
                live_e = [
                    j
                    for j in sector_i
                    if (
                        np.isfinite(p_e[j])
                        and np.isfinite(open_row[j])
                        and p_e[j] > 0
                        and open_row[j] > 0
                    )
                ]
                if len(live_e) >= 7:
                    be = np.mean([np.log(p_e[j] / open_row[j]) for j in live_e])
                    eod_rates.append((spy_ret_e - be) / np.sqrt(me))

    return out
