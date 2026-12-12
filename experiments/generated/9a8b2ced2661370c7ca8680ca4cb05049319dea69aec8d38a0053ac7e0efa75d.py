import numpy as np
import pandas as pd

PARAM_GRID = {"top_frac": [0.10], "min_buyers": [2]}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n = len(prices)
    if n == 0 or prices.shape[1] == 0 or not isinstance(features, dict):
        return out

    keys = ("insider_buy_value_90d", "insider_buyers_90d", "sec_total_assets")
    for key in keys:
        if key not in features or features[key] is None:
            return out
    buy_val_df = features["insider_buy_value_90d"]
    buyers_df = features["insider_buyers_90d"]
    assets_df = features["sec_total_assets"]
    if not all(isinstance(df, pd.DataFrame) for df in (buy_val_df, buyers_df, assets_df)):
        return out

    buy_val_df = buy_val_df.reindex(index=prices.index, columns=prices.columns)
    buyers_df = buyers_df.reindex(index=prices.index, columns=prices.columns)
    assets_df = assets_df.reindex(index=prices.index, columns=prices.columns)

    px = prices.to_numpy(dtype=float)
    bv = buy_val_df.to_numpy(dtype=float)
    nb = buyers_df.to_numpy(dtype=float)
    ta = assets_df.to_numpy(dtype=float)

    idx = pd.DatetimeIndex(prices.index)
    period = np.asarray(idx.year) * 12 + (np.asarray(idx.month) - 1)
    new_month = np.empty(n, dtype=bool)
    new_month[0] = True
    new_month[1:] = period[1:] != period[:-1]

    p = params if isinstance(params, dict) else {}
    top_frac = float(p.get("top_frac", 0.10))
    min_buyers = float(p.get("min_buyers", 2.0))

    for t in np.flatnonzero(new_month):
        if idx[t].year < 2016:
            continue

        target = np.zeros(prices.shape[1], dtype=float)
        valid = np.isfinite(px[t]) & (px[t] > 0) & np.isfinite(bv[t]) & np.isfinite(nb[t])
        if not np.any(valid):
            out.iloc[t] = target
            continue

        valid_pos = np.flatnonzero(valid)
        bv_t = bv[t, valid_pos]
        nb_t = nb[t, valid_pos]
        ta_t = ta[t, valid_pos]

        intensity = np.full(valid_pos.size, np.nan, dtype=float)
        has_assets = np.isfinite(ta_t) & (ta_t > 0)
        positive_buy = bv_t > 0
        intensity[positive_buy & has_assets] = bv_t[positive_buy & has_assets] / ta_t[positive_buy & has_assets]
        intensity[bv_t == 0] = 0.0

        zero_buy = (nb_t == 0) & (bv_t == 0)
        long_mask = (nb_t >= min_buyers) & positive_buy & np.isfinite(intensity)
        short_mask = zero_buy

        k = max(1, int(np.floor(top_frac * valid_pos.size)))

        long_local = np.array([], dtype=int)
        if np.any(long_mask):
            cand = np.flatnonzero(long_mask)
            inten_rank = pd.Series(intensity[cand]).rank(pct=True, method="average").to_numpy(dtype=float)
            buyer_rank = pd.Series(nb_t[cand]).rank(pct=True, method="average").to_numpy(dtype=float)
            score = 0.5 * inten_rank + 0.5 * buyer_rank
            order = np.argsort(-score, kind="mergesort")
            long_local = cand[order[: min(k, order.size)]]

        short_local = np.array([], dtype=int)
        if np.any(short_mask):
            cand = np.flatnonzero(short_mask)
            order = np.argsort(intensity[cand], kind="mergesort")
            short_local = cand[order[: min(k, order.size)]]

        if long_local.size > 0 and short_local.size > 0:
            target[valid_pos[long_local]] = 0.5 / long_local.size
            target[valid_pos[short_local]] = -0.5 / short_local.size
            gross = np.abs(target).sum()
            if gross > 1.0:
                target *= 0.999999 / gross

        out.iloc[t] = target

    return out
