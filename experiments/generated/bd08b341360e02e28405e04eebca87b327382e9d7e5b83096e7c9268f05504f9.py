import numpy as np
import pandas as pd

PARAM_GRID = {
    "min_years": [2, 3],
    "min_spread": [1.0, 1.5, 2.0],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    n_bars, n_cols = prices.shape
    if n_bars == 0 or n_cols == 0:
        return out

    min_years = int(params["min_years"])
    min_spread = float(params["min_spread"])

    px = prices.astype(float)
    rets = px / px.shift(1) - 1.0

    idx = px.index
    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    px_values = px.to_numpy(dtype=float)
    ret_values = rets.to_numpy(dtype=float)

    for t in np.flatnonzero(new_month):
        cur_year = int(years[t])
        cur_month = int(months[t])

        live = np.isfinite(px_values[t])
        if live.sum() < 2:
            out.iloc[t] = 0.0
            continue

        prior = ret_values[:t].ravel()
        prior = prior[np.isfinite(prior)]
        if prior.size < 2:
            out.iloc[t] = 0.0
            continue
        uncond_mean = float(prior.mean())

        prior_months = (months[:t] == cur_month) & (years[:t] < cur_year)
        prior_years = years[:t][prior_months]
        month_rets = ret_values[:t][prior_months]

        tstats = np.full(n_cols, np.nan)
        for j in range(n_cols):
            if not live[j]:
                continue
            col = month_rets[:, j]
            ok = np.isfinite(col)
            n_obs = int(ok.sum())
            if n_obs < 2:
                continue
            n_yrs = len(np.unique(prior_years[ok]))
            if n_yrs < min_years:
                continue
            r = col[ok]
            sd = float(r.std(ddof=1))
            if not np.isfinite(sd) or sd <= 0.0:
                continue
            tstats[j] = (float(r.mean()) - uncond_mean) / (sd / np.sqrt(n_obs))

        valid = np.isfinite(tstats)
        if valid.sum() < 2:
            out.iloc[t] = 0.0
            continue

        hi = int(np.argmax(np.where(valid, tstats, -np.inf)))
        lo = int(np.argmin(np.where(valid, tstats, np.inf)))
        spread = tstats[hi] - tstats[lo]
        if spread >= min_spread:
            out.iloc[t, hi] = 0.5
            out.iloc[t, lo] = -0.5
        else:
            out.iloc[t] = 0.0

    return out
