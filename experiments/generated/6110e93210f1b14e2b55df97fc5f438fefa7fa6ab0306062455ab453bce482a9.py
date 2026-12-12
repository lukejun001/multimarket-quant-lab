import numpy as np
import pandas as pd

PARAM_GRID = {
    "top_n": [2, 3],
    "min_prior_years": [4, 7],
}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    if len(prices.index) == 0 or len(prices.columns) == 0:
        return out

    top_n = int(params["top_n"])
    min_prior_years = int(params["min_prior_years"])

    idx = prices.index
    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
    new_month = np.r_[False, months[1:] != months[:-1]]

    cols = list(prices.columns)
    col_pos = {c: j for j, c in enumerate(cols)}

    monthly_last = prices.groupby([idx.year, idx.month]).last()
    monthly_ret = monthly_last.pct_change(fill_method=None)
    m_years = monthly_ret.index.get_level_values(0).to_numpy()
    m_months = monthly_ret.index.get_level_values(1).to_numpy()

    for t in np.flatnonzero(new_month):
        target_month = int(months[t])
        target_year = int(years[t])

        current = prices.iloc[t].to_numpy(dtype=float)
        has_price = np.isfinite(current)

        row = np.full(len(cols), np.nan, dtype=float)
        row[has_price] = 0.0

        same_month = (m_months == target_month) & (m_years < target_year)
        season = monthly_ret[same_month]

        scores = {}
        if len(season) > 0:
            for c in cols:
                if not has_price[col_pos[c]]:
                    continue
                vals = season[c].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size >= min_prior_years:
                    scores[c] = float(vals.mean())

        if len(scores) >= 2 * top_n:
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            weight = 0.5 / top_n
            for c, _ in ranked[:top_n]:
                row[col_pos[c]] = weight
            for c, _ in ranked[-top_n:]:
                row[col_pos[c]] = -weight

        out.iloc[t] = row

    return out
