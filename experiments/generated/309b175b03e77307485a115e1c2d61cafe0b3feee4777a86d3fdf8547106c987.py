import numpy as np
import pandas as pd

PARAM_GRID = {}


def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out

    calendar = features.get("calendar") if isinstance(features, dict) else None
    if calendar is None or not hasattr(calendar, "columns"):
        return out
    if "trading_days_to_fomc" not in calendar.columns:
        return out

    to_fomc = pd.to_numeric(calendar["trading_days_to_fomc"], errors="coerce")
    to_fomc = to_fomc.reindex(prices.index).to_numpy(dtype=float)

    cols = list(prices.columns)
    legs = [
        ("yahoo:EURUSD=X", 1.0),
        ("yahoo:GBPUSD=X", 1.0),
        ("yahoo:AUDUSD=X", 1.0),
        ("yahoo:NZDUSD=X", 1.0),
        ("yahoo:JPY=X", -1.0),
        ("yahoo:CAD=X", -1.0),
        ("yahoo:CHF=X", -1.0),
    ]

    leg_cols = []
    leg_signs = []
    for name, sign in legs:
        if name in cols:
            leg_cols.append(cols.index(name))
            leg_signs.append(sign)

    if not leg_cols:
        return out

    leg_cols = np.asarray(leg_cols, dtype=int)
    leg_signs = np.asarray(leg_signs, dtype=float)

    returns = prices / prices.shift(1) - 1.0
    vol = returns.rolling(window=20, min_periods=5).std()

    entry = np.isfinite(to_fomc) & (to_fomc == 2)
    exit_ = np.isfinite(to_fomc) & (to_fomc == 1)

    for t in np.flatnonzero(entry):
        price_row = prices.iloc[t].to_numpy(dtype=float)
        vol_row = vol.iloc[t].to_numpy(dtype=float)
        priced = np.isfinite(price_row[leg_cols])
        active_cols = leg_cols[priced]

        if active_cols.size:
            out.iloc[t, active_cols] = 0.0

        ok = priced & np.isfinite(vol_row[leg_cols]) & (vol_row[leg_cols] > 0)
        if not ok.any():
            continue

        chosen = leg_cols[ok]
        inv_vol = 1.0 / vol_row[chosen]
        raw = leg_signs[ok] * inv_vol
        gross = np.abs(raw).sum()

        if not np.isfinite(gross) or gross <= 0:
            continue

        out.iloc[t, chosen] = raw / gross

    for t in np.flatnonzero(exit_):
        price_row = prices.iloc[t].to_numpy(dtype=float)
        priced = np.isfinite(price_row[leg_cols])
        active_cols = leg_cols[priced]
        if active_cols.size:
            out.iloc[t, active_cols] = 0.0

    return out
