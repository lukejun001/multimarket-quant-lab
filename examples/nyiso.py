"""Reproducible example — NYISO day-ahead vs real-time spread (a virtual bid) in Zone J, New York City, 2022-2023.

The tradable object is the spread for one delivery hour: +1 MW = buy day-ahead, sell real-time (a virtual load
bid; profit when real-time settles above day-ahead); -1 MW = the reverse (virtual supply). Nobody can buy and hold
a zone. Real-time is NYISO's own time-weighted / integrated hourly LBMP, the price a virtual position settles at.

Rule (fixed in advance, not tuned): for each local hour-of-day, take the side that the trailing 30-day average of
(real-time minus day-ahead) for that hour favours, 1 MW. The decision for delivery day D uses data only through
day D-2: day-ahead bids close at 05:00 on D-1, when D-1's real-time prices are not yet complete.
Compared with always-long, always-short and the same rule without the Rate Schedule 1 charge.

THIS IS RESEARCH ON PUBLISHED SETTLEMENT PRICES. Virtual bidding at NYISO needs registered market-participant
status and collateral, which an individual does not have, and it assumes every bid clears at the published price.

    python examples/nyiso.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread

INSTRUMENT = "nyiso:N.Y.C."
TZ = "America/New_York"
WINDOW = dict(start="2022-01-01T05:00", end="2024-01-01T05:00", interval="1h")    # local midnight to local midnight (EST = UTC-5)
LOOKBACK_DAYS, MIN_DAYS, DECISION_LAG_DAYS = 30, 15, 2
CAPITAL = 1_000_000.0


def virtual_quantities(curve: pd.DataFrame, tz: str = TZ, lookback_days: int = LOOKBACK_DAYS, min_days: int = MIN_DAYS,
                       lag_days: int = DECISION_LAG_DAYS) -> pd.Series:
    """MW per delivery hour: sign of the trailing mean (real_time - day_ahead) for that local hour-of-day, using
    delivery days up to and including D - lag_days only. Zero until `min_days` of history exist."""
    local = curve.index.tz_convert(tz)
    day = pd.DatetimeIndex(local.tz_localize(None).normalize())          # local delivery date of each row
    hour = np.asarray(local.hour)
    spread = (curve["real_time"] - curve["day_ahead"]).to_numpy(dtype=float)
    by_day = pd.Series(spread, index=pd.MultiIndex.from_arrays([day, hour])).groupby(level=[0, 1]).mean().unstack()
    days = pd.date_range(day.min(), day.max(), freq="D")
    by_day = by_day.reindex(index=days, columns=range(24))
    signal = by_day.rolling(lookback_days, min_periods=min_days).mean().shift(lag_days)   # row D sees days <= D - lag_days
    side = np.sign(signal).fillna(0.0).to_numpy()
    return pd.Series(side[days.get_indexer(day), hour], index=curve.index, name="quantity")


def spread_backtest(curve: pd.DataFrame, quantity: pd.Series, costs):
    return run_spread(curve["day_ahead"], curve["real_time"], quantity, costs, capital=CAPITAL, periods_per_year=8760.0)


def headline(result) -> dict:
    pnl = result.equity.diff()
    pnl.iloc[0] = result.equity.iloc[0] - CAPITAL
    m = result.metrics
    return {"total_pnl_usd": m["total_pnl"], "gross_pnl_usd": m["gross_pnl"], "mwh_traded": m["units_traded"], "pnl_per_mwh_usd": m["pnl_per_unit"],
            "hour_win_rate": m["period_win_rate"], "worst_hour_pnl_usd": m["worst_period_pnl"], "worst_hour_utc": pnl.idxmin().isoformat(),
            "fees_usd": result.costs["fees"], "ruined": m["ruined"]}


def main() -> dict:
    lab = Lab()
    curve = lab.history(INSTRUMENT, "curve", WINDOW["start"], WINDOW["end"], WINDOW["interval"])
    costs = lab.adapter("nyiso").cost_model(lab.instrument(INSTRUMENT))
    both = curve[["day_ahead", "real_time"]].notna().all(axis=1)
    quantity = virtual_quantities(curve)
    rule = spread_backtest(curve, quantity, costs)
    frictionless = spread_backtest(curve, quantity, ZERO)
    always_long = spread_backtest(curve, pd.Series(1.0, index=curve.index), costs)
    always_short = spread_backtest(curve, pd.Series(-1.0, index=curve.index), costs)
    spread = (curve["real_time"] - curve["day_ahead"])[both]
    manifest = curve.attrs.get("manifest", {})
    return {
        "market": "power", "engines": [rule.engine], "fidelity": rule.fidelity, "instrument": INSTRUMENT, "window": WINDOW,
        "rule": f"per local hour-of-day: sign of the trailing {LOOKBACK_DAYS}-day mean of (real-time - day-ahead), 1 MW, decided from data through D-{DECISION_LAG_DAYS}",
        "n_trades": rule.n_trades, "metrics": rule.metrics, "costs": rule.costs,
        "headline": headline(rule),
        "comparison": {"rule_net": headline(rule), "rule_without_schedule_1_charge": headline(frictionless),
                       "always_long_da_net": headline(always_long), "always_short_da_net": headline(always_short)},
        "price_facts": {"hours": int(len(curve)), "hours_with_both_prices": int(both.sum()),
                        "mean_day_ahead": float(curve["day_ahead"].mean()), "mean_real_time": float(curve["real_time"].mean()),
                        "mean_rt_minus_da": float(spread.mean()), "share_of_hours_rt_above_da": float((spread > 0).mean()),
                        "hours_with_negative_real_time": int((curve["real_time"] < 0).sum()), "max_real_time": float(curve["real_time"].max()),
                        "hours_long": int((quantity > 0).sum()), "hours_short": int((quantity < 0).sum()), "hours_flat": int((quantity == 0).sum())},
        "cost_model": costs.describe(),
        "limitation": "Research on public settlement prices: an individual cannot place virtual bids (NYISO market-participant registration and "
                      "collateral are required). Every bid is assumed to clear at the published price.",
        "data": [{k: manifest.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")}],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
