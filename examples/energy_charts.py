"""Reproducible example — battery arbitrage on the German day-ahead curve (DE-LU, 2019-2025, Energy-Charts / SMARD).

A 1 MW / 2 MWh battery does one cycle a day: it charges in two hours and discharges in two later hours of the same
delivery day (CET/CEST). The hours must be bid into the auction the day before, so:

  * NO LOOK-AHEAD: the hours for day D are chosen on a forecast built only from the four previous same weekdays
    (D-7, D-14, D-21, D-28: the mean price of each local hour). All of those were published long before D's auction.
    The position is then settled at D's real prices.
  * PERFECT FORESIGHT: the same rule applied to D's real prices. This is an UPPER BOUND that cannot be achieved; it is
    shown only to say how much of the available spread the simple forecast captures.

The hours are the best "charge first, discharge later" split of the day: for every split hour, the cheapest N hours
before it against the dearest N hours from it on. All charging therefore precedes all discharging, so the state of
charge is always feasible and the battery starts and ends each day empty.

Mapping to `run_spread` (one row per delivery day, one column per paired MWh):
    entry    = price of the k-th charge hour            (EUR paid per MWh bought)
    settle   = efficiency x price of the k-th discharge hour   (EUR received for what is left of that MWh)
    quantity = 1 MWh
so a row's profit is the day's round trip, and win rate / worst period mean "share of profitable days" / "worst
day-pair". Costs per paired MWh: the adapter's exchange + clearing fee on the 1 MWh bought and on the `efficiency` MWh
sold, plus a degradation charge per MWh charged. (The alternative mapping, hourly signed quantities against a zero
reference price, charges fees identically but makes every charging hour a "loss", so per-period statistics mean nothing.)

ASSUMPTIONS, not facts: 85 % round-trip efficiency, EUR 5 of degradation per MWh charged, the battery is a price-taker,
and no grid fees, levies, taxes, imbalance or capex. Days with 23 or 25 hours (clock changes) and days with missing
hours are not traded. Parameters are fixed; nothing here was tuned.

    python examples/energy_charts.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread

SYMBOL = "DE-LU"
WINDOW = dict(start="2019-01-01", end="2026-01-01", interval="1h")   # hourly; quarter-hours are averaged after 2025-10-01
MARKET_TZ = "Europe/Berlin"
HOURS = 2                 # MWh of storage per MW: charge 2 hours, discharge 2 hours
EFFICIENCY = 0.85         # round trip (assumption)
DEGRADATION = 5.0         # EUR per MWh charged (assumption)
LOOKBACK_WEEKS = 4        # same weekday, previous four weeks
CAPITAL = 500_000.0       # EUR; only scales percentage figures (rough cost of such a battery, an assumption)


def day_matrix(hourly: pd.DataFrame) -> pd.DataFrame:
    """Delivery days x local hour 0..23 of real prices. Days without exactly 24 distinct hours are left out (NaN row)."""
    local = hourly["day_ahead"].tz_convert(MARKET_TZ)
    frame = pd.DataFrame({"day": local.index.tz_localize(None).normalize(), "hour": local.index.hour, "price": local.to_numpy()})
    stats = frame.groupby("day")["hour"].agg(["size", "nunique"])
    full = stats.index[(stats["size"] == 24) & (stats["nunique"] == 24)]
    matrix = frame[frame["day"].isin(full)].pivot(index="day", columns="hour", values="price")
    return matrix.reindex(pd.date_range(frame["day"].min(), frame["day"].max(), freq="D"))


def forecast_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Row D = mean of rows D-7, D-14, ... (same weekday). Uses only days strictly before D."""
    past = pd.concat([matrix.shift(7 * k) for k in range(1, LOOKBACK_WEEKS + 1)])
    return past.groupby(level=0).mean()


def choose_hours(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best charge-then-discharge split of one day: (charge hours, discharge hours), each sorted in time."""
    best, pick = -np.inf, None
    for split in range(HOURS, len(prices) - HOURS + 1):
        charge = np.sort(np.argsort(prices[:split], kind="stable")[:HOURS])
        discharge = np.sort(split + np.argsort(-prices[split:], kind="stable")[:HOURS])
        value = EFFICIENCY * prices[discharge].sum() - prices[charge].sum()
        if value > best:
            best, pick = value, (charge, discharge)
    return pick


def legs(decide_on: pd.DataFrame, actual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """entry, settle, quantity (one column per paired MWh) and the chosen hours, for days where both rows are complete."""
    days = [d for d in actual.index if actual.loc[d].notna().all() and decide_on.loc[d].notna().all()]
    entry, settle, hours = [], [], []
    for day in days:
        charge, discharge = choose_hours(decide_on.loc[day].to_numpy(dtype=float))
        real = actual.loc[day].to_numpy(dtype=float)
        entry.append(real[charge])
        settle.append(EFFICIENCY * real[discharge])
        hours.append(np.concatenate([charge, discharge]))
    index = pd.DatetimeIndex(days).tz_localize(MARKET_TZ).tz_convert("UTC").rename("ts")     # start of the local delivery day
    cols = [f"mwh_{k + 1}" for k in range(HOURS)]
    entry, settle = pd.DataFrame(entry, index=index, columns=cols), pd.DataFrame(settle, index=index, columns=cols)
    chosen = pd.DataFrame(hours, index=index, columns=[f"charge_{k + 1}" for k in range(HOURS)] + [f"discharge_{k + 1}" for k in range(HOURS)])
    return entry, settle, pd.DataFrame(1.0, index=index, columns=cols), chosen


def _brief(result) -> dict:
    m = result.metrics
    return {"total_pnl_eur": round(m["total_pnl"], 0), "pnl_per_mwh_charged_eur": round(m["pnl_per_unit"], 2), "mwh_charged": m["units_traded"],
            "share_of_profitable_days": round(m["period_win_rate"], 4), "worst_day_pair_eur": round(m["worst_period_pnl"], 2),
            "fees_and_degradation_eur": round(result.costs["fees"], 0)}


def main() -> dict:
    adapter = adapters.get("energy_charts")
    instrument = adapter.instrument(SYMBOL)
    hourly = adapter.history(SYMBOL, "curve", **WINDOW)
    actual = day_matrix(hourly)
    forecast = forecast_matrix(actual)
    exchange = adapter.cost_model(instrument)
    per_pair = exchange.fee_per_unit * (1.0 + EFFICIENCY) + DEGRADATION        # fee on the MWh bought and on the MWh sold, plus wear
    costs = exchange.with_(fee_per_unit=per_pair, notes=exchange.notes + f" Example: per paired MWh = fee x (1 + {EFFICIENCY}) + EUR {DEGRADATION} degradation (assumption).")

    entry, settle, quantity, chosen = legs(forecast, actual)
    net = run_spread(entry, settle, quantity, costs, capital=CAPITAL, periods_per_year=365.0, meta={"rule": "same weekday, trailing 4 weeks"})
    free = run_spread(entry, settle, quantity, ZERO, capital=CAPITAL, periods_per_year=365.0)
    # Upper bound: hours chosen on the day's own prices, restricted to the same days so the two are comparable.
    p_entry, p_settle, p_quantity, _ = legs(actual[forecast.notna().all(axis=1)].reindex(actual.index), actual)
    perfect = run_spread(p_entry, p_settle, p_quantity, costs, capital=CAPITAL, periods_per_year=365.0)

    daily = net.equity.diff().fillna(net.equity.iloc[0] - CAPITAL)
    by_year = daily.groupby(daily.index.tz_convert(MARKET_TZ).year).sum()
    perfect_daily = perfect.equity.diff().fillna(perfect.equity.iloc[0] - CAPITAL)
    perfect_by_year = perfect_daily.groupby(perfect_daily.index.tz_convert(MARKET_TZ).year).sum()
    manifest = hourly.attrs["manifest"]
    local = hourly["day_ahead"].tz_convert(MARKET_TZ)
    return {
        "market": "power", "engines": [net.engine], "fidelity": net.fidelity, "instrument": instrument.id, "window": WINDOW,
        "rows": int(len(hourly)), "license": instrument.meta["license"], "attribution": instrument.meta["attribution"],
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "assumptions": {"battery": f"1 MW / {HOURS} MWh, one cycle a day", "round_trip_efficiency": EFFICIENCY, "degradation_eur_per_mwh_charged": DEGRADATION,
                        "exchange_and_clearing_fee_eur_per_mwh_per_leg": exchange.fee_per_unit, "cost_per_paired_mwh_eur": round(per_pair, 4),
                        "capital_eur": CAPITAL, "not_modelled": "grid fees, levies, taxes, imbalance, capex, market access (licensed participants only)"},
        "comparison": {
            "no_look_ahead_net": _brief(net),
            "no_look_ahead_no_fees_no_degradation": _brief(free),
            "perfect_foresight_net_UPPER_BOUND_NOT_ACHIEVABLE": _brief(perfect),
            "share_of_upper_bound_captured": round(net.metrics["total_pnl"] / perfect.metrics["total_pnl"], 4) if perfect.metrics["total_pnl"] else None,
        },
        "pnl_eur_by_year": {int(y): {"no_look_ahead_net": round(float(v), 0), "perfect_foresight_net_NOT_ACHIEVABLE": round(float(perfect_by_year.get(y, 0.0)), 0)}
                            for y, v in by_year.items()},
        "days": {"traded": int(len(entry)), "in_window": int(actual.shape[0]), "skipped_clock_change_or_incomplete": int(actual.isna().any(axis=1).sum()),
                 "most_common_charge_hours_local": [int(h) for h in pd.concat([chosen[c] for c in chosen.columns if c.startswith("charge")]).value_counts().index[:3]],
                 "most_common_discharge_hours_local": [int(h) for h in pd.concat([chosen[c] for c in chosen.columns if c.startswith("discharge")]).value_counts().index[:3]]},
        "price_facts": {"hours_below_zero": int((local < 0).sum()), "min_eur_mwh": float(local.min()), "max_eur_mwh": float(local.max()),
                        "mean_2020": round(float(local["2020-01-01":"2020-12-31"].mean()), 2), "mean_aug_2022": round(float(local["2022-08-01":"2022-08-31"].mean()), 2)},
        "data": [{k: manifest.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")}],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
