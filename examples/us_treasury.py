"""Reproducible example - actual US Treasury notes, by CUSIP, on Treasury's official end-of-day prices, 2022.

Window: 2022-03-01 to 2022-10-31, the fastest rise in yields in forty years and the start of the 2s10s inversion.
About 170 trading dates are used; each is ONE request to the FedInvest web form (throttled to 1.2 s), made once and
then cached - the first run takes a few minutes, later runs make no FedInvest request. Nothing here was tuned.

  (a) Buy and hold one specific security for the second quarter of 2022: the 10-year note that was on the run on
      2022-03-31. Its total return (clean price change + accrued interest + coupons) is compared with the textbook
      estimate: minus modified duration times the change in the official 10-year par yield, plus carry.
  (b) A rule with no parameters: each day hold the note with the higher yield - the on-the-run 10-year note while the
      curve slopes up (10-year par yield above the 2-year), the on-the-run 2-year note while it is inverted. The
      slope is the one published for day t; the engine trades it at the close of day t+1. The two notes are
      re-selected on the first trading day of each month from that day's information only, so the position rolls
      into new issues and pays for it. Compared with always holding either note, and with the frictionless run.

Prices are evaluated closing prices, not executable quotes, and carry no volume: no liquidity limit is applied.

    python examples/us_treasury.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import Lab
from mqlab.adapters.us_treasury import modified_duration, yield_from_price
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

START, END = "2022-03-01", "2022-11-01"
QUARTER = ("2022-03-31", "2022-06-30")
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def day(date: str) -> pd.Timestamp:
    return pd.Timestamp(date, tz="UTC")


def main() -> dict:
    lab = Lab()
    ust = lab.adapter("us_treasury")
    curve = lab.history("us_treasury:PAR_CURVE", "curve", "2022-01-01", "2023-01-01")
    sessions = curve.index[(curve.index >= day(START)) & (curve.index < day(END))]
    month_starts = sessions.to_series().groupby([sessions.year, sessions.month]).first()

    # ---- the securities: on-the-run 2-year and 10-year notes, chosen on the first trading day of each month ----
    picks = {d: {"2Y": ust.on_the_run(d, "2-Year"), "10Y": ust.on_the_run(d, "10-Year")} for d in month_starts}
    symbols = sorted({c for pair in picks.values() for c in pair.values()})
    ids = [f"us_treasury:{s}" for s in symbols]
    total_return_index = lab.panel(ids, START, END, "1d", "close_tr")           # coupons and accrued interest included
    days = total_return_index.index
    instruments = {i: ust.instrument(i.split(":", 1)[1]) for i in ids}
    conservative = {i: ust.cost_model(inst) for i, inst in instruments.items()}                 # off-the-run spreads (the adapter's default)
    tight = {i: ust.cost_model(inst, on_the_run=True) for i, inst in instruments.items()}

    slope = (curve["10Y"] - curve["2Y"]).reindex(days, method="ffill")      # the last PUBLISHED slope on each price date
    current = pd.Series([picks[max(p for p in picks if p <= d)] for d in days], index=days)

    def weights(choose) -> pd.DataFrame:
        w = pd.DataFrame(0.0, index=days, columns=ids)
        for d in days:
            w.at[d, f"us_treasury:{current[d][choose(d)]}"] = 1.0
        return w

    def run(w: pd.DataFrame, costs=conservative):
        return run_weights(total_return_index, w, costs, capital=1_000_000.0, periods_per_year=ust.annualization("1d"), lag=1)

    rule = weights(lambda d: "10Y" if slope[d] > 0 else "2Y")
    strategy, strategy_tight, strategy_free = run(rule), run(rule, tight), run(rule, ZERO)
    always_10, always_2 = run(weights(lambda d: "10Y")), run(weights(lambda d: "2Y"))

    def pick(r) -> dict:
        return {**{k: r.metrics[k] for k in KEYS}, "n_trades": r.n_trades, "commission": r.costs["fees"], "spread": r.costs["spread_slippage_impact"]}

    # ---- (a) one note, one quarter ---------------------------------------------------------------------------
    cusip = ust.on_the_run(QUARTER[0], "10-Year")
    note = ust.instrument(cusip)
    bars = lab.history(f"us_treasury:{cusip}", "bars", START, END)
    held = bars[(bars.index >= day(QUARTER[0])) & (bars.index <= day(QUARTER[1]))]
    coupon, maturity = note.meta["coupon_rate"], note.expiry
    actual = float(np.prod(1.0 + held["total_return"].iloc[1:]) - 1.0)
    duration = modified_duration(held["close"].iloc[0], coupon, maturity, held.index[0])
    par_start, par_end = float(curve.loc[held.index[0], "10Y"]), float(curve.loc[held.index[-1], "10Y"])
    carry = par_start / 100.0 * (held.index[-1] - held.index[0]).days / 365.0
    lead_in = bars[bars.index <= day(QUARTER[1])].iloc[bars.index.get_loc(held.index[0]) - 1:]       # one day earlier, so the engine buys at the first close of the quarter
    hold = pd.DataFrame({note.id: [1.0] + [np.nan] * (len(lead_in) - 1)}, index=lead_in.index)   # NaN = hold and drift
    engine_hold = run_weights(lead_in[["close_tr"]].rename(columns={"close_tr": note.id}), hold, {note.id: ust.cost_model(note, on_the_run=True)},
                              capital=1_000_000.0, periods_per_year=ust.annualization("1d"), lag=1)

    return {
        "market": "bond", "engines": [strategy.engine], "fidelity": strategy.fidelity, "window": [START, END],
        "price_dates_used": int(len(days)), "fedinvest_requests_made_this_run": ust.requests_made, "securities_used": {s: instruments[f"us_treasury:{s}"].name for s in symbols},
        "price_basis": "FedInvest END OF DAY evaluated prices (not executable quotes; no volume, so no liquidity limit); returns include coupons",
        "n_trades": strategy.n_trades, "metrics": strategy.metrics, "costs": strategy.costs,
        "a_ten_year_note_one_quarter": {
            "security": note.name, "cusip": cusip, "from": str(held.index[0].date()), "to": str(held.index[-1].date()),
            "clean_price": [float(held["close"].iloc[0]), float(held["close"].iloc[-1])], "price_return": float(held["close"].iloc[-1] / held["close"].iloc[0] - 1.0),
            "total_return": actual, "total_return_through_engine_after_costs": float(engine_hold.equity.iloc[-1] / 1_000_000.0 - 1.0),
            "note_yield_pct": [yield_from_price(held["close"].iloc[0], coupon, maturity, held.index[0]), yield_from_price(held["close"].iloc[-1], coupon, maturity, held.index[-1])],
            "par_10y_yield_pct": [par_start, par_end], "modified_duration_at_start": duration,
            "estimate_minus_duration_times_par_yield_change": -duration * (par_end - par_start) / 100.0,
            "estimate_with_carry": -duration * (par_end - par_start) / 100.0 + carry,
            "actual_minus_estimate_with_carry": actual - (-duration * (par_end - par_start) / 100.0 + carry)},
        "b_hold_the_higher_yielding_note": {
            "share_of_days_curve_inverted": float((slope <= 0).mean()), "first_inverted_day": str(slope[slope <= 0].index[0].date()) if (slope <= 0).any() else None,
            "slope_pct_points": {"start": float(slope.iloc[0]), "end": float(slope.iloc[-1]), "min": float(slope.min())},
            "comparison": {"rule_net_off_the_run_costs": pick(strategy), "rule_net_on_the_run_costs": pick(strategy_tight), "rule_frictionless": pick(strategy_free),
                           "always_10_year_net": pick(always_10), "always_2_year_net": pick(always_2)}},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
