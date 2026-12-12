"""Reproducible example — the realised overnight carry of cash, SOFR against EFFR, and the repo spikes (2018-04-02 to 2025-12-31).

THIS IS A MEASUREMENT ON REFERENCE RATES, NOT A TRADABLE BACKTEST. SOFR and EFFR are fixings published by the New
York Fed the morning after the loans were made; nobody can buy either. What is computed:

  1. CARRY. One dollar rolled overnight at each fixing, money-market convention: each business day's rate accrues for
     the calendar days until the next publication day (so Friday's rate counts three days), ACT/360, compounded.
     The day counts come from the data's own calendar, not from a holiday table.
  2. AN INDEPENDENT CHECK. The New York Fed publishes its own SOFR Index (1.00000000 on 2018-04-02, published from
     2020-03-02). The compounding in (1) is compared with it on every published date.
  3. THE BASIS, through `mqlab.engines.spread.run_spread`: receive SOFR and pay EFFR on a constant USD 1,000,000 each
     day (entry = EFFR interest per dollar over the period, settle = SOFR interest per dollar; a period runs between
     consecutive days on which both rates were published — the calendars differ on about ten days, see `common_periods`). The notional is a
     constant, so no decision depends on any rate. This is roughly what a SOFR/fed-funds basis swap, or SR1 against ZQ
     futures, delivers BEFORE costs. The cost model is zero and that is acceptable only because the series are
     non-tradable reference rates (see `cost_model().notes`); a real basis position pays futures fees and bid/ask.
  4. REPO SPIKES. The distribution of SOFR minus EFFR, with the days it blew out picked out — above all 2019-09-17,
     when SOFR printed 5.25 % against a 2.00-2.25 % target range.

    python examples/nyfed_rates.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.engines.spread import run_spread

WINDOW = dict(start="2018-04-02", end="2026-01-01", interval="1d")     # SOFR inception to the end of 2025; fixed
NOTIONAL = 1_000_000.0
SPIKE_BP = 10.0                                                        # a "spike": SOFR more than 10 bp above EFFR


def accrual(rate_pct: pd.Series) -> pd.Series:
    """Interest per dollar earned by each fixing: rate x (calendar days to the next publication day) / 360.
    The last row has no next date inside the window and is dropped."""
    days = rate_pct.index.to_series().diff().shift(-1).dt.days
    return (rate_pct / 100.0 * days / 360.0).dropna()


def compounded(rate_pct: pd.Series) -> pd.Series:
    """Value ON each date of one dollar rolled at the fixings effective BEFORE that date (the SOFR Index convention)."""
    growth = (1.0 + accrual(rate_pct)).cumprod()
    return pd.Series(np.concatenate([[1.0], growth.to_numpy()]), index=rate_pct.index)


def common_periods(sofr_pct: pd.Series, effr_pct: pd.Series) -> pd.DataFrame:
    """Interest per dollar on each leg over the periods between consecutive dates on which BOTH rates were published.

    The two calendars differ: EFFR is published on a few days when SOFR is not (days the bond market is closed but the
    Fed is open, such as Good Friday). Dropping those rows would silently discard three days of EFFR interest each time
    and flip the sign of the result, so each leg's interest is accumulated on its OWN calendar and then differenced
    between the shared dates. Nothing is filled: a rate simply keeps accruing until the next one is published."""
    total = lambda rate: pd.Series(np.concatenate([[0.0], accrual(rate).cumsum().to_numpy()]), index=rate.index)   # accrued BEFORE each date
    shared = sofr_pct.index.intersection(effr_pct.index)
    both = pd.DataFrame({"sofr": total(sofr_pct).reindex(shared), "effr": total(effr_pct).reindex(shared)})
    return both.diff().shift(-1).dropna()                              # the period starting on each shared date


def main() -> dict:
    adapter = adapters.get("nyfed_rates")
    sofr = adapter.history("SOFR", "curve", **WINDOW)
    effr = adapter.history("EFFR", "curve", **WINDOW)
    index = adapter.history("SOFR_INDEX", "curve", **WINDOW)["index"]
    costs = adapter.cost_model(adapter.instrument("SOFR"))

    # ---- 1 and 2: compounding, checked against the published SOFR Index -------------------------------------
    sofr_value, effr_value = compounded(sofr["rate"]), compounded(effr["rate"])
    both = pd.DataFrame({"computed": sofr_value, "published": index}).dropna()
    first, last = both.index[0], both.index[-1]
    years = (sofr_value.index[-1] - sofr_value.index[0]).days / 365.0
    annualised = lambda value: float(value.iloc[-1] ** (1.0 / years) - 1.0)

    # ---- 3: the basis through the spread engine -------------------------------------------------------------
    legs = common_periods(sofr["rate"], effr["rate"])
    quantity = pd.Series(NOTIONAL, index=legs.index)                   # constant: decided before any rate was known
    basis = run_spread(legs["effr"], legs["sofr"], quantity, costs, capital=NOTIONAL, periods_per_year=adapter.annualization("1d"),
                       meta={"position": "receive SOFR, pay EFFR, constant notional", "window": WINDOW})
    own_calendar = float(accrual(sofr["rate"]).sum() - accrual(effr["rate"]).sum()) * NOTIONAL     # each leg on its own calendar: must agree

    # ---- 4: repo spikes -------------------------------------------------------------------------------------
    spread_bp = ((sofr["rate"] - effr["rate"]) * 100.0).dropna()
    spikes = spread_bp[spread_bp > SPIKE_BP]
    periods = spread_bp.index.tz_localize(None).to_period("M")
    month_end = pd.Series(periods != np.roll(periods, -1), index=spread_bp.index)       # last publication day of each month
    month_end.iloc[-1] = False                                                          # the window's last day is not known to be one
    day = pd.Timestamp("2019-09-17", tz="UTC")
    manifests = [s.attrs["manifest"] for s in (sofr, effr)]
    return {
        "market": "rate", "engines": [basis.engine], "fidelity": basis.fidelity, "window": WINDOW,
        "what_this_is": "a measurement of realised overnight carry on non-tradable reference rates; NOT a tradable backtest",
        "n_trades": basis.n_trades, "metrics": basis.metrics, "costs": basis.costs,
        "cost_model_note": costs.notes,
        "carry": {
            "from": str(sofr_value.index[0].date()), "to": str(sofr_value.index[-1].date()), "years": round(years, 3),
            "one_dollar_rolled_at_sofr": round(float(sofr_value.iloc[-1]), 8), "one_dollar_rolled_at_effr": round(float(effr_value.iloc[-1]), 8),
            "sofr_annualised": round(annualised(sofr_value), 6), "effr_annualised": round(annualised(effr_value), 6),
            "sofr_minus_effr_annualised_bp": round((annualised(sofr_value) - annualised(effr_value)) * 1e4, 2),
            "receive_sofr_pay_effr_on_1m_usd": round(basis.metrics["total_pnl"], 2),
            "same_from_each_leg_on_its_own_calendar": round(own_calendar, 2),
            "days_effr_published_but_sofr_not": int(len(effr.index.difference(sofr.index))), "days_sofr_published_but_effr_not": int(len(sofr.index.difference(effr.index)))},
        "sofr_index_check": {
            "published_dates_compared": int(len(both)), "from": str(first.date()), "to": str(last.date()),
            "max_abs_difference": float((both["computed"] - both["published"]).abs().max()),
            "published_ratio": round(float(both["published"].iloc[-1] / both["published"].iloc[0]), 8),
            "computed_ratio": round(float(both["computed"].iloc[-1] / both["computed"].iloc[0]), 8),
            "note": "the index is published to 8 decimals; the published series starts 2020-03-02 at 1.04085026"},
        "repo_spike_study": {
            "days": int(len(spread_bp)), "mean_bp": round(float(spread_bp.mean()), 2),
            "quantiles_bp": {f"p{int(q * 100)}": round(float(spread_bp.quantile(q)), 1) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
            "mean_bp_by_year": {int(y): round(float(v), 2) for y, v in spread_bp.groupby(spread_bp.index.year).mean().items()},
            f"days_above_{int(SPIKE_BP)}bp": int(len(spikes)), "share_of_those_on_a_month_end": round(float(month_end[spikes.index].mean()), 3) if len(spikes) else None,
            "share_of_all_days_that_are_month_ends": round(float(month_end.mean()), 3),
            "ten_widest_days_bp": {str(d.date()): round(float(v), 1) for d, v in spread_bp.nlargest(10).items()},
            "2019-09-17": {"sofr": float(sofr.at[day, "rate"]), "sofr_p1": float(sofr.at[day, "p1"]), "sofr_p99": float(sofr.at[day, "p99"]),
                           "sofr_volume_bn": float(sofr.at[day, "volume_bn"]), "effr": float(effr.at[day, "rate"]),
                           "target_range": [float(effr.at[day, "target_from"]), float(effr.at[day, "target_to"])], "spread_bp": round(float(spread_bp[day]), 1)}},
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in manifests],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
