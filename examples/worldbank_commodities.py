"""Reproducible example — cross-commodity momentum on World Bank Pink Sheet monthly averages (1985-2025).

THIS IS A SIGNAL STUDY ON A RESEARCH INDEX, NOT A TRADABLE BACKTEST. Each series is the monthly AVERAGE of a
benchmark quotation; nobody can deal at a monthly average, there is no futures curve here (so no roll yield, storage
or financing), and several benchmarks have no liquid future at all. The monthly values are fed to
`mqlab.engines.vector.run_weights` explicitly as if they were the levels of 38 research indices, to ask one question:
does 12-month relative strength across commodities say anything about the following month's change in the average?

Rules (fixed in advance, nothing tuned):
  * Universe: the adapter's 39 main series less "Crude oil, average" (it is the mean of Brent, Dubai and WTI).
  * Signal at month M: the 12-month change of the monthly average, value(M) / value(M-12) - 1.
  * Portfolio: long the top third, short the bottom third, equal weights, 50 % of equity a side; rebalanced monthly.
  * PUBLICATION LAG RESPECTED: month M's average is published on about the second business day of M+1, so a signal
    built from M is acted on in month M+2 (`lag=2`): the position is entered at the average of M+2 — every day of
    which is after M was published — and earns the change from the average of M+2 to the average of M+3.
    A `lag=1` run is reported for comparison and labelled: it enters during M+1, whose first days precede publication.
  * This two-month gap also keeps the result clear of the averaging artefact: changes of ADJACENT monthly averages
    are positively autocorrelated even for a random walk (Working, 1960); the number is reported below.
  * Costs: the adapter's PROXY cost model — an assumed 10 bp a side where a liquid front-month future tracks the
    benchmark, 50 bp where none does. These are stated assumptions, not a venue's fee schedule.

Compared with: the same rule with no costs; an equal-weight basket of all 38 series rebalanced monthly; and a
`lag=0` run that is NOT ACHIEVABLE (it deals at month M's average using month M's average, before that number exists,
and its signal and return share the adjacent-month averaging artefact). It is shown only because the contrast is the
finding: the apparent momentum profit lives entirely in that unusable first month.

    python examples/worldbank_commodities.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.adapters.worldbank_commodities import MAIN
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

WINDOW = dict(start="1984-01-01", end="2026-01-01", interval="1M")     # every series in the universe exists from 1984-01
UNIVERSE = [s for s in MAIN if s != "CRUDE_OIL_AVERAGE"]
LOOKBACK = 12            # months
FRACTION = 1.0 / 3.0     # long the top third, short the bottom third
LAG = 2                  # months between the signal month and the month the position is entered (publication lag respected)
CAPITAL = 1_000_000.0


def momentum_weights(values: pd.DataFrame, lookback: int = LOOKBACK, fraction: float = FRACTION) -> pd.DataFrame:
    """Row M uses values up to and including month M only. Long the strongest `fraction`, short the weakest, equal weights, gross 1."""
    signal = values / values.shift(lookback) - 1.0
    rank = signal.rank(axis=1, method="first")
    count = signal.notna().sum(axis=1)
    k = np.floor(count * fraction)
    long, short = rank.gt(count - k, axis=0), rank.le(k, axis=0)
    weights = long.div(2.0 * k, axis=0).astype(float) - short.div(2.0 * k, axis=0).astype(float)
    return weights.where(count >= 6, 0.0).fillna(0.0)          # no position until there are enough series with a 12-month history


def _brief(result) -> dict:
    m = result.metrics
    return {"cagr": round(m["cagr"], 4), "volatility": round(m["volatility"], 4), "sharpe": round(m["sharpe"], 3), "max_drawdown": round(m["max_drawdown"], 4),
            "total_return": round(m["total_return"], 4), "n_trades": result.n_trades, "cost_frac_of_capital": round(m["total_cost_frac_of_capital"], 4)}


def main() -> dict:
    adapter = adapters.get("worldbank_commodities")
    frames = {s: adapter.history(s, "curve", **WINDOW) for s in UNIVERSE}
    values = pd.DataFrame({s: f["price"] for s, f in frames.items()}).sort_index()
    costs = {s: adapter.cost_model(adapter.instrument(s)) for s in UNIVERSE}
    weights = momentum_weights(values)
    run = lambda w, c, lag: run_weights(values, w, c, capital=CAPITAL, periods_per_year=12.0, lag=lag,
                                        meta={"study": "cross-commodity 12-month momentum on monthly averages (research index)", "window": WINDOW})
    net = run(weights, costs, LAG)
    free = run(weights, ZERO, LAG)
    early = run(weights, costs, 1)
    peeking = run(weights, ZERO, 0)        # NOT ACHIEVABLE: trades on month M's average during month M, before it exists
    basket = run(pd.DataFrame(1.0 / len(UNIVERSE), index=values.index, columns=UNIVERSE), costs, LAG)

    changes = values.pct_change(fill_method=None)
    adjacent = float(np.mean([changes[s].autocorr(1) for s in UNIVERSE]))
    decade = (net.returns.index.year // 10) * 10
    by_decade = {int(d): round(float((1.0 + r).prod() ** (12.0 / len(r)) - 1.0), 4) for d, r in net.returns.groupby(decade)}
    held = net.weights.iloc[-1]
    return {
        "market": "commodity", "engines": [net.engine], "fidelity": net.fidelity, "window": WINDOW,
        "what_this_is": "a SIGNAL STUDY on monthly-average benchmark values treated as research indices; NOT a tradable backtest",
        "universe": {"series": len(UNIVERSE), "months": int(len(values)), "first_month": str(values.index[0].date()), "last_month": str(values.index[-1].date()),
                     "missing_values": int(values.isna().sum().sum())},
        "rules": {"lookback_months": LOOKBACK, "long_short_fraction": round(FRACTION, 4), "lag_months": LAG,
                  "publication_lag": adapter.instrument(UNIVERSE[0]).meta["publication_lag"]},
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "proxy_cost_bp_per_side": {"liquid_future_exists": round(costs["GOLD"].trade_cost_frac(100.0, 1e6) * 1e4, 2),
                                   "no_liquid_future": round(costs["UREA"].trade_cost_frac(100.0, 1e6) * 1e4, 2), "note": costs["GOLD"].notes},
        "comparison": {
            "momentum_lag2_net_of_proxy_costs": _brief(net),
            "momentum_lag2_no_costs": _brief(free),
            "momentum_lag1_net_ENTERS_PARTLY_BEFORE_PUBLICATION": _brief(early),
            "momentum_lag0_no_costs_NOT_ACHIEVABLE_USES_MONTH_M_BEFORE_IT_IS_PUBLISHED": _brief(peeking),
            "equal_weight_basket_net": _brief(basket),
        },
        "momentum_lag2_net_cagr_by_decade": by_decade,
        "averaging_artefact": {"mean_autocorrelation_of_adjacent_monthly_changes": round(adjacent, 3),
                               "note": "about +0.25 is expected from time-averaging a random walk; this is why adjacent months are never used as signal and return"},
        "last_month_positions": {"long": sorted(held[held > 0].index), "short": sorted(held[held < 0].index)},
        "data": [{k: f.attrs["manifest"].get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for f in list(frames.values())[:3]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
