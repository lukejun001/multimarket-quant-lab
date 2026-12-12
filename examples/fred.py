"""Reproducible example — a FRED series as a signal: the yield curve as a stock/bond switch.

FRED series cannot be traded, so the example uses one the way the lab's signals do: as an input. Hold SPY while the
10-year minus 2-year Treasury spread is positive and TLT while it is inverted, 2003-2024, traded on Yahoo
total-return ETF prices with their cost model. The curve value is released to the rule two business days after its
date (FRED publishes it the next business day, after the US close), and the engine adds its own one-bar lag.
Compared with holding SPY. One historical rule on one series: an illustration of the plumbing, not a finding.

    python examples/fred.py          (no key needed)
"""
import json

import pandas as pd

from mqlab import Lab

WINDOW = dict(start="2003-01-01", end="2025-01-01", interval="1d")
ETFS = ["yahoo:SPY", "yahoo:TLT"]


def known_on(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """`series` as the lab may know it on each bar of `index`: released two business days after its date."""
    released = series.copy()
    released.index = released.index + pd.offsets.BDay(2)
    released = released[~released.index.duplicated(keep="last")]
    return released.reindex(index.union(released.index)).ffill().reindex(index)


def main() -> dict:
    lab = Lab()
    data = lab.backtest_inputs(ETFS, WINDOW["start"], WINDOW["end"], "1d")
    curve = lab.history("fred:T10Y2Y", "bars", "2002-06-01", WINDOW["end"])["close"]
    known = known_on(curve, data.prices.index)
    weights = pd.DataFrame({"yahoo:SPY": (known > 0).astype(float), "yahoo:TLT": (known <= 0).astype(float)}, index=data.prices.index)
    weights[known.isna()] = 0.0
    switch = data.run(weights, "yield_curve_switch", {"series": "T10Y2Y", "release_lag": "2 business days"})
    hold = lab.backtest("buy_and_hold", ["yahoo:SPY"], **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown")
    return {"market": "rate (signal input) on etf", "engines": [switch.engine], "fidelity": switch.fidelity, "window": WINDOW,
            "n_trades": switch.n_trades, "metrics": switch.metrics, "costs": switch.costs,
            "yield_curve_switch_net": {k: switch.metrics[k] for k in keys}, "spy_buy_and_hold_net": {k: hold.metrics[k] for k in keys},
            "days_inverted": int((known <= 0).sum()), "curve_rows": int(curve.notna().sum()),
            "caveat": "one rule, one series, chosen after the fact: plumbing, not evidence"}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
