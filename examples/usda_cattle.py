"""Reproducible example — US cash fed cattle (USDA 5-Area live FOB steers) against CME Live Cattle futures, 2012-2026.

Two studies on real data:

1. The cash-futures BASIS: cash price minus the Live Cattle front-month close (`yahoo:LE=F`), both in USD per cwt.
   A USDA report dated D summarises the purchases of the previous reporting day, so each cash row is paired with
   the futures close of the session BEFORE its report date. Reported: level, dispersion, seasonality by calendar
   month, and how often cash and futures agree within 5 % and 10 %.
   Limitation of the futures leg: Yahoo's `LE=F` is a continuous front-month series stitched without roll
   adjustment, and Live Cattle has only six delivery months, so the "front" contract is at times two months from
   delivery; the basis here mixes true convergence basis with calendar spread, and jumps on roll days.

2. A RESEARCH INDEX study on the cash series: 60-report time-series momentum (long or flat), net of the adapter's
   cost model, against the same rule frictionless and against buy-and-hold. Nobody but a feeder or packer can
   trade cash cattle; this shows what the series does, not what an individual could have earned.

    python examples/usda_cattle.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO

CASH, FUTURE = "usda_cattle:STEER_LIVE_FOB", "yahoo:LE=F"
WINDOW = dict(start="2012-01-01", end="2026-11-01", interval="1d")
LOOKBACK = 60


def basis_table(lab: Lab) -> tuple[pd.DataFrame, list[dict]]:
    """Cash (report date D) next to the futures close of the last session before D. No row unless both exist."""
    cash = lab.history(CASH, "bars", **WINDOW)
    future = lab.history(FUTURE, "bars", **WINDOW)
    previous_session = future["close"].shift(1)                      # the close a trader had seen before the report date
    table = pd.concat([cash["close"], previous_session, cash["head_count"]], axis=1, keys=["cash", "future", "head_count"], sort=True).dropna()
    table["basis"] = table["cash"] - table["future"]
    return table, [cash.attrs.get("manifest", {}), future.attrs.get("manifest", {})]


def main() -> dict:
    lab = Lab()
    table, manifests = basis_table(lab)
    basis, relative = table["basis"], table["cash"] / table["future"] - 1.0
    by_month = basis.groupby(basis.index.month).agg(["mean", "std", "count"])
    cash_bars = lab.history(CASH, "bars", **WINDOW)
    monthly_close = cash_bars["close"].groupby([cash_bars.index.year, cash_bars.index.month]).last()
    monthly_return = monthly_close.pct_change().dropna()
    seasonal = monthly_return.groupby(level=1).mean()

    params = {"lookback": LOOKBACK}
    trend = lab.backtest("ts_momentum", [CASH], params=params, **WINDOW)
    frictionless = lab.backtest("ts_momentum", [CASH], params=params, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", [CASH], **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")
    peak = cash_bars["close"].idxmax()
    return {
        "market": "commodity", "engines": [trend.engine], "fidelity": trend.fidelity, "instruments": [CASH, FUTURE], "window": WINDOW,
        "label": "RESEARCH INDEX: physical cash cattle cannot be traded by the lab; the futures leg is an unadjusted continuous front month",
        "n_trades": trend.n_trades, "metrics": trend.metrics, "costs": trend.costs,
        "comparison": {
            "ts_momentum_net": {k: trend.metrics[k] for k in keys},
            "ts_momentum_frictionless": {k: frictionless.metrics[k] for k in keys},
            "buy_and_hold_net": {k: hold.metrics[k] for k in keys},
        },
        "basis_usd_per_cwt": {
            "paired_days": int(len(table)), "first": table.index[0].date().isoformat(), "last": table.index[-1].date().isoformat(),
            "mean": float(basis.mean()), "median": float(basis.median()), "std": float(basis.std()),
            "p05": float(basis.quantile(0.05)), "p95": float(basis.quantile(0.95)),
            "widest": {"date": basis.abs().idxmax().date().isoformat(), "basis": float(basis.loc[basis.abs().idxmax()])},
            "share_within_5pct": float((relative.abs() < 0.05).mean()), "share_within_10pct": float((relative.abs() < 0.10).mean()),
            "correlation_of_levels": float(table["cash"].corr(table["future"])),
            "mean_by_calendar_month": {int(m): round(float(v), 2) for m, v in by_month["mean"].items()},
            "mean_by_year": {int(y): round(float(v), 2) for y, v in basis.groupby(basis.index.year).mean().items()},
        },
        "cash_series": {
            "rows": int(len(cash_bars)), "record_high": {"date": peak.date().isoformat(), "usd_per_cwt": float(cash_bars["close"].max())},
            "head_count_total": float(cash_bars["head_count"].sum()), "median_head_per_report": float(cash_bars["head_count"].median()),
            "mean_monthly_return_by_calendar_month": {int(m): round(float(v), 4) for m, v in seasonal.items()},
        },
        "data": [{k: m.get(k) for k in ("adapter", "symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in manifests],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
