"""Reproducible example — thirty years of US stocks on Tiingo end-of-day data (total-return prices).

Volatility-targeted trend following on ten names that have traded since 1993, 1993-2024, against buy-and-hold and
against the same rule with no costs. The names were chosen for having survived, so buy-and-hold is flattered.

    python examples/tiingo.py        (needs TIINGO_API_KEY)
"""
import json

from mqlab import Lab
from mqlab.costs import ZERO

NAMES = ["tiingo:" + s for s in ("SPY", "KO", "PG", "JNJ", "XOM", "IBM", "GE", "MMM", "CAT", "WMT")]
WINDOW = dict(start="1993-02-01", end="2025-01-01", interval="1d")
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def pick(result):
    return {**{k: result.metrics[k] for k in KEYS}, "n_trades": result.n_trades, "total_costs": sum(result.costs.values())}


def main() -> dict:
    lab = Lab()
    params = {"lookback": 120, "vol_window": 20, "target_vol": 0.10, "max_leverage": 1.0}
    trend = lab.backtest("vol_target_trend", NAMES, params=params, **WINDOW)
    frictionless = lab.backtest("vol_target_trend", NAMES, params=params, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", NAMES, **WINDOW)
    return {"market": "equity", "engines": [trend.engine], "fidelity": trend.fidelity, "window": WINDOW, "n_trades": trend.n_trades,
            "metrics": trend.metrics, "costs": trend.costs,
            "vol_target_trend_net": pick(trend), "vol_target_trend_frictionless": pick(frictionless), "buy_and_hold_net": pick(hold),
            "caveat": "survivors only: the ten names were picked for still trading today",
            "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256")} for m in trend.meta["data_manifests"]]}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
