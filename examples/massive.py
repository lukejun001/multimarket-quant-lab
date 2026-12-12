"""Reproducible example — US ETFs on Massive (Polygon.io) aggregates, inside the two years the free plan serves.

Time-series momentum on SPY and QQQ over a fixed window, against buy-and-hold. The window is short because the plan
is: nothing here says much about the rule, it shows that the data, costs and engine work end to end. Prices are
adjusted for splits only, so both lines understate return by the dividend yield.

    python examples/massive.py        (needs MASSIVE_API_KEY; 5 requests a minute, so the first run is slow)
"""
import json

from mqlab import Lab

ETFS = ["massive:SPY", "massive:QQQ"]
WINDOW = dict(start="2025-01-02", end="2026-11-01", interval="1d")
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def pick(result):
    return {**{k: result.metrics[k] for k in KEYS}, "n_trades": result.n_trades, "total_costs": sum(result.costs.values())}


def main() -> dict:
    lab = Lab()
    trend = lab.backtest("ts_momentum", ETFS, params={"lookback": 20, "allow_short": False}, **WINDOW)
    hold = lab.backtest("buy_and_hold", ETFS, **WINDOW)
    return {"market": "etf", "engines": [trend.engine], "fidelity": trend.fidelity, "window": WINDOW, "n_trades": trend.n_trades,
            "metrics": trend.metrics, "costs": trend.costs, "ts_momentum_net": pick(trend), "buy_and_hold_net": pick(hold),
            "caveat": "22 months of history, split-adjusted only: a plumbing check, not evidence about the rule",
            "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256")} for m in trend.meta["data_manifests"]]}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
