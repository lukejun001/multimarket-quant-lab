"""Reproducible example — crypto spot on Binance public data.

Trend following on BTC and ETH, 2021-2024 daily bars, with Binance's base-tier fee, a spread/slippage assumption
and a 5 %-of-volume liquidity cap. Compared with buy-and-hold and with the same strategy at zero cost, so the
effect of frictions is visible.

    python examples/binance_spot.py
"""
import json

from mqlab import Lab
from mqlab.costs import ZERO

INSTRUMENTS = ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"]
WINDOW = dict(start="2021-01-01", end="2025-01-01", interval="1d")


def main() -> dict:
    lab = Lab()
    trend = lab.backtest("ts_momentum", INSTRUMENTS, params={"lookback": 60}, **WINDOW)
    frictionless = lab.backtest("ts_momentum", INSTRUMENTS, params={"lookback": 60}, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", INSTRUMENTS, **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")
    return {
        "market": "crypto_spot", "engines": [trend.engine], "fidelity": trend.fidelity,
        "instruments": INSTRUMENTS, "window": WINDOW, "rows": int(trend.metrics["n_periods"]),
        "n_trades": trend.n_trades, "metrics": trend.metrics, "costs": trend.costs,
        "comparison": {
            "ts_momentum_net": {k: trend.metrics[k] for k in keys},
            "ts_momentum_frictionless": {k: frictionless.metrics[k] for k in keys},
            "buy_and_hold_net": {k: hold.metrics[k] for k in keys},
        },
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in trend.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
