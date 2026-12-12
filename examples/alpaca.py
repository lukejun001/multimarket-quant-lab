"""Reproducible example — US ETFs on Alpaca consolidated bars, daily and intraday.

  1. Daily: cross-sectional momentum across the nine original sector ETFs, 2016-2024, against buy-and-hold.
  2. Hourly: time-series momentum on five ETFs over one fixed year of regular-session hourly bars, net and with no
     costs, to show what an hourly rule pays in commission and spread.

    python examples/alpaca.py        (needs ALPACA_API_KEY and ALPACA_API_SECRET; data only, no trading API)
"""
import json

from mqlab import Lab
from mqlab.costs import ZERO

SECTORS = ["alpaca:" + s for s in ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")]
ETFS = ["alpaca:" + s for s in ("SPY", "QQQ", "IWM", "TLT", "GLD")]
DAILY = dict(start="2016-01-01", end="2025-01-01", interval="1d")
HOURLY = dict(start="2024-06-01", end="2025-06-01", interval="1h")
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def pick(result):
    return {**{k: result.metrics[k] for k in KEYS}, "n_trades": result.n_trades, "total_costs": sum(result.costs.values()),
            "n_periods": result.metrics["n_periods"]}


def main() -> dict:
    lab = Lab()
    rotation = lab.backtest("xs_momentum", SECTORS, params={"lookback": 120, "top_frac": 0.3, "long_only": True}, **DAILY)
    hold = lab.backtest("buy_and_hold", SECTORS, **DAILY)
    hourly = lab.backtest("ts_momentum", ETFS, params={"lookback": 60, "allow_short": False}, **HOURLY)
    hourly_free = lab.backtest("ts_momentum", ETFS, params={"lookback": 60, "allow_short": False}, costs=ZERO, liquidity=False, **HOURLY)
    return {"market": "etf", "engines": [rotation.engine], "fidelity": rotation.fidelity, "n_trades": rotation.n_trades, "metrics": rotation.metrics,
            "costs": rotation.costs, "daily_sector_rotation_net": pick(rotation), "daily_buy_and_hold_net": pick(hold),
            "hourly_momentum_net": pick(hourly), "hourly_momentum_frictionless": pick(hourly_free),
            "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256")} for m in rotation.meta["data_manifests"]]}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
