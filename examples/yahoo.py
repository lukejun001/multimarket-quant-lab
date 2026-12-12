"""Reproducible example — stocks/ETFs, FX and continuous futures on Yahoo daily bars.

Three fixed-window backtests with each market's own cost model:
  1. ETFs: volatility-targeted trend following on ten multi-asset ETFs, 2010-2024, against buy-and-hold and the
     same strategy at zero cost (total-return prices, per-share commission with a $1 minimum, 5 %-of-volume cap).
  2. FX: time-series momentum on six major pairs (no volume in the source, so no liquidity constraint; rollover
     interest is not charged — see the adapter's limitations).
  3. Futures: time-series momentum on eight continuous front-month contracts (per-contract fees; the series is not
     roll-adjusted — see the adapter's limitations).

    python examples/yahoo.py
"""
import json

from mqlab import Lab
from mqlab.costs import ZERO

ETFS = ["yahoo:" + s for s in ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ")]
FX = ["yahoo:" + s for s in ("EURUSD=X", "GBPUSD=X", "AUDUSD=X", "JPY=X", "CAD=X", "CHF=X")]
FUTURES = ["yahoo:" + s for s in ("ES=F", "NQ=F", "ZN=F", "GC=F", "CL=F", "SI=F", "HG=F", "ZC=F")]
WINDOW = dict(start="2010-01-01", end="2025-01-01", interval="1d")
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def pick(result):
    return {**{k: result.metrics[k] for k in KEYS}, "n_trades": result.n_trades, "total_costs": sum(result.costs.values())}


def main() -> dict:
    lab = Lab()
    params = {"lookback": 120, "vol_window": 20, "target_vol": 0.10, "max_leverage": 1.0}
    trend = lab.backtest("vol_target_trend", ETFS, params=params, **WINDOW)
    frictionless = lab.backtest("vol_target_trend", ETFS, params=params, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", ETFS, **WINDOW)
    fx = lab.backtest("ts_momentum", FX, params={"lookback": 120, "allow_short": True}, **WINDOW)
    futures = lab.backtest("ts_momentum", FUTURES, params={"lookback": 250, "allow_short": True}, **WINDOW)
    return {
        "market": "etf / fx / future", "engines": [trend.engine], "fidelity": trend.fidelity, "window": WINDOW,
        "n_trades": trend.n_trades, "metrics": trend.metrics, "costs": trend.costs,
        "etfs": {"vol_target_trend_net": pick(trend), "vol_target_trend_frictionless": pick(frictionless), "buy_and_hold_net": pick(hold)},
        "fx_momentum_net": {**pick(fx), "liquidity_constrained": fx.meta["liquidity_constrained"], "caveat": "rollover interest not charged"},
        "futures_momentum_net": {**pick(futures), "caveat": "continuous front month, not roll-adjusted"},
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256")} for m in trend.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
