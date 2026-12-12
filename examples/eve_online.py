"""Reproducible example — EVE Online: PLEX and the eight minerals (prices in ISK, in-game currency).

Long-only time-series momentum (there is no short selling in EVE) on PLEX (its own game-wide market region) and a
basket of the eight minerals in The Forge (Jita), daily bars over the whole window ESI keeps (about 13 months),
starting with 10 billion ISK. Charged at the game's base, unskilled rates — 3 % broker fee per order and 7.5 % sales
tax on sales, 13.5 % per round trip — with at most 5 % of each day's real volume. Compared with buy-and-hold, with
the same strategy at zero cost, and with the same strategy for a fully trained trader (Accounting V, 1 % broker fee).

Bars here have no true open/close (open = close = the day's average price; see the adapter docstring).

    python examples/eve_online.py
"""
import json

from mqlab import Lab, adapters
from mqlab.costs import ZERO

MINERALS = ("34", "35", "36", "37", "38", "39", "40", "11399")   # Tritanium ... Megacyte, Morphite
INSTRUMENTS = ["eve_online:19000001:44992"] + [f"eve_online:10000002:{t}" for t in MINERALS]
WINDOW = dict(start="2025-10-01", end="2026-11-01", interval="1d")   # ESI keeps a rolling ~13.5 months of daily history
PARAMS = {"lookback": 60, "allow_short": False}
CAPITAL = 10_000_000_000.0   # ISK


def main() -> dict:
    lab, adapter = Lab(), adapters.get("eve_online")
    skilled = {i: adapter.cost_model(adapter.instrument(i.split(":", 1)[1]), accounting_level=5, broker_fee=0.01) for i in INSTRUMENTS}
    net = lab.backtest("ts_momentum", INSTRUMENTS, params=PARAMS, capital=CAPITAL, **WINDOW)
    trained = lab.backtest("ts_momentum", INSTRUMENTS, params=PARAMS, capital=CAPITAL, costs=skilled, **WINDOW)
    frictionless = lab.backtest("ts_momentum", INSTRUMENTS, params=PARAMS, capital=CAPITAL, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", INSTRUMENTS, capital=CAPITAL, **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")
    names = {i: adapter.instrument(i.split(":", 1)[1]).name for i in INSTRUMENTS}
    return {
        "market": "virtual_economy", "engines": [net.engine], "fidelity": net.fidelity, "currency": "ISK (in-game; not convertible to money under the game's rules)",
        "instruments": names, "window": WINDOW, "capital_isk": CAPITAL, "rows": int(net.metrics["n_periods"]),
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "comparison": {
            "ts_momentum_net_base_rates": {k: net.metrics[k] for k in keys},
            "ts_momentum_net_max_skills": {k: trained.metrics[k] for k in keys},
            "ts_momentum_frictionless": {k: frictionless.metrics[k] for k in keys},
            "buy_and_hold_net_base_rates": {k: hold.metrics[k] for k in keys},
        },
        "broker_fee_and_sales_tax_isk": {"base_rates": round(net.costs["fees"], 0), "max_skills": round(trained.costs["fees"], 0)},
        "fee_bps_per_side": {"base_rates": net.meta["cost_models"][INSTRUMENTS[0]]["fee_bps"], "max_skills": trained.meta["cost_models"][INSTRUMENTS[0]]["fee_bps"]},
        "unfilled_turnover": net.metrics["unfilled_turnover"],
        "cost_model": net.meta["cost_models"][INSTRUMENTS[0]],
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in net.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
