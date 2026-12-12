"""Reproducible example — the Old School RuneScape Grand Exchange (prices in gp, in-game coins).

Part 1: long-only mean reversion (there is no short selling on the Grand Exchange) on six very liquid items, daily
buckets over the year of history the source keeps, starting with 100m gp. Net of the real 2 % sell tax (for the
tax-exempt bond: the 10 % fee to make a bought bond tradeable again), the measured bid/ask spread and the 4-hour buy
limit; compared with buy-and-hold and with the same strategy at zero cost.

Part 2: what a "margin flip" earns after tax on the same items using the real two-sided quotes: buy at the day's
average instant-sell price (the bid), sell at the average instant-buy price (the ask), pay the seller's tax (bonds are
tax-exempt but cost 10 % of their value to make tradeable again after buying).
This is an upper bound: it assumes both resting offers fill at those averages.

Bars here have no true open/close (open = close = the bucket mid; see the adapter docstring).

    python examples/osrs_ge.py
"""
import json

import pandas as pd

from mqlab import Lab, adapters
from mqlab.adapters.osrs_ge import MAX_VOLUME_SHARE
from mqlab.costs import ZERO

ITEMS = ["13190", "4151", "2363", "561", "560", "536"]   # bond, abyssal whip, runite bar, nature rune, death rune, dragon bones
INSTRUMENTS = [f"osrs_ge:{i}" for i in ITEMS]
WINDOW = dict(start="2025-12-01", end="2026-11-01", interval="1d")   # the source keeps one rolling year of daily buckets
PARAMS = {"lookback": 20, "entry_z": 1.5, "allow_short": False}
CAPITAL = 100_000_000.0   # gp


def buy_limit_check(lab: Lab, result) -> dict:
    """Units the backtest bought per day against the game's allowance of 6 x the 4-hour buy limit (the engine only caps a share of volume)."""
    adapter = adapters.get("osrs_ge")
    closes = lab.panel(INSTRUMENTS, field="close", **WINDOW)
    units = result.weights.mul(result.equity, axis=0) / closes
    bought = units.diff().clip(lower=0.0)
    out = {}
    for item, col in zip(ITEMS, INSTRUMENTS):
        inst = adapter.instrument(item)
        allowance = 6.0 * inst.meta["buy_limit_4h"]
        out[inst.name] = {"buy_limit_4h": inst.meta["buy_limit_4h"], "max_units_bought_in_a_day": round(float(bought[col].max()), 1),
                          "max_share_of_daily_allowance": round(float(bought[col].max() / allowance), 3),
                          "days_over_allowance": int((bought[col] > allowance * 1.0001).sum())}
    return out


def margin_flip() -> dict:
    """Per item: the after-tax margin of buying at the bid and selling at the ask, from the real daily quotes."""
    adapter = adapters.get("osrs_ge")
    out = {}
    for item in ITEMS:
        inst = adapter.instrument(item)
        q = adapter.history(item, "quotes", WINDOW["start"], WINDOW["end"], "1d").dropna()
        tax = pd.Series([adapter.sell_cost(inst, p, when=ts) for ts, p in q["ask"].items()], index=q.index)   # tax, or the bond conversion fee
        margin = q["ask"] - tax - q["bid"]                                    # gp per unit after the seller's costs
        units = pd.concat([6.0 * inst.meta["buy_limit_4h"] + 0.0 * margin, MAX_VOLUME_SHARE * q[["bid_volume", "ask_volume"]].min(axis=1)], axis=1).min(axis=1)
        out[inst.name] = {
            "days": int(len(q)), "tax_exempt": inst.meta["tax_exempt"],
            "median_gross_spread_pct": round(float(((q["ask"] - q["bid"]) / q["bid"]).median() * 100), 3),
            "median_sell_cost_pct_of_sale": round(float((tax / q["ask"]).median() * 100), 3),
            "median_net_margin_pct": round(float((margin / q["bid"]).median() * 100), 3),
            "share_of_days_profitable": round(float((margin > 0).mean()), 3),
            "median_net_margin_gp_per_unit": round(float(margin.median()), 2),
            "median_gp_per_day_at_buy_limit": round(float((margin * units).median()), 0),
        }
    return out


def main() -> dict:
    lab = Lab()
    net = lab.backtest("mean_reversion", INSTRUMENTS, params=PARAMS, capital=CAPITAL, **WINDOW)
    frictionless = lab.backtest("mean_reversion", INSTRUMENTS, params=PARAMS, capital=CAPITAL, costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", INSTRUMENTS, capital=CAPITAL, **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")
    return {
        "market": "virtual_economy", "engines": [net.engine], "fidelity": net.fidelity, "currency": "gp (in-game; not convertible to money under the game's rules)",
        "instruments": INSTRUMENTS, "window": WINDOW, "capital_gp": CAPITAL, "rows": int(net.metrics["n_periods"]),
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "comparison": {
            "mean_reversion_net": {k: net.metrics[k] for k in keys},
            "mean_reversion_frictionless": {k: frictionless.metrics[k] for k in keys},
            "buy_and_hold_net": {k: hold.metrics[k] for k in keys},
        },
        "ge_tax_and_bond_fee_paid_gp": round(net.costs["fees"], 0), "spread_and_impact_gp": round(net.costs["spread_slippage_impact"], 0),
        "unfilled_turnover": net.metrics["unfilled_turnover"],
        "buy_limit_check": buy_limit_check(lab, net),
        "margin_flip_after_tax": margin_flip(),
        "cost_models": net.meta["cost_models"],
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in net.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
