"""Reproducible example — OKX perpetual swaps with the venue's real funding, and the swap-versus-spot basis.

Fixed window 2023-01-01 .. 2025-01-01, daily bars, three linear USDT swaps (BTC, ETH, SOL). Nothing is tuned: the
funding-carry parameters are the strategy's defaults.

  1. what funding really costs a holder: buy-and-hold of the swaps with and without the real funding payments;
  2. funding carry (short a swap whose trailing 7-day funding is above 1 bp/day, long when below -1 bp/day), net of
     OKX's base-tier fees, assumed spreads and the real funding, and the same run without frictions;
  3. the basis: each swap's daily close against the same coin's OKX spot close.

Margin and liquidation are not modelled, and OKX does not offer derivatives to US persons (data research only).

    python examples/okx.py
"""
import json
from dataclasses import replace

from mqlab import Lab
from mqlab.costs import ZERO

COINS = ("BTC", "ETH", "SOL")
SWAPS = [f"okx:{c}-USDT-SWAP" for c in COINS]
WINDOW = dict(start="2023-01-01", end="2025-01-01", interval="1d")
PARAMS = {"lookback": 7, "threshold_bps_per_day": 1.0}
KEYS = ("total_return", "sharpe", "max_drawdown", "annual_turnover")


def main() -> dict:
    lab = Lab()
    okx = lab.adapter("okx")
    hold = lab.backtest("buy_and_hold", SWAPS, **WINDOW)
    no_funding = {i: replace(okx.cost_model(lab.instrument(i)), has_funding=False) for i in SWAPS}
    hold_no_funding = lab.backtest("buy_and_hold", SWAPS, costs=no_funding, **WINDOW)
    carry = lab.backtest("funding_carry", SWAPS, params=PARAMS, **WINDOW)
    carry_frictionless = lab.backtest("funding_carry", SWAPS, params=PARAMS, costs=replace(ZERO, has_funding=True), **WINDOW)

    funding_facts, basis = {}, {}
    for coin, swap in zip(COINS, SWAPS):
        rate = lab.history(swap, "funding", WINDOW["start"], WINDOW["end"], "native")["rate"]
        hours = rate.index.to_series().diff().dropna().dt.total_seconds() / 3600
        funding_facts[swap] = {"payments": int(len(rate)), "hours_between_payments": sorted({float(h) for h in hours.unique()}),
                               "paid_by_a_long_over_the_window": float(rate.sum()), "share_of_payments_positive": float((rate > 0).mean()),
                               "largest_single_payment": float(rate.abs().max())}
        closes = lab.panel([f"okx:{coin}-USDT", swap], field="close", **WINDOW).dropna()
        gap_bps = (closes[swap] / closes[f"okx:{coin}-USDT"] - 1.0) * 1e4
        basis[swap] = {"days": int(len(gap_bps)), "mean_bps": float(gap_bps.mean()), "median_bps": float(gap_bps.median()), "min_bps": float(gap_bps.min()),
                       "max_bps": float(gap_bps.max()), "share_of_days_swap_above_spot": float((gap_bps > 0).mean())}
    contract = lab.instrument(SWAPS[0])
    return {
        "market": "crypto_perp", "engines": [carry.engine], "fidelity": carry.fidelity, "instruments": SWAPS, "window": WINDOW, "params": PARAMS,
        "n_trades": carry.n_trades, "metrics": carry.metrics, "costs": carry.costs,
        "contract": {"symbol": contract.symbol, "multiplier_base_coins_per_contract": contract.multiplier, "tick_size": contract.tick_size,
                     "lot_contracts": contract.lot_size, "type": contract.meta["contract_type"], "settle_currency": contract.meta["settle_currency"]},
        "funding_facts": funding_facts,
        "swap_vs_spot_basis": basis,
        "comparison": {
            "hold_swaps_with_real_funding": {**{k: hold.metrics[k] for k in KEYS}, "funding_paid": hold.costs["funding"]},
            "hold_swaps_ignoring_funding": {k: hold_no_funding.metrics[k] for k in KEYS},
            "funding_carry_net": {**{k: carry.metrics[k] for k in KEYS}, "funding_paid": carry.costs["funding"],
                                  "fees_and_spread_paid": carry.costs["fees"] + carry.costs["spread_slippage_impact"]},
            "funding_carry_frictionless": {**{k: carry_frictionless.metrics[k] for k in KEYS}, "funding_paid": carry_frictionless.costs["funding"]},
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
