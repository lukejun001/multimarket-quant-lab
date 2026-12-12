"""Reproducible example — crypto perpetual swaps on Hyperliquid, with the venue's real funding payments.

Two things are shown on 2024 daily bars for the BTC and ETH perpetuals:
  1. what funding really costs: buy-and-hold of the perps, with and without funding applied;
  2. a funding-carry strategy (short when trailing funding is positive, long when negative), net of fees and funding.

    python examples/hyperliquid.py
"""
import json
from dataclasses import replace

from mqlab import Lab

INSTRUMENTS = ["hyperliquid:BTC", "hyperliquid:ETH"]
WINDOW = dict(start="2024-01-01", end="2025-01-01", interval="1d")
KEYS = ("total_return", "sharpe", "max_drawdown", "annual_turnover")


def main() -> dict:
    lab = Lab()
    hold = lab.backtest("buy_and_hold", INSTRUMENTS, **WINDOW)
    no_funding = {i: replace(lab.adapter("hyperliquid").cost_model(lab.instrument(i)), has_funding=False) for i in INSTRUMENTS}
    hold_no_funding = lab.backtest("buy_and_hold", INSTRUMENTS, costs=no_funding, **WINDOW)
    carry = lab.backtest("funding_carry", INSTRUMENTS, params={"lookback": 7, "threshold_bps_per_day": 1.0}, **WINDOW)
    funding = lab.history("hyperliquid:BTC", "funding", WINDOW["start"], WINDOW["end"], "native")["rate"]
    return {
        "market": "crypto_perp", "engines": [carry.engine], "fidelity": carry.fidelity, "instruments": INSTRUMENTS, "window": WINDOW,
        "n_trades": carry.n_trades, "metrics": carry.metrics, "costs": carry.costs,
        "funding_facts": {
            "btc_hourly_payments_in_window": int(len(funding)),
            "btc_funding_paid_by_a_long_over_the_window": float(funding.sum()),          # fraction of notional
            "btc_share_of_hours_with_positive_funding": float((funding > 0).mean()),
        },
        "comparison": {
            "hold_perps_with_real_funding": {**{k: hold.metrics[k] for k in KEYS}, "funding_paid": hold.costs["funding"]},
            "hold_perps_ignoring_funding": {k: hold_no_funding.metrics[k] for k in KEYS},
            "funding_carry_net": {**{k: carry.metrics[k] for k in KEYS}, "funding_paid": carry.costs["funding"]},
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
