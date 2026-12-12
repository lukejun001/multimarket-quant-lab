"""Reproducible example: Coinbase's US perpetual-style Bitcoin future against Bitcoin itself.

A perpetual is only useful as a hedge if it tracks the coin. On daily bars from August 2025 to November 2026 this
holds the nano Bitcoin perpetual ("BIP") and, separately, spot Bitcoin on Binance prices, and reports how far apart
the two closes were. Funding is not in this result: the venue publishes no funding history, and this lab's own
record of it starts on 2026-12-04, after this window.

    python examples/coinbase_perp.py
"""
import json

import pandas as pd

from mqlab import Lab

WINDOW = dict(start="2025-08-01", end="2026-11-01", interval="1d")
KEYS = ("total_return", "sharpe", "max_drawdown", "annual_turnover")


def main() -> dict:
    lab = Lab()
    perp = lab.backtest("buy_and_hold", ["coinbase_perp:BIP"], **WINDOW)
    spot = lab.backtest("buy_and_hold", ["binance_spot:BTCUSDT"], **WINDOW)
    closes = pd.concat([lab.history("coinbase_perp:BIP", "bars", **WINDOW)["close"], lab.history("binance_spot:BTCUSDT", "bars", **WINDOW)["close"]],
                       axis=1, keys=["perp", "spot"]).dropna()
    basis = (closes["perp"] / closes["spot"] - 1.0) * 1e4
    instrument = lab.instrument("coinbase_perp:BIP")
    return {
        "market": "crypto_perp", "engines": [perp.engine], "fidelity": perp.fidelity, "instruments": ["coinbase_perp:BIP"], "window": WINDOW,
        "n_trades": perp.n_trades, "metrics": perp.metrics, "costs": perp.costs,
        "perp": {k: perp.metrics.get(k) for k in KEYS}, "spot_bitcoin": {k: spot.metrics.get(k) for k in KEYS},
        "basis_bps_perp_over_spot": {"days": int(len(basis)), "median": float(basis.median()), "p05": float(basis.quantile(0.05)), "p95": float(basis.quantile(0.95))},
        "contract": {"size_in_coins": instrument.multiplier, "whole_contracts_only": instrument.lot_size, "product": instrument.meta["product_id"]},
        "funding_recorded_so_far": lab.adapter("coinbase_perp").recorded("BIP"),
        "note": "funding is NOT applied in this window: none was recorded before 2026-12-04",
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
