"""Reproducible example — DEX spot pools from GeckoTerminal's public API: what a swap really costs, by account size.

Long-only mean reversion (20-day z-score) on three deep pools — Uniswap v3 WETH/USDC on Ethereum mainnet and on
Base, and Orca SOL/USDC on Solana — over the four most recent complete calendar months of daily USD bars. That is
the available history: the keyless API serves a rolling 180 days, so the window is the latest complete months, not a
fixed date (see the adapter's docstring).

The point of the example is the cost split. Each swap pays the pool's LP fee tier, gas, price impact from the pool's
measured in-range depth, and an MEV allowance. The same strategy is run at 1,000 USD and at 1,000,000 USD, per pool,
once with the full cost model and once with each cost component alone, so the output says which component
dominates where: gas for a small account on mainnet, impact for a large one everywhere.

    python examples/geckoterminal.py
"""
import json

from mqlab import Lab
from mqlab.adapters import geckoterminal as gt
from mqlab.costs import ZERO

POOLS = {"ethereum_univ3_weth_usdc": gt.ETH_USDC, "base_univ3_weth_usdc": gt.BASE_USDC, "solana_orca_sol_usdc": gt.SOL_USDC}
WINDOW = dict(start=gt.HISTORY_START, end=gt.VERIFY_END, interval="1d")
STRATEGY, PARAMS = "mean_reversion", {"lookback": 20, "entry_z": 1.5, "allow_short": False}     # spot pools cannot be shorted
CAPITALS = (1_000.0, 1_000_000.0)
KEYS = ("total_return", "sharpe", "max_drawdown", "annual_turnover")


def _paid(result) -> float:
    return float(result.costs["fees"] + result.costs["spread_slippage_impact"])


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("geckoterminal")
    ids = {name: f"geckoterminal:{symbol}" for name, symbol in POOLS.items()}
    instruments = {name: adapter.instrument(symbol) for name, symbol in POOLS.items()}

    attribution: dict = {}
    for capital in CAPITALS:
        rows = {}
        for name, instrument_id in ids.items():
            full = lab.backtest(STRATEGY, [instrument_id], params=PARAMS, capital=capital, **WINDOW)
            alone = {c: _paid(lab.backtest(STRATEGY, [instrument_id], params=PARAMS, capital=capital,
                                           costs=adapter.cost_model(instruments[name], components=(c,)), **WINDOW)) for c in gt.COMPONENTS}
            total = sum(alone.values())
            rows[name] = {
                "n_swaps": full.n_trades, "cost_usd_full_model": round(_paid(full), 4), "cost_pct_of_capital": round(100 * _paid(full) / capital, 4),
                "cost_usd_by_component_run_alone": {c: round(v, 4) for c, v in alone.items()},
                "share_pct": {c: round(100 * v / total, 1) if total else 0.0 for c, v in alone.items()},
                "dominant": max(alone, key=alone.get), "unfilled_turnover": full.metrics["unfilled_turnover"],
                "net_total_return": full.metrics["total_return"]}
        attribution[f"{capital:,.0f} USD"] = rows

    all_ids = list(ids.values())
    big = lab.backtest(STRATEGY, all_ids, params=PARAMS, capital=CAPITALS[1], **WINDOW)
    small = lab.backtest(STRATEGY, all_ids, params=PARAMS, capital=CAPITALS[0], **WINDOW)
    free = lab.backtest(STRATEGY, all_ids, params=PARAMS, capital=CAPITALS[1], costs=ZERO, liquidity=False, **WINDOW)
    hold = lab.backtest("buy_and_hold", all_ids, capital=CAPITALS[1], **WINDOW)
    return {
        "market": "dex_spot", "engines": [big.engine], "fidelity": big.fidelity, "instruments": all_ids, "window": WINDOW,
        "strategy": {"name": STRATEGY, "params": PARAMS}, "rows": int(big.metrics["n_periods"]),
        "n_trades": big.n_trades, "metrics": big.metrics, "costs": big.costs,
        "comparison_three_pool_portfolio": {
            "mean_reversion_net_1m_usd": {k: big.metrics[k] for k in KEYS}, "mean_reversion_net_1k_usd": {k: small.metrics[k] for k in KEYS},
            "mean_reversion_frictionless": {k: free.metrics[k] for k in KEYS}, "buy_and_hold_net_1m_usd": {k: hold.metrics[k] for k in KEYS}},
        "cost_attribution_per_pool": attribution,
        "attribution_method": "each component's cost is the total charged when the same backtest is run with that component alone; "
                              "the four runs trade almost, not exactly, the same sizes, so the shares are of their sum",
        "one_swap_cost_usd": {name: {f"{n:,.0f} USD swap": {k: round(v, 4) for k, v in adapter.cost_breakdown(symbol, n).items()} for n in (333.0, 333_333.0)}
                              for name, symbol in POOLS.items()},
        "pool_depth": {name: {k: v for k, v in adapter.depth(symbol).items() if k in ("depth_usd", "half_reserve_usd", "source", "r2", "fee_bps", "n_fit", "last_ts")}
                       for name, symbol in POOLS.items()},
        "cost_model_notes": {name: adapter.cost_model(instruments[name]).notes for name in POOLS},
        "caveat": "pool depth, reserves and the native-token price behind gas are today's snapshot applied to the whole window; "
                  "gas is a typical per-chain figure, not a per-block series",
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in big.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
