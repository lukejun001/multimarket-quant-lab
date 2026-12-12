"""Reproducible example — a cash-and-carry on Binance: long BTC spot, short the BTCUSDT perpetual, equal notional.

Fixed window 2021-01-01 .. 2025-01-01, daily bars. The rule is fixed and not tuned: put 50 % of equity into spot and
short 50 % of equity in the perpetual on the first bar, hold, and re-set both legs to 50 % on the first bar of each
calendar month (the days in between are hold-and-drift, so the two legs stay equal in coins and nothing is traded).

The price moves of the two legs cancel; what is left is the perpetual's real funding (paid by longs to this short
when positive), minus both venues' fees and spreads. Shown against the same position with funding switched off (the
price PnL that should net out), the frictionless run, and simply holding spot.

Not modelled: margin. A short perpetual loses cash when BTC rises and would need topping up from the spot leg; the
bar engine nets the two legs in one account. Binance does not accept US persons for derivatives (data research only).

    python examples/binance_futures.py
"""
import json
from dataclasses import replace

import pandas as pd

from mqlab import Lab
from mqlab.api import accrue_to_bars
from mqlab.costs import ZERO
from mqlab.engines import vector

SPOT, PERP = "binance_spot:BTCUSDT", "binance_futures:BTCUSDT"
WINDOW = dict(start="2021-01-01", end="2025-01-01", interval="1d")
CAPITAL = 1_000_000.0
KEYS = ("total_return", "cagr", "volatility", "sharpe", "max_drawdown", "annual_turnover")


def carry_weights(index: pd.DatetimeIndex) -> pd.DataFrame:
    """+50 % spot / -50 % perpetual on the first bar and on the first bar of each month; NaN (hold and drift) otherwise."""
    weights = pd.DataFrame({SPOT: float("nan"), PERP: float("nan")}, index=index)
    rebalance = [0] + [i for i in range(1, len(index)) if index[i].month != index[i - 1].month]
    weights.iloc[rebalance] = [0.5, -0.5]
    return weights


def run_carry(lab: Lab, start: str, end: str, interval: str = "1d") -> dict:
    """The hedged position on real data, with real funding and both venues' cost models; plus two reference runs."""
    closes = lab.panel([SPOT, PERP], start, end, interval, "close")
    volumes = lab.panel([SPOT, PERP], start, end, interval, "volume")
    rate = lab.history(PERP, "funding", start, end, "native")["rate"]
    funding = pd.DataFrame({SPOT: 0.0, PERP: accrue_to_bars(rate, closes.index, interval)}, index=closes.index)
    models = {i: lab.adapter(i.split(":")[0]).cost_model(lab.instrument(i)) for i in (SPOT, PERP)}
    weights = carry_weights(closes.index)

    def run(costs):
        return vector.run_weights(closes, weights, costs, volumes=volumes, funding=funding, capital=CAPITAL, periods_per_year=365.0)

    return {"closes": closes, "rate": rate, "models": models,
            "carry": run(models),
            "no_funding": run({SPOT: models[SPOT], PERP: replace(models[PERP], has_funding=False)}),
            "frictionless": run({SPOT: ZERO, PERP: replace(ZERO, has_funding=True)})}


def _pick(metrics: dict) -> dict:
    return {k: metrics.get(k) for k in KEYS}


def main() -> dict:
    lab = Lab()
    out = run_carry(lab, WINDOW["start"], WINDOW["end"], WINDOW["interval"])
    carry, no_funding, frictionless, rate = out["carry"], out["no_funding"], out["frictionless"], out["rate"]
    hold = lab.backtest("buy_and_hold", [SPOT], capital=CAPITAL, **WINDOW)
    spot_returns = out["closes"][SPOT].pct_change().dropna()
    trading_costs = carry.costs["fees"] + carry.costs["spread_slippage_impact"]
    return {
        "market": "crypto_perp", "engines": [carry.engine], "fidelity": carry.fidelity, "instruments": [SPOT, PERP], "window": WINDOW,
        "rule": "long 50% spot / short 50% perpetual, re-set on the first bar of each month, hold-and-drift otherwise",
        "n_trades": carry.n_trades, "metrics": carry.metrics, "costs": carry.costs,
        "funding_facts": {
            "funding_events_in_window": int(len(rate)),
            "hours_between_events": sorted({float(h) for h in (rate.index.to_series().diff().dropna().dt.total_seconds() / 3600).unique()}),
            "sum_of_funding_rates_paid_by_longs": float(rate.sum()),                    # per unit of perpetual notional
            "share_of_events_with_positive_funding": float((rate > 0).mean()),
            "funding_collected_by_the_short_usd": -carry.costs["funding"],
            "trading_costs_both_venues_usd": trading_costs,
        },
        "hedge_quality": {
            "daily_volatility_hedged": float(carry.returns.iloc[1:].std()),
            "daily_volatility_spot": float(spot_returns.std()),
            "volatility_ratio": float(carry.returns.iloc[1:].std() / spot_returns.std()),
            "max_abs_perp_vs_spot_close_gap": float((out["closes"][PERP] / out["closes"][SPOT] - 1).abs().max()),
        },
        "comparison": {
            "cash_and_carry_net": {**_pick(carry.metrics), "final_equity": float(carry.equity.iloc[-1])},
            "same_position_without_funding (price PnL nets out; this is costs + basis drift)": {**_pick(no_funding.metrics), "final_equity": float(no_funding.equity.iloc[-1])},
            "cash_and_carry_frictionless": {**_pick(frictionless.metrics), "final_equity": float(frictionless.equity.iloc[-1])},
            "hold_spot": {**_pick(hold.metrics), "final_equity": float(hold.equity.iloc[-1])},
        },
        "cost_models": {SPOT: out["models"][SPOT].describe(), PERP: out["models"][PERP].describe()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
