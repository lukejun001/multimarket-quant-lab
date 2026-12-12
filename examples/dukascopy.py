"""Reproducible example — intraday FX and gold with the MEASURED bid/ask spread (Dukascopy ticks).

Short-horizon mean reversion (the registry's default parameters; nothing tuned) on 5-minute mid-price bars of
EUR/USD, USD/JPY and XAU/USD over one fixed FX week: Sunday 2024-06-09 17:00 to Friday 2024-06-14 17:00 New York
(a week with a US CPI release and an FOMC decision on the 12th). The same weights are run three times:

  measured     commission + the half-spread MEASURED on this window (mean closing half-spread of the 5-minute bars,
               per instrument, from `adapter.measured_cost_model`) — no assumed spread anywhere;
  assumed      commission + a typical "assumed 0.5 bp" half-spread;
  frictionless zero cost.

It also reports the measured spread by hour of day (UTC): it widens around the 17:00 New York roll (21:00 UTC in
this window) and is tightest in the London / New York overlap. Not charged: overnight rollover (swap). One broker's
feed, not a consolidated tape.

The window is 360 hourly tick files. The server tolerates only slow, spaced requests (one every 4.5 s, with
back-off), so the FIRST run takes half an hour at best — longer when the server has one of its refusal spells — and
will not fit in the 900 s that `mqlab verify` gives an example: on a cold cache run this file directly once. Every
hour is cached permanently and later runs take seconds.

    python examples/dukascopy.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO

SYMBOLS = ["EURUSD", "USDJPY", "XAUUSD"]
INSTRUMENTS = [f"dukascopy:{s}" for s in SYMBOLS]
WINDOW = dict(start="2024-06-09T21:00", end="2024-06-14T21:00", interval="5m")
STRATEGY, PARAMS = "mean_reversion", {"lookback": 20, "entry_z": 1.5}
ASSUMED_HALF_SPREAD_BPS = 0.5


def _by_hour(bars: pd.DataFrame, pip: float) -> dict:
    half_bps = bars["spread_close"] / bars["close"] * 1e4 / 2.0
    table = pd.DataFrame({"half_spread_bps": half_bps.groupby(bars.index.hour).mean(), "spread_pips": (bars["spread_close"] / pip).groupby(bars.index.hour).mean(),
                          "bars": half_bps.groupby(bars.index.hour).size()})
    return {int(h): {"half_spread_bps": round(float(r.half_spread_bps), 4), "spread_pips": round(float(r.spread_pips), 3), "bars": int(r.bars)}
            for h, r in table.iterrows()}


def _session_means(bars: pd.DataFrame) -> dict:
    half_bps, hour = bars["spread_close"] / bars["close"] * 1e4 / 2.0, bars.index.hour
    pick = lambda hours: round(float(half_bps[np.isin(hour, hours)].mean()), 4)   # noqa: E731
    return {"asia_00_06_utc": pick(range(0, 6)), "london_ny_overlap_12_16_utc": pick(range(12, 16)), "pre_roll_20_utc": pick([20]),
            "post_roll_21_22_utc": pick([21, 22]), "all_hours": round(float(half_bps.mean()), 4)}


def _bar_by_bar_spread_cost(result, bars: dict) -> float:
    """What the spread would have cost had each trade paid THAT bar's closing half-spread (the engine charges the
    window average instead). Trades are approximated by the change in held weight; a check on the averaging."""
    cost = 0.0
    for instrument_id, frame in bars.items():
        half = (frame["spread_close"] / frame["close"] / 2.0).reindex(result.equity.index)
        traded = result.weights[instrument_id].diff().abs().fillna(result.weights[instrument_id].abs())
        cost += float((traded * result.equity * half).sum())
    return cost


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("dukascopy")
    span = dict(start=WINDOW["start"], end=WINDOW["end"], interval=WINDOW["interval"])
    bars = {i: lab.history(i, "bars", **span) for i in INSTRUMENTS}
    measured = {i: adapter.measured_cost_model(s, **span) for i, s in zip(INSTRUMENTS, SYMBOLS)}
    assumed = {i: adapter.cost_model(lab.instrument(i)).with_(half_spread_bps=ASSUMED_HALF_SPREAD_BPS, notes="assumed 0.5 bp half-spread") for i in INSTRUMENTS}
    net = lab.backtest(STRATEGY, INSTRUMENTS, params=PARAMS, costs=measured, **WINDOW)
    guess = lab.backtest(STRATEGY, INSTRUMENTS, params=PARAMS, costs=assumed, **WINDOW)
    free = lab.backtest(STRATEGY, INSTRUMENTS, params=PARAMS, costs=ZERO, liquidity=False, **WINDOW)
    keys = ("total_return", "sharpe", "max_drawdown", "annual_turnover")
    row = lambda r: {**{k: r.metrics[k] for k in keys}, "n_trades": r.n_trades, "fees": r.costs["fees"], "spread": r.costs["spread_slippage_impact"]}   # noqa: E731
    return {
        "market": "fx", "engines": [net.engine], "fidelity": "bars built from bid/ask ticks; spread measured, not assumed",
        "instruments": INSTRUMENTS, "window": WINDOW, "strategy": STRATEGY, "params": PARAMS, "rows": int(net.metrics["n_periods"]),
        "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "comparison": {"measured_spread": row(net), "assumed_half_spread_0.5bp": row(guess), "frictionless": row(free)},
        "half_spread_bps_charged": {i: round(measured[i].half_spread_bps, 4) for i in INSTRUMENTS},
        "commission_bps_per_side": {i: measured[i].fee_bps for i in INSTRUMENTS},
        "spread_cost_check": {"engine_window_average": net.costs["spread_slippage_impact"], "bar_by_bar_closing_spread": _bar_by_bar_spread_cost(net, bars)},
        "measured_spread": {s: adapter.measured_spread(s, **span) for s in SYMBOLS},
        "half_spread_bps_by_session": {s: _session_means(bars[i]) for i, s in zip(INSTRUMENTS, SYMBOLS)},
        "spread_by_hour_utc": {s: _by_hour(bars[i], adapter.instrument(s).tick_size) for i, s in zip(INSTRUMENTS, SYMBOLS)},
        "not_charged": "overnight rollover (swap) at 17:00 New York; single-broker feed, not a consolidated tape",
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in net.meta["data_manifests"]],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
