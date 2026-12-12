"""Named, parameterised strategies that work on any market with bars.

A strategy is a pure function `(closes, ctx, **params) -> target weights` where `closes` has one column per
instrument and `ctx` carries optional extra data (e.g. `ctx["funding"]`). Weights at row t may use data up to
and including row t; the engine applies the execution lag. Strategies are registered by name so that the
experiment database stores `(name, params)` and the hypothesis generators — including the LLM-backed one — can
only ever choose from this vetted list with bounded parameters. No generated code is executed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategySpec:
    name: str
    fn: Callable[..., pd.DataFrame]
    description: str
    params: dict[str, tuple[Any, ...]]   # allowed values per parameter (the search grid and the validation bounds)
    min_instruments: int = 1
    max_instruments: int | None = None
    needs: tuple[str, ...] = ()          # ctx keys required (e.g. "funding")
    family: str = "trend"


STRATEGIES: dict[str, StrategySpec] = {}


def strategy(description: str, params: dict[str, tuple[Any, ...]], **kw: Any):
    def wrap(fn: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        STRATEGIES[fn.__name__] = StrategySpec(fn.__name__, fn, description, params, **kw)
        return fn
    return wrap


def validate_params(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Reject unknown strategies, unknown parameters and out-of-grid values (what keeps LLM proposals in bounds)."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}")
    spec = STRATEGIES[name]
    unknown = set(params) - set(spec.params)
    if unknown:
        raise ValueError(f"{name}: unknown parameter(s) {sorted(unknown)}; allowed: {sorted(spec.params)}")
    for key, value in params.items():
        if value not in spec.params[key]:
            raise ValueError(f"{name}.{key}={value!r} is not one of the allowed values {spec.params[key]}")
    return {key: params.get(key, values[0]) for key, values in spec.params.items()}


def _equal(mask: pd.DataFrame) -> pd.DataFrame:
    """Spread 1.0 of gross exposure equally over the instruments that have a price yet."""
    live = mask.notna()
    return live.div(live.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


@strategy("Buy every instrument at equal weight when it first has a price, then hold and let the weights drift (no rebalancing). "
          "The benchmark every other result is compared with.", {}, family="benchmark")
def buy_and_hold(closes: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    listed = closes.ffill().notna()
    arrivals = (listed & ~listed.shift(1, fill_value=False)).any(axis=1)   # bars on which a new instrument starts trading
    # An instrument whose series has ended (bought out, failed, left the index) is no longer there to buy: on a later
    # arrival the money is spread over what still trades, not parked as cash against names that are gone. (The engine
    # has already turned a holding in an ended series into cash.) A list with no arrival after a departure is unchanged.
    still_trading = closes.ffill().where(closes.bfill().notna())
    return _equal(still_trading).where(arrivals, np.nan)                   # NaN = hold what you have


@strategy("Hold every instrument at equal weight, rebalanced back to equal every bar.", {}, family="benchmark")
def equal_weight_rebalanced(closes: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return _equal(closes)


@strategy("Time-series momentum: long an instrument whose trailing return is positive, short (or flat) otherwise.",
          {"lookback": (20, 60, 120, 250), "allow_short": (False, True)})
def ts_momentum(closes: pd.DataFrame, ctx: dict, lookback: int = 60, allow_short: bool = False) -> pd.DataFrame:
    signal = np.sign(closes / closes.shift(lookback) - 1.0)
    if not allow_short:
        signal = signal.clip(lower=0.0)
    return signal.fillna(0.0) * _equal(closes)


@strategy("Moving-average crossover: long while the fast average is above the slow one, flat (or short) otherwise.",
          {"fast": (10, 20, 50), "slow": (50, 100, 200), "allow_short": (False, True)})
def ma_cross(closes: pd.DataFrame, ctx: dict, fast: int = 20, slow: int = 100, allow_short: bool = False) -> pd.DataFrame:
    if fast >= slow:
        return closes * 0.0
    up = closes.rolling(fast).mean() > closes.rolling(slow).mean()
    ready = closes.rolling(slow).mean().notna()
    signal = up.astype(float) if not allow_short else up.astype(float) * 2.0 - 1.0
    return signal.where(ready, 0.0) * _equal(closes)


@strategy("Short-horizon mean reversion: fade the z-score of price against its rolling mean, scaled to +/-1 at entry_z.",
          {"lookback": (5, 10, 20, 60), "entry_z": (1.0, 1.5, 2.0), "allow_short": (True, False)}, family="mean_reversion")
def mean_reversion(closes: pd.DataFrame, ctx: dict, lookback: int = 20, entry_z: float = 1.5, allow_short: bool = True) -> pd.DataFrame:
    logp = np.log(closes.where(closes > 0))          # a zero or negative price has no logarithm: no signal on those bars
    z = (logp - logp.rolling(lookback).mean()) / logp.rolling(lookback).std(ddof=1)
    signal = (-z / entry_z).clip(-1.0, 1.0)
    if not allow_short:
        signal = signal.clip(lower=0.0)
    return signal.replace([np.inf, -np.inf], np.nan).fillna(0.0) * _equal(closes)


@strategy("Cross-sectional momentum: long the top fraction by trailing return and short the bottom fraction, dollar-neutral.",
          {"lookback": (20, 60, 120, 250), "top_frac": (0.2, 0.3, 0.5), "long_only": (False, True)}, min_instruments=4, family="cross_sectional")
def xs_momentum(closes: pd.DataFrame, ctx: dict, lookback: int = 120, top_frac: float = 0.3, long_only: bool = False) -> pd.DataFrame:
    rank = (closes / closes.shift(lookback) - 1.0).rank(axis=1, pct=True)
    count = rank.notna().sum(axis=1)
    longs, shorts = (rank > 1.0 - top_frac).astype(float), (rank <= top_frac).astype(float)
    longs = longs.div(longs.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    shorts = shorts.div(shorts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    weights = longs if long_only else 0.5 * longs - 0.5 * shorts
    return weights.where(count >= 4, 0.0)


@strategy("Pairs / relative value on two instruments: trade the z-score of the rolling log-price spread back to its mean.",
          {"lookback": (20, 60, 120), "entry_z": (1.0, 1.5, 2.0)}, min_instruments=2, max_instruments=2, family="relative_value")
def pairs(closes: pd.DataFrame, ctx: dict, lookback: int = 60, entry_z: float = 1.5) -> pd.DataFrame:
    a, b = closes.columns[:2]
    la, lb = np.log(closes[a].where(closes[a] > 0)), np.log(closes[b].where(closes[b] > 0))
    beta = (la.rolling(lookback).cov(lb) / lb.rolling(lookback).var()).clip(0.1, 10.0)
    spread = la - beta * lb
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std(ddof=1)
    pos = (-z / entry_z).clip(-1.0, 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = 1.0 + beta.fillna(1.0)
    return pd.DataFrame({a: pos / gross, b: -pos * beta.fillna(1.0) / gross}, index=closes.index)


@strategy("Volatility-targeted trend: time-series momentum sized so each instrument contributes a fixed annualised volatility.",
          {"lookback": (60, 120, 250), "vol_window": (20, 60), "target_vol": (0.10, 0.15), "max_leverage": (1.0, 2.0)})
def vol_target_trend(closes: pd.DataFrame, ctx: dict, lookback: int = 120, vol_window: int = 20, target_vol: float = 0.10, max_leverage: float = 1.0) -> pd.DataFrame:
    ppy = float(ctx.get("periods_per_year", 252.0))
    signal = np.sign(closes / closes.shift(lookback) - 1.0).fillna(0.0)
    vol = closes.pct_change().rolling(vol_window).std(ddof=1) * np.sqrt(ppy)
    sized = (signal * target_vol / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0) * _equal(closes)
    gross = sized.abs().sum(axis=1)
    return sized.mul((max_leverage / gross).clip(upper=1.0).fillna(1.0), axis=0)


@strategy("Funding carry on perpetual swaps: short a perp whose trailing funding is positive (collect it), long when negative. "
          "Directional unless paired with a spot hedge; needs the venue's funding series.",
          {"lookback": (3, 7, 14, 30), "threshold_bps_per_day": (0.0, 1.0, 3.0)}, needs=("funding",), family="carry")
def funding_carry(closes: pd.DataFrame, ctx: dict, lookback: int = 7, threshold_bps_per_day: float = 1.0) -> pd.DataFrame:
    funding = ctx["funding"].reindex(closes.index).fillna(0.0)
    per_day = float(ctx.get("periods_per_year", 365.0)) / 365.0
    daily_bps = funding.rolling(max(int(lookback * per_day), 1)).mean() * per_day * 1e4
    signal = -np.sign(daily_bps).where(daily_bps.abs() > threshold_bps_per_day, 0.0)
    return signal.fillna(0.0) * _equal(closes)


@strategy("Cash-and-carry arbitrage on two instruments given as [spot, perpetual]: hold the spot long and the perpetual short in equal "
          "size while the perpetual's trailing funding is above a threshold, and stay flat otherwise. Price moves cancel; the position earns "
          "funding and pays both venues' trading costs.",
          {"lookback": (3, 7, 14, 30), "threshold_bps_per_day": (0.0, 1.0, 2.0, 4.0)}, min_instruments=2, max_instruments=2, needs=("funding",),
          family="arbitrage")
def basis_carry(closes: pd.DataFrame, ctx: dict, lookback: int = 7, threshold_bps_per_day: float = 1.0) -> pd.DataFrame:
    spot, perp = closes.columns[:2]
    funding = ctx["funding"].reindex(closes.index).fillna(0.0)[perp]
    per_day = float(ctx.get("periods_per_year", 365.0)) / 365.0
    daily_bps = funding.rolling(max(int(lookback * per_day), 1)).mean() * per_day * 1e4
    on = (daily_bps > threshold_bps_per_day).astype(float).where(closes[spot].notna() & closes[perp].notna(), 0.0)
    return pd.DataFrame({spot: 0.5 * on, perp: -0.5 * on}, index=closes.index)


def run(name: str, closes: pd.DataFrame, ctx: dict | None = None, **params: Any) -> pd.DataFrame:
    spec = STRATEGIES[name]
    ctx = ctx or {}
    missing = [k for k in spec.needs if k not in ctx]
    if missing:
        raise ValueError(f"{name} needs {missing} in ctx")
    m = closes.shape[1]
    if m < spec.min_instruments or (spec.max_instruments and m > spec.max_instruments):
        raise ValueError(f"{name} needs {spec.min_instruments}..{spec.max_instruments or 'any'} instruments, got {m}")
    weights = spec.fn(closes, ctx, **validate_params(name, params))
    return weights.reindex(columns=closes.columns)   # NaN is meaningful to the engine ("hold"), so it is not filled here
