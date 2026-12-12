"""Performance statistics, including the two that guard an automated search against fooling itself:
the Probabilistic Sharpe Ratio and the Deflated Sharpe Ratio (Bailey & López de Prado, 2012 and 2014).

All Sharpe figures assume a zero risk-free rate unless excess returns are passed in.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

_N = NormalDist()
_EULER = 0.5772156649015329


def sharpe(returns: pd.Series, periods_per_year: float) -> float:
    r = returns.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods_per_year)) if len(r) > 1 and sd > 0 else 0.0


def max_drawdown(equity: pd.Series) -> float:
    e = equity.dropna()
    return float((e / e.cummax() - 1.0).min()) if len(e) else 0.0


def probabilistic_sharpe(returns: pd.Series, benchmark_sr_per_period: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for sample length, skew and fat tails. Sharpe here is per period."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    sd = r.std(ddof=1) if n > 1 else 0.0
    if n < 3 or sd == 0:
        return float("nan")
    sr = r.mean() / sd
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(_N.cdf((sr - benchmark_sr_per_period) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, sr_variance_per_period: float) -> float:
    """The best per-period Sharpe you would expect from `n_trials` strategies with NO skill (the bar to clear)."""
    if n_trials < 2 or sr_variance_per_period <= 0:
        return 0.0
    return math.sqrt(sr_variance_per_period) * ((1 - _EULER) * _N.inv_cdf(1 - 1 / n_trials) + _EULER * _N.inv_cdf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(returns: pd.Series, n_trials: int, sr_variance_per_period: float) -> float:
    """PSR measured against the expected best of `n_trials` skill-less trials. Near 1 = unlikely to be luck."""
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, sr_variance_per_period))


def summarize(returns: pd.Series, periods_per_year: float, turnover: pd.Series | None = None, gross_exposure: pd.Series | None = None) -> dict[str, Any]:
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return {"n_periods": 0}
    equity = (1.0 + r).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    years = n / periods_per_year
    cagr = float(equity.iloc[-1] ** (1 / years) - 1.0) if years > 0 and equity.iloc[-1] > 0 else -1.0
    vol = float(r.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else 0.0
    downside = r[r < 0]
    dd = max_drawdown(equity)
    sortino = float(r.mean() / downside.std(ddof=1) * math.sqrt(periods_per_year)) if len(downside) > 1 and downside.std(ddof=1) > 0 else 0.0
    active = r[r != 0]
    out = {
        "n_periods": n,
        "years": round(years, 3),
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe(r, periods_per_year),
        "sortino": sortino,
        "max_drawdown": dd,
        "calmar": float(cagr / abs(dd)) if dd < 0 else 0.0,
        "hit_rate": float((active > 0).mean()) if len(active) else 0.0,
        "skew": float(r.skew()) if n > 2 else 0.0,
        "kurtosis": float(r.kurt() + 3.0) if n > 3 else 3.0,
        "psr_vs_zero": probabilistic_sharpe(r, 0.0),
        "sharpe_per_period": float(r.mean() / r.std(ddof=1)) if n > 1 and r.std(ddof=1) > 0 else 0.0,
    }
    if turnover is not None and len(turnover):
        out["annual_turnover"] = float(turnover.sum() / years) if years > 0 else 0.0
    if gross_exposure is not None and len(gross_exposure):
        out["avg_gross_exposure"] = float(gross_exposure.mean())
    return {k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v) for k, v in out.items()}


def segment(returns: pd.Series, split: float = 0.7) -> tuple[pd.Series, pd.Series]:
    """Chronological train/test split. The test part is only ever looked at once a rule is fixed."""
    cut = int(len(returns) * split)
    return returns.iloc[:cut], returns.iloc[cut:]


def to_py(value: Any) -> Any:
    """Plain Python for JSON: numpy scalars, timestamps and NaN become JSON-safe."""
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value
