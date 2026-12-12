"""What every engine returns, whichever simulator produced it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mqlab.metrics import to_py


@dataclass
class BacktestResult:
    engine: str                      # "vector" | "nautilus" | "lean" | "event_contract" | ...
    fidelity: str                    # what the fills were simulated against: bars | trades | quotes | orderbook | settlement
    equity: pd.Series                # account value through time
    returns: pd.Series               # net per-period returns (after all costs)
    metrics: dict[str, Any]
    costs: dict[str, float] = field(default_factory=dict)   # totals in account currency, by component
    n_trades: int = 0
    weights: pd.DataFrame | None = None
    turnover: pd.Series | None = None
    trades: pd.DataFrame | None = None
    meta: dict[str, Any] = field(default_factory=dict)       # parameters, cost models, data manifests, caveats

    def summary(self) -> dict[str, Any]:
        return to_py({"engine": self.engine, "fidelity": self.fidelity, "n_trades": self.n_trades,
                      "metrics": self.metrics, "costs": self.costs, "meta": self.meta})
