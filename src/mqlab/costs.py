"""Market-specific trading frictions, expressed once so every engine charges the same thing.

A `CostModel` describes what it costs to trade and to hold ONE instrument on ONE venue:
  - per-trade: commission/exchange fee (proportional, per-unit, or a venue formula), half the quoted spread
    (you cross it), extra slippage, and a square-root market-impact term driven by participation in bar volume;
  - a liquidity constraint: the largest share of a bar's traded volume a backtest may take;
  - carry: short borrow, leverage financing, and perpetual-swap funding (taken from the venue's real funding series).

Numbers are assumptions with a stated source, kept in `notes`/`sources`; they are never silently zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = 0.0                 # proportional fee per side, in basis points of notional
    fee_per_unit: float = 0.0            # currency per share/contract per side
    min_fee: float = 0.0                 # currency per order
    max_fee_frac: float | None = None    # cap on fee as a fraction of notional (e.g. IBKR 1%)
    half_spread_bps: float = 0.0         # cost of crossing: half the typical quoted spread, as a share of price
    half_spread_abs: float = 0.0         # ... or in price units, for markets whose spread is a fixed number of ticks
                                         #     (half a cent on a 5-cent contract is 10 % of the price, not 1 %)
    slippage_bps: float = 0.0            # extra adverse fill beyond the spread
    impact_coeff: float = 0.0            # sqrt impact: cost_frac = impact_coeff * sqrt(participation)
    max_participation: float = 1.0       # max fraction of a bar's volume one order may take (liquidity constraint)
    borrow_bps_annual: float = 0.0       # charged on short notional
    financing_bps_annual: float = 0.0    # charged on gross notional above 1x equity
    has_funding: bool = False            # perpetual swaps: engine applies the venue funding series
    profit_fee_frac: float = 0.0         # commission on NET WINNINGS at settlement (betting exchanges), as a fraction
    settlement: str = "T+0"
    # Venue formula for fees that are not proportional: (price, quantity) -> fee in currency. Overrides fee_bps.
    fee_fn: Callable[[float, float], float] | None = field(default=None, compare=False)
    notes: str = ""
    sources: tuple[str, ...] = ()

    def fee(self, price: float, quantity: float) -> float:
        """Fee in currency for one order of `quantity` units at `price`."""
        quantity, notional = abs(quantity), abs(price * quantity)
        if quantity == 0:
            return 0.0
        fee = self.fee_fn(price, quantity) if self.fee_fn else notional * self.fee_bps / 1e4 + quantity * self.fee_per_unit
        fee = max(fee, self.min_fee)
        if self.max_fee_frac is not None:
            fee = min(fee, notional * self.max_fee_frac)
        return fee

    def execution_frac(self, participation: float = 0.0, price: float | None = None) -> float:
        """Spread + slippage + impact as a fraction of traded notional (fees excluded). `price` is needed to
        convert an absolute half-spread into a fraction; without it only the proportional parts are returned."""
        impact = self.impact_coeff * math.sqrt(max(participation, 0.0)) if self.impact_coeff else 0.0
        absolute = self.half_spread_abs / price if self.half_spread_abs and price and price > 0 else 0.0
        return (self.half_spread_bps + self.slippage_bps) / 1e4 + absolute + impact

    def trade_cost_frac(self, price: float, notional: float, participation: float = 0.0) -> float:
        """Total cost of one trade as a fraction of its notional (fees + spread + slippage + impact)."""
        if notional <= 0 or price <= 0:
            return 0.0
        return self.fee(price, notional / price) / notional + self.execution_frac(participation, price)

    def with_(self, **changes) -> "CostModel":
        return replace(self, **changes)

    def describe(self) -> dict:
        return {k: v for k, v in {
            "fee_bps": self.fee_bps, "fee_per_unit": self.fee_per_unit, "min_fee": self.min_fee, "max_fee_frac": self.max_fee_frac,
            "fee_formula": bool(self.fee_fn), "half_spread_bps": self.half_spread_bps, "half_spread_abs": self.half_spread_abs, "slippage_bps": self.slippage_bps,
            "impact_coeff": self.impact_coeff, "max_participation": self.max_participation, "borrow_bps_annual": self.borrow_bps_annual,
            "financing_bps_annual": self.financing_bps_annual, "has_funding": self.has_funding, "profit_fee_frac": self.profit_fee_frac,
            "settlement": self.settlement,
            "notes": self.notes, "sources": list(self.sources)}.items() if v not in (0.0, None, False, "", [])}


#: A frictionless model, for tests and for showing how much of a result is costs. Never a default.
ZERO = CostModel(notes="frictionless (for comparison only)")
