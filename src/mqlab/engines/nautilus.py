"""Bridge to NautilusTrader's event-driven backtest engine (reused, not rebuilt).

`run_weights` replays real OHLCV bars through a NautilusTrader `BacktestEngine` and drives it with the same
target weights the bar engine uses, as market orders on a simulated margin venue. It exists for two reasons:

  * an INDEPENDENT cross-check — a different code base (order matching, position accounting, commissions) should
    reproduce the bar engine's equity curve closely when given the same decisions (tests assert this on real data);
  * a doorway to Nautilus features the bar engine lacks (order types, book/tick data, latency, margin models).

How the cost model maps: every proportional cost (fee + half-spread + slippage, in bps) is charged as the
instrument's taker fee, so the total friction per trade matches. NOT carried across in this bridge: per-unit and
minimum fees, formula fees, market impact, the participation cap, funding, borrow and financing — `meta["not_modelled"]`
lists whichever of those the supplied cost models actually use, so a result is never silently optimistic.

Timing: a weight computed on bar t is sent as a market order at the close of bar t+`lag` and fills at that
close — the same convention as the bar engine.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping

import numpy as np
import pandas as pd

from mqlab.costs import CostModel
from mqlab.engines.base import BacktestResult
from mqlab.metrics import summarize

_BAR_SPEC = {"1m": (1, "MINUTE", "1min"), "5m": (5, "MINUTE", "5min"), "15m": (15, "MINUTE", "15min"), "30m": (30, "MINUTE", "30min"),
             "1h": (1, "HOUR", "1h"), "4h": (4, "HOUR", "4h"), "8h": (8, "HOUR", "8h"), "1d": (1, "DAY", "1D"), "1w": (1, "WEEK", "7D")}
SIZE_PRECISION = 6

#: NautilusTrader stores a quantity in a fixed-width integer (about 18.4 billion units at this precision). A day of a
#: sub-cent coin trades more than that, so bar volume is clipped here. Orders are orders of magnitude smaller, so
#: no fill is affected.
_MAX_BAR_VOLUME = 18_000_000_000.0


def _price_precision(prices: pd.Series) -> int:
    median = float(prices.median())
    return 2 if median >= 1000 else 4 if median >= 1 else 8


def _unmodelled(models: Mapping[str, CostModel]) -> list[str]:
    checks = {"per-unit fee": lambda c: c.fee_per_unit, "minimum fee": lambda c: c.min_fee, "formula fee": lambda c: c.fee_fn,
              "market impact": lambda c: c.impact_coeff, "participation cap": lambda c: c.max_participation < 1.0, "absolute (tick) spread": lambda c: c.half_spread_abs,
              "perpetual funding": lambda c: c.has_funding, "short borrow": lambda c: c.borrow_bps_annual,
              "leverage financing": lambda c: c.financing_bps_annual, "commission on winnings": lambda c: c.profit_fee_frac}
    return sorted(name for name, used in checks.items() if any(used(c) for c in models.values()))


def run_weights(bars: Mapping[str, pd.DataFrame], weights: pd.DataFrame, models: Mapping[str, CostModel], *, interval: str = "1d",
                capital: float = 1_000_000.0, periods_per_year: float = 252.0, lag: int = 1, tolerance: float = 1e-4,
                leverage: float = 20.0, meta: dict | None = None) -> BacktestResult:
    """Run target `weights` (columns = keys of `bars`) through NautilusTrader on real OHLCV `bars`."""
    try:
        from nautilus_trader.backtest.engine import BacktestEngine
        from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
        from nautilus_trader.config import BacktestEngineConfig, LoggingConfig, StrategyConfig
        from nautilus_trader.model.currencies import USD
        from nautilus_trader.model.data import Bar, BarType
        from nautilus_trader.model.enums import AccountType, AssetClass, OmsType, OrderSide
        from nautilus_trader.model.identifiers import InstrumentId, Symbol, TraderId, Venue
        from nautilus_trader.model.instruments import Cfd
        from nautilus_trader.model.objects import Money, Price, Quantity
        from nautilus_trader.trading.strategy import Strategy
    except ImportError as exc:  # optional dependency
        raise RuntimeError("the 'nautilus' engine needs NautilusTrader: pip install nautilus_trader") from exc
    if interval not in _BAR_SPEC:
        raise ValueError(f"interval {interval!r} is not supported by the nautilus bridge")
    step, aggregation, delta = _BAR_SPEC[interval]
    names = list(bars)
    venue = Venue("MQLAB")
    engine = BacktestEngine(config=BacktestEngineConfig(trader_id=TraderId("MQLAB-001"), logging=LoggingConfig(log_level="ERROR")))
    engine.add_venue(venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.MARGIN, base_currency=USD,
                     starting_balances=[Money(capital, USD)], default_leverage=Decimal(str(leverage)),
                     fill_model=FillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=1), fee_model=MakerTakerFeeModel(), bar_execution=True)

    instruments, bar_types, expected = {}, {}, {}
    for n, name in enumerate(names):
        frame, cost = bars[name], models[name]
        if (frame[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError(f"{name}: the nautilus bridge cannot replay zero or negative prices; use the bar engine for this series")
        pp = _price_precision(frame["close"])
        friction = Decimal(str(round((cost.fee_bps + cost.half_spread_bps + cost.slippage_bps) / 1e4, 10)))
        inst = Cfd(instrument_id=InstrumentId(Symbol(f"I{n}"), venue), raw_symbol=Symbol(f"I{n}"), asset_class=AssetClass.INDEX, quote_currency=USD,
                   price_precision=pp, size_precision=SIZE_PRECISION, price_increment=Price(10 ** -pp, pp),
                   size_increment=Quantity(10 ** -SIZE_PRECISION, SIZE_PRECISION), ts_event=0, ts_init=0,
                   margin_init=Decimal(str(1 / leverage)), margin_maint=Decimal(str(0.5 / leverage)), maker_fee=friction, taker_fee=friction)
        engine.add_instrument(inst)
        bar_type = BarType.from_str(f"{inst.id}-{step}-{aggregation}-LAST-EXTERNAL")
        closes_at = (frame.index + pd.Timedelta(delta)).as_unit("ns").asi8      # Nautilus stamps a bar at its close
        cols = [frame[c].to_numpy(dtype="float64") for c in ("open", "high", "low", "close", "volume")]
        engine.add_data([Bar(bar_type=bar_type, open=Price(o, pp), high=Price(max(h, o, c), pp), low=Price(min(lo, o, c), pp), close=Price(c, pp),
                             volume=Quantity(min(max(v, 0.0), _MAX_BAR_VOLUME), SIZE_PRECISION), ts_event=int(t), ts_init=int(t))
                         for o, h, lo, c, v, t in zip(*cols, closes_at)])
        instruments[name], bar_types[name] = inst, bar_type
        for t in closes_at:
            expected[int(t)] = expected.get(int(t), 0) + 1

    index = pd.DatetimeIndex(sorted(set().union(*(f.index for f in bars.values()))), name="ts")
    exec_weights = weights.reindex(index=index).reindex(columns=names, fill_value=0.0).shift(lag)
    close_ns = (index + pd.Timedelta(delta)).as_unit("ns").asi8
    target_at = {int(t): row for t, row in zip(close_ns, exec_weights.to_numpy(dtype=float))}
    by_type = {str(bar_types[name]): i for i, name in enumerate(names)}
    inst_list = [instruments[name] for name in names]
    equity_points: dict[int, float] = {}

    class TargetWeights(Strategy):
        def on_start(self) -> None:
            self.last = np.full(len(names), np.nan)
            self.seen: dict[int, int] = {}
            for name in names:
                self.subscribe_bars(bar_types[name])

        def _equity(self) -> float:
            total = self.portfolio.account(venue).balance_total(USD).as_double()
            for i, inst in enumerate(inst_list):
                if self.last[i] == self.last[i]:
                    for position in self.cache.positions_open(instrument_id=inst.id):
                        total += position.unrealized_pnl(Price(self.last[i], inst.price_precision)).as_double()
            return total

        def on_bar(self, bar: Bar) -> None:
            i = by_type[str(bar.bar_type)]
            self.last[i] = bar.close.as_double()
            ts = bar.ts_event
            self.seen[ts] = self.seen.get(ts, 0) + 1
            if self.seen[ts] < expected[ts]:
                return                                   # wait until every instrument's bar for this timestamp has arrived
            equity = self._equity()
            equity_points[ts] = equity
            target = target_at.get(ts)
            if target is None or equity <= 0:
                return
            orders = []
            for j, inst in enumerate(inst_list):
                price = self.last[j]
                if not (target[j] == target[j]) or not (price == price) or self.seen.get(ts, 0) == 0:
                    continue                             # NaN weight = hold; no price yet = cannot trade
                current = float(self.portfolio.net_position(inst.id))
                gap = target[j] * equity / price - current
                if abs(gap * price) < tolerance * equity:
                    continue
                quantity = inst.make_qty(abs(gap))
                if quantity.as_double() > 0:
                    orders.append((gap, inst, quantity))
            for gap, inst, quantity in sorted(orders, key=lambda o: o[0]):     # sells first
                self.submit_order(self.order_factory.market(instrument_id=inst.id, order_side=OrderSide.BUY if gap > 0 else OrderSide.SELL, quantity=quantity))

    engine.add_strategy(TargetWeights(StrategyConfig()))
    engine.run()
    fills = engine.trader.generate_order_fills_report()
    commissions = sum(m.as_double() for m in engine.cache.account_for_venue(venue).commissions().values())
    engine.dispose()

    start_of = dict(zip((int(t) for t in close_ns), index))
    equity = pd.Series({start_of[t]: v for t, v in sorted(equity_points.items())}, name="equity").reindex(index).ffill().fillna(capital)
    equity.index.name = "ts"
    returns = equity.pct_change().fillna(0.0).rename("returns")
    metrics = summarize(returns.iloc[1:], periods_per_year)
    import nautilus_trader
    return BacktestResult(
        engine="nautilus", fidelity="bars", equity=equity, returns=returns, metrics=metrics,
        costs={"fees_spread_slippage_as_commission": commissions}, n_trades=int(len(fills)), trades=fills if len(fills) else None,
        meta={"capital": capital, "lag": lag, "tolerance": tolerance, "periods_per_year": periods_per_year, "nautilus_trader": nautilus_trader.__version__,
              "equity_marking": "account balance plus open positions marked at each bar close; fills occur after the mark, so each fill's cost shows on the next bar",
              "not_modelled": _unmodelled(models), "cost_models": {n: models[n].describe() for n in names}, **(meta or {})})
