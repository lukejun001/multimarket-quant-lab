"""NautilusTrader smoke backtest (seed for the real per-market adapter).

Runs a few hundred synthetic 1-minute bars for a crypto perpetual through the
low-level ``BacktestEngine`` API with a trivial EMA-cross strategy, a margin
account, a maker/taker fee model and a probabilistic-slippage fill model.

No network access, no credentials, no bundled data files required.

    python research/nautilus_smoke.py [n_bars]

The three shapes adapters will be written against are marked [VENUE],
[INSTRUMENT] and [DATA] below.
"""

from __future__ import annotations

import json
import sys
import time
from decimal import Decimal

import numpy as np
import pandas as pd

import nautilus_trader
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.models import FillModel
from nautilus_trader.backtest.models import MakerTakerFeeModel
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.currencies import BTC
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


# --------------------------------------------------------------------------- strategy
class EmaCrossConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal
    fast: int = 10
    slow: int = 30


class EmaCross(Strategy):
    """Always-in-the-market EMA cross using market orders (takes liquidity)."""

    def __init__(self, config: EmaCrossConfig) -> None:
        super().__init__(config)
        self.fast = ExponentialMovingAverage(config.fast)
        self.slow = ExponentialMovingAverage(config.slow)
        self.bars_seen = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.register_indicator_for_bars(self.config.bar_type, self.fast)
        self.register_indicator_for_bars(self.config.bar_type, self.slow)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        self.bars_seen += 1
        if not self.indicators_initialized():
            return
        iid = self.config.instrument_id
        want_long = self.fast.value >= self.slow.value
        if want_long and not self.portfolio.is_net_long(iid):
            self._flip(OrderSide.BUY)
        elif not want_long and not self.portfolio.is_net_short(iid):
            self._flip(OrderSide.SELL)

    def _flip(self, side: OrderSide) -> None:
        iid = self.config.instrument_id
        if not self.portfolio.is_flat(iid):
            self.close_all_positions(iid)
        self.submit_order(
            self.order_factory.market(
                instrument_id=iid,
                order_side=side,
                quantity=self.instrument.make_qty(self.config.trade_size),
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)


# --------------------------------------------------------------------------- data
def synthetic_bars(n: int, seed: int = 7) -> pd.DataFrame:
    """OHLCV frame in the shape BarDataWrangler wants.

    [DATA] index: tz-aware UTC DatetimeIndex (bar CLOSE time -> ts_event);
           columns: open, high, low, close (float), volume optional.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = 40_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0012, n)))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0.0, 6.0, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + wick,
            "low": np.minimum(open_, close) - wick,
            "close": close,
            "volume": rng.uniform(5.0, 50.0, n),
        },
        index=idx,
    ).round(1)


def bars_from_frame(df: pd.DataFrame, bar_type: BarType, instrument) -> list[Bar]:
    """Build Nautilus ``Bar`` objects straight from an OHLCV frame.

    Deliberately NOT ``BarDataWrangler(bar_type, instrument).process(df)``:
    on nautilus_trader 1.231.0 + pandas 3.1.1 that raises
    ``ValueError: buffer source array is read-only`` (wranglers.pyx
    ``_build_bar(double[:] values, ...)`` needs a writable buffer, and pandas 3
    copy-on-write returns a read-only ``DataFrame.values`` for a single-dtype
    frame). Direct construction has no such dependency on pandas internals.
    """
    pp, sp = instrument.price_precision, instrument.size_precision
    ts = df.index.tz_convert("UTC").as_unit("ns").asi8
    cols = (df[c].to_numpy(dtype="float64") for c in ("open", "high", "low", "close", "volume"))
    return [
        Bar(
            bar_type=bar_type,
            open=Price(o, pp),
            high=Price(h, pp),
            low=Price(lo, pp),
            close=Price(c, pp),
            volume=Quantity(v, sp),
            ts_event=int(t),
            ts_init=int(t),
        )
        for o, h, lo, c, v, t in zip(*cols, ts)
    ]


def main(n_bars: int = 500) -> dict:
    t0 = time.perf_counter()

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("SMOKE-001"),
            logging=LoggingConfig(log_level="ERROR"),
        ),
    )

    # [VENUE] one SimulatedExchange per venue: account type, OMS type, balances,
    # leverage, fill model and fee model are all venue-level.
    venue = Venue("SIM")
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USDT,
        starting_balances=[Money(100_000, USDT)],
        default_leverage=Decimal(5),
        fill_model=FillModel(prob_fill_on_limit=0.5, prob_slippage=0.5, random_seed=42),
        fee_model=MakerTakerFeeModel(),  # uses instrument.maker_fee / taker_fee
        bar_execution=True,
    )

    # [INSTRUMENT] explicit definition: precisions/increments, margin and fees
    # live on the instrument.
    instrument = CryptoPerpetual(
        instrument_id=InstrumentId(Symbol("BTCUSDT-PERP"), venue),
        raw_symbol=Symbol("BTCUSDT"),
        base_currency=BTC,
        quote_currency=USDT,
        settlement_currency=USDT,
        is_inverse=False,
        price_precision=1,
        price_increment=Price.from_str("0.1"),
        size_precision=3,
        size_increment=Quantity.from_str("0.001"),
        max_quantity=Quantity.from_str("1000.000"),
        min_quantity=Quantity.from_str("0.001"),
        max_notional=None,
        min_notional=Money(10.00, USDT),
        max_price=Price.from_str("1000000.0"),
        min_price=Price.from_str("0.1"),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
        maker_fee=Decimal("0.0002"),
        taker_fee=Decimal("0.0005"),
        ts_event=0,
        ts_init=0,
    )
    engine.add_instrument(instrument)

    # [DATA] DataFrame -> list[Bar], keyed by a BarType string
    # "<instrument_id>-<step>-<aggregation>-<price_type>-<EXTERNAL|INTERNAL>".
    bar_type = BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
    bars = bars_from_frame(synthetic_bars(n_bars), bar_type, instrument)
    engine.add_data(bars)

    strategy = EmaCross(
        EmaCrossConfig(
            instrument_id=instrument.id,
            bar_type=bar_type,
            trade_size=Decimal("0.100"),
        ),
    )
    engine.add_strategy(strategy)

    t1 = time.perf_counter()
    engine.run()
    t2 = time.perf_counter()

    fills = engine.trader.generate_order_fills_report()
    positions = engine.trader.generate_positions_report()
    account = engine.trader.generate_account_report(venue)
    orders = engine.cache.orders()
    result = engine.get_result()

    out = {
        "nautilus_trader": nautilus_trader.__version__,
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "bars_fed": len(bars),
        "bars_seen_by_strategy": strategy.bars_seen,
        "orders_total": len(orders),
        "orders_filled": sum(1 for o in orders if o.is_closed and o.filled_qty > 0),
        "fill_rows": int(len(fills)),
        "positions_total": int(len(positions)),
        "engine_total_orders": result.total_orders,
        "engine_total_positions": result.total_positions,
        "engine_total_events": result.total_events,
        "commissions": [str(c) for c in engine.cache.account_for_venue(venue).commissions().values()],
        "final_balance": str(account["total"].iloc[-1]) if len(account) else None,
        "setup_seconds": round(t1 - t0, 4),
        "run_seconds": round(t2 - t1, 4),
        "total_seconds": round(time.perf_counter() - t0, 4),
    }
    engine.dispose()
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    print(json.dumps(main(n), indent=2))
