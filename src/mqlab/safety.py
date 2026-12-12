"""Real-money trading is disabled in this project. This module is the single place that says so.

Nothing in `mqlab` holds exchange trading credentials or submits orders to a live venue. Adapters fetch public
or read-only data; engines simulate; the paper broker fills against public quotes in memory. Any future code
path that could place a real order must call `assert_no_live_trading()` first, which always raises.
"""
from __future__ import annotations

LIVE_TRADING_ENABLED = False

#: Method names an adapter must never expose. Enforced by tests/test_core_framework.py.
FORBIDDEN_ADAPTER_METHODS = ("submit_order", "place_order", "create_order", "cancel_order", "withdraw", "transfer", "sign_transaction", "send_transaction")


class LiveTradingDisabled(RuntimeError):
    pass


def assert_no_live_trading(action: str = "live order") -> None:
    raise LiveTradingDisabled(f"refused: {action}. mqlab is research, backtest and paper trading only; real-money trading is disabled.")
