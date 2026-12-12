"""Paper trading: a simulated account that fills against LIVE public quotes. No real orders, ever.

`PaperBroker` keeps cash and positions in a local JSON file. A simulated market order fills immediately at the
current ask (buy) or bid (sell) from the adapter's public quote, plus the cost model's slippage, and pays the
cost model's fee. Nothing leaves this machine except read-only quote requests; the broker holds no credentials
and has no code path to a venue's trading API (see `mqlab.safety`).

Typical use — run a registered strategy forward, one decision per completed bar:

    broker = PaperBroker("trend-demo", capital=100_000)
    broker.run_strategy("ts_momentum", ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"], params={"lookback": 60})
    broker.status()

Call `run_strategy` on a schedule (once per bar). It is idempotent within a bar: a bar that has already been
acted on is skipped.

The research pipeline (`mqlab.pipeline`) forward-tests promoted ideas through `step_to` on accounts opened with
`allow_short=True`: targets may then be negative, gross exposure is capped at 1x of equity, and `accrue_carry`
charges stock borrow and perpetual funding for the time actually held, from each venue's cost model and its
published funding series.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from mqlab import adapters, strategies
from mqlab.paths import data_dir
from mqlab.safety import LIVE_TRADING_ENABLED


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class PaperBroker:
    MODE = "paper"

    def __init__(self, name: str = "default", capital: float = 100_000.0, state_dir: str | Path | None = None, allow_short: bool = False):
        assert LIVE_TRADING_ENABLED is False
        self.path = Path(state_dir or os.environ.get("MQLAB_PAPER_DIR") or data_dir() / "paper") / f"{name}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.state = {"name": name, "mode": self.MODE, "created_at": _now(), "initial_capital": float(capital), "cash": float(capital),
                          "positions": {}, "fills": [], "equity_log": [], "last_bar": {}, "allow_short": bool(allow_short),
                          "carry_paid": 0.0, "carry_ts": None}
            self._save()
        self.allow_short = bool(self.state.get("allow_short", False))     # fixed when the account is opened

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # ---- market access (read-only) ------------------------------------------------------------------------
    @staticmethod
    def quote(instrument_id: str) -> dict[str, Any]:
        adapter_id, symbol = adapters.split_id(instrument_id)
        return adapters.get(adapter_id).live_quote(symbol)

    # ---- simulated execution ------------------------------------------------------------------------------
    def simulate_order(self, instrument_id: str, quantity: float, note: str = "") -> dict[str, Any]:
        """Fill `quantity` units (negative = sell) against the live quote, in memory. Returns the fill record."""
        if quantity == 0:
            raise ValueError("quantity must be non-zero")
        adapter_id, symbol = adapters.split_id(instrument_id)
        a = adapters.get(adapter_id)
        inst = a.instrument(symbol)
        if not inst.tradable:
            raise ValueError(f"{instrument_id} is a reference series, not a tradable instrument")
        cost, quote = a.cost_model(inst), a.fill_quote(symbol, quantity)
        touch = quote["ask"] if quantity > 0 else quote["bid"]
        price = touch * (1 + cost.slippage_bps / 1e4) if quantity > 0 else touch * (1 - cost.slippage_bps / 1e4)
        notional = price * quantity * inst.multiplier
        fee = cost.fee(price, abs(quantity) * inst.multiplier)
        held = float(self.state["positions"].get(instrument_id, 0.0))
        if not self.allow_short and quantity > 0 and notional + fee > self.state["cash"] + 1e-9 and held >= 0:
            raise ValueError(f"insufficient paper cash: need {notional + fee:.2f}, have {self.state['cash']:.2f} (no leverage in the paper account)")
        self.state["cash"] -= notional + fee
        new = held + quantity
        if abs(new) < 1e-12:
            self.state["positions"].pop(instrument_id, None)
        else:
            self.state["positions"][instrument_id] = new
        fill = {"ts": _now(), "instrument": instrument_id, "quantity": quantity, "price": price, "quote": quote, "fee": fee, "notional": notional,
                "mode": self.MODE, "note": note}
        self.state["fills"].append(fill)
        self._save()
        return fill

    def status(self, log: bool = False) -> dict[str, Any]:
        """Mark the account to the live mid quotes."""
        positions, value = {}, 0.0
        for instrument_id, quantity in self.state["positions"].items():
            adapter_id, symbol = adapters.split_id(instrument_id)
            quote = self.quote(instrument_id)
            mid = (quote["bid"] + quote["ask"]) / 2.0
            worth = quantity * mid * adapters.get(adapter_id).instrument(symbol).multiplier
            positions[instrument_id] = {"quantity": quantity, "mid": mid, "value": worth, "quote_source": quote.get("source")}
            value += worth
        equity = self.state["cash"] + value
        out = {"name": self.state["name"], "mode": self.MODE, "ts": _now(), "cash": self.state["cash"], "positions": positions, "equity": equity,
               "initial_capital": self.state["initial_capital"], "return": equity / self.state["initial_capital"] - 1.0,
               "n_fills": len(self.state["fills"]), "fees_paid": sum(f["fee"] for f in self.state["fills"]),
               "carry_paid": float(self.state.get("carry_paid", 0.0)), "allow_short": self.allow_short}
        if log:
            self.state["equity_log"].append({"ts": out["ts"], "equity": equity})
            self._save()
        return out

    def rebalance(self, weights: Mapping[str, float], min_trade_frac: float = 0.005, note: str = "") -> list[dict[str, Any]]:
        """Move the paper account to target `weights` (fractions of equity). Sells are sent before buys."""
        if self.allow_short:
            if sum(abs(w) for w in weights.values()) > 1.0 + 1e-9:
                raise ValueError("gross exposure is capped at 1x: the absolute weights must sum to at most 1")
        elif sum(max(w, 0.0) for w in weights.values()) > 1.0 + 1e-9 or any(w < 0 for w in weights.values()):
            raise ValueError("the paper account is long-only and unlevered: weights must be >= 0 and sum to at most 1")
        snapshot = self.status()
        equity, orders = snapshot["equity"], []
        for instrument_id in sorted(set(weights) | set(snapshot["positions"])):
            adapter_id, symbol = adapters.split_id(instrument_id)
            inst = adapters.get(adapter_id).instrument(symbol)
            quote = self.quote(instrument_id)
            mid = (quote["bid"] + quote["ask"]) / 2.0
            current = snapshot["positions"].get(instrument_id, {}).get("value", 0.0)
            gap = weights.get(instrument_id, 0.0) * equity - current
            if abs(gap) < min_trade_frac * equity:
                continue
            quantity = gap / (mid * inst.multiplier)
            if inst.lot_size:
                quantity = int(quantity / inst.lot_size) * inst.lot_size      # round toward zero to the venue's lot size
            if quantity:
                orders.append((instrument_id, quantity))
        fills = []
        for instrument_id, quantity in sorted(orders, key=lambda o: o[1]):   # sells (negative) first, to free cash
            if quantity > 0 and not self.allow_short:   # leave room for fees and the spread (a short-capable account is bounded by the gross cap)
                quote = self.quote(instrument_id)
                adapter_id, symbol = adapters.split_id(instrument_id)
                inst = adapters.get(adapter_id).instrument(symbol)
                affordable = self.state["cash"] * 0.995 / (quote["ask"] * inst.multiplier)
                quantity = min(quantity, int(affordable / inst.lot_size) * inst.lot_size if inst.lot_size else affordable)
                if quantity <= 0:
                    continue
            fills.append(self.simulate_order(instrument_id, quantity, note))
        return fills

    def run_strategy(self, strategy: str, instruments: Sequence[str], params: Mapping[str, Any] | None = None, interval: str = "1d",
                     lookback_bars: int = 400) -> dict[str, Any]:
        """One forward step: compute the strategy's weights on history up to the latest COMPLETED bar and rebalance to them."""
        from mqlab.api import Lab
        spec = strategies.STRATEGIES[strategy]
        end = pd.Timestamp.now(tz="UTC")
        per_day = {"1d": 1, "1h": 24, "4h": 6, "15m": 96, "5m": 288, "1m": 1440}.get(interval, 1)
        start = end - pd.Timedelta(days=int(lookback_bars / per_day * 1.6) + 5)
        frames = {i: adapters.get(adapters.split_id(i)[0]).fetch(adapters.split_id(i)[1], adapters.base.DataKind.BARS, start, None, interval)["close"] for i in instruments}
        closes = pd.DataFrame(frames).sort_index()
        bar = closes.index[-1].isoformat()
        key = f"{strategy}|{interval}|{','.join(instruments)}"
        if self.state["last_bar"].get(key) == bar:
            return {"acted": False, "reason": f"bar {bar} already handled", "status": self.status()}
        ppy = Lab()._periods_per_year(list(instruments), interval, closes.index)
        weights = strategies.run(strategy, closes, {"periods_per_year": ppy}, **dict(params or {})).iloc[-1]
        target = {i: float(max(w, 0.0)) for i, w in weights.items() if w == w}   # NaN = hold: leave that instrument out of the rebalance
        held_out = [i for i, w in weights.items() if w != w]
        current = self.status()
        for instrument_id in held_out:
            target[instrument_id] = current["positions"].get(instrument_id, {}).get("value", 0.0) / current["equity"]
        total = sum(target.values())
        if total > 1.0:
            target = {i: w / total for i, w in target.items()}
        fills = self.rebalance(target, note=f"{spec.name} {dict(params or {})} @ {bar}")
        self.state["last_bar"][key] = bar
        self._save()
        return {"acted": True, "bar": bar, "target_weights": target, "fills": fills, "status": self.status(log=True),
                "note": "long-only and unlevered: short signals are held as cash"}

    # ---- forward testing of promoted ideas (used by mqlab.pipeline) ----------------------------------------
    def accrue_carry(self) -> dict[str, Any]:
        """Charge what holding the current positions has cost since the last accrual: borrow on shorts (cost model's
        annual rate x time held) and perpetual funding (the venue's published rates over that time; longs pay a
        positive rate). Positions are valued at the live mid, so this approximates a continuous accrual."""
        now = pd.Timestamp.now(tz="UTC")
        last = pd.Timestamp(self.state["carry_ts"]) if self.state.get("carry_ts") else None
        out: dict[str, Any] = {"borrow": 0.0, "funding": 0.0, "notes": []}
        if last is not None and self.state["positions"]:
            years = (now - last).total_seconds() / (365.25 * 86400)
            for instrument_id, quantity in self.state["positions"].items():
                adapter_id, symbol = adapters.split_id(instrument_id)
                a = adapters.get(adapter_id)
                inst = a.instrument(symbol)
                cost, quote = a.cost_model(inst), a.live_quote(symbol)
                value = quantity * (quote["bid"] + quote["ask"]) / 2.0 * inst.multiplier
                if value < 0:
                    out["borrow"] += -value * cost.borrow_bps_annual / 1e4 * years
                if cost.has_funding:
                    try:
                        rates = a.fetch(symbol, adapters.base.DataKind.FUNDING, last, None, "native")["rate"]
                        out["funding"] += value * float(rates[rates.index > last].sum())
                    except Exception as exc:  # a missed funding accrual is reported, never hidden
                        out["notes"].append(f"funding not accrued for {instrument_id}: {type(exc).__name__}: {exc}"[:200])
            paid = out["borrow"] + out["funding"]
            self.state["cash"] -= paid
            self.state["carry_paid"] = float(self.state.get("carry_paid", 0.0)) + paid
        self.state["carry_ts"] = now.isoformat()
        self._save()
        return out

    def step_to(self, key: str, bar: str, weights: Mapping[str, float], note: str = "") -> dict[str, Any]:
        """One forward step for a frozen rule: move to the target `weights` computed on the completed bar `bar`.
        A NaN weight holds that instrument. Idempotent: a `key` already stepped on `bar` does nothing."""
        if self.state["last_bar"].get(key) == bar:
            return {"acted": False, "reason": f"bar {bar} already handled"}
        carry = self.accrue_carry()
        current = self.status()
        target = {}
        for instrument_id, w in weights.items():
            if w != w:      # NaN = hold: keep whatever weight the position has drifted to
                target[instrument_id] = current["positions"].get(instrument_id, {}).get("value", 0.0) / current["equity"]
            else:
                target[instrument_id] = float(w) if self.allow_short else float(max(w, 0.0))
        gross = sum(abs(w) for w in target.values())
        if gross > 1.0:
            target = {i: w / gross for i, w in target.items()}
        fills = self.rebalance(target, note=note or f"{key} @ {bar}")
        self.state["last_bar"][key] = bar
        self._save()
        after = self.status(log=True)
        # A target the account could not reach (one futures contract can be worth more than the whole allocation) is
        # reported: a forward test that silently holds cash instead is not testing the idea.
        unreached = {i: {"target": w, "held": after["positions"].get(i, {}).get("value", 0.0) / after["equity"]} for i, w in target.items()
                     if abs(w - after["positions"].get(i, {}).get("value", 0.0) / after["equity"]) > 0.02}
        return {"acted": True, "bar": bar, "target_weights": target, "fills": fills, "carry": carry, "status": after, "unreached": unreached}
