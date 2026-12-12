"""Deribit — crypto options, dated futures and perpetuals from the public, keyless API. Data research only.

Hosts (both verified reachable from the US on 2026-11-20; Deribit does not accept US persons for TRADING):
  * `www.deribit.com/api/v2/public`      chart bars, funding, DVOL, delivery prices, live instruments and tickers.
  * `history.deribit.com/api/v2/public`  the complete trade tape and the metadata of EXPIRED instruments.
    Option trades go back to 2016-11-29, expired futures are listed back to 2016-07-15, and `get_instrument` answers
    for any expired contract by name (checked on a 2017 option). The list of all expired options is a single ~78 MB
    response, which this adapter deliberately never downloads: expired options are addressed by name or discovered
    from the tape (`list_instruments(kind="option", expired=True, expiry=...)`). Chart bars for dated futures exist
    from about June 2018; older contracts have trades only.

Symbols are Deribit's own names, plus three reference series per currency:
  `BTC-PERPETUAL`, `BTC_USDC-PERPETUAL`   perpetuals (inverse, coin-settled / linear, USDC-settled)
  `BTC-27DEC24`                           a dated future, expiring 08:00 UTC on that day
  `BTC-27DEC24-100000-C`                  a European, cash-settled option (strike 100000, call)
  `BTC-DVOL`      (curve)                 Deribit's 30-day implied-volatility index, in annualised percent
  `BTC-DELIVERY`  (curve)                 the published delivery price per day (30-minute index TWAP before 08:00 UTC)
  `BTC-OPTIONS`   (trades)                the tape of ALL option trades of that currency in a window, with expiry, strike and type

Units — everything is served in USD per ONE unit of the underlying coin, and sizes/volumes in coins, so `multiplier` is 1:
  * BTC/ETH options are quoted in the coin (inverse). Each trade carries the index at that moment, so
    USD price = native price x index price of that trade: an option quoted at 0.05 BTC with the index at 60,000 is
    3,000 USD per BTC of notional. The quoted price is kept as `price_native` / `close_native`. This is what a
    USD-based account pays if it buys the coin premium at the trade-time index. USDC-settled linear options are
    already quoted in USDC, which is treated as USD.
  * Inverse futures and perpetuals are quoted in USD per coin, with contracts of 10 USD (1 USD for ETH). The USD value
    of an inverse position's coin PnL at the exit price is notional x (P1 / P0 - 1), i.e. exactly that of holding
    notional / P0 coins, so they are served as plain USD-linear exposure with volume converted to coins. The coin
    collateral's own price exposure is not part of the contract and is not modelled.

Bars
  * Futures and perpetuals: built from the venue's hourly chart bars. Deribit's own "1D" bars run 08:00 to 08:00 UTC,
    so the `1d` bars here are the hourly bars aggregated on UTC calendar days and stamped at 00:00. The chart feed
    repeats the last close through hours without a trade and after expiry; those rows are dropped (a gap stays a gap).
  * Options: built from the contract's real trades. Options trade sparsely, so ONLY PERIODS WITH TRADES are returned.
  * An expired contract's final bar (the one ending at expiry: 07:00 for `1h`, the expiry day for `1d`) closes at
    its real settlement: the delivery price for a future, max(0, +/-(delivery - strike)) for an option — 0.0 for a
    worthless one, in which case `df.attrs["allow_nonpositive"]` is set. `settlement` flags that bar and `last_trade`
    keeps the last traded price.

Funding: Deribit has no discrete funding events. Funding accrues continuously on the premium of mark over index
and is realised into session PnL. The API reports, per hour, `interest_1h` — the funding accrued over the hour
ending at the timestamp, as a fraction of notional — and `interest_8h`, the trailing eight-hour sum. The canonical
`rate` is `interest_1h` stamped at the end of its hour (one event per hour, positive = longs pay); `interest_8h`
is kept for reference and must not be summed. History starts 2019-04-30.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

WWW = "https://www.deribit.com/api/v2/public/"
HIST = "https://history.deribit.com/api/v2/public/"
FEES_URL = "https://support.deribit.com/hc/en-us/articles/25944746248989-Fees"
OPTION_FEE_CAP = 0.125                                    # published: an option fee never exceeds 12.5 % of the option's value
DELIVERY_FEE = {"future": 0.00025, "option": 0.00015}     # published; weekly futures and daily options are exempt
OPTION_HALF_SPREAD_FRAC = 0.025                           # assumption, see cost_model
MAX_TRADE_PAGES = 60                                      # 10,000 trades a page
_OPTION = re.compile(r"^([A-Z0-9_]+)-(\d{1,2}[A-Z]{3}\d{2})-([0-9d]+)-([CP])$")
_REFERENCE = re.compile(r"^([A-Z0-9_]+)-(DVOL|DELIVERY|OPTIONS)$")
_CURATED = ("BTC-PERPETUAL", "ETH-PERPETUAL", "BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL", "BTC-DVOL", "ETH-DVOL", "BTC-DELIVERY", "ETH-DELIVERY")
_OHLC = ["open", "high", "low", "close"]
_HOUR, _DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def expiry_code(day: Any) -> str:
    """Deribit's date code for an expiry day: 2024-08-09 -> "9AUG24"."""
    day = pd.Timestamp(day)
    return f"{day.day}{day:%b}{day:%y}".upper()


def parse_option_name(name: str) -> tuple[str, pd.Timestamp, float, str]:
    """("BTC", expiry at 08:00 UTC, strike, "call" | "put") from a name like BTC-27DEC24-100000-C."""
    match = _OPTION.match(name)
    if not match:
        raise ValueError(f"{name!r} is not a Deribit option name")
    expiry = pd.Timestamp(pd.to_datetime(match.group(2).title(), format="%d%b%y"), tz="UTC") + pd.Timedelta(hours=8)
    return match.group(1), expiry, float(match.group(3).replace("d", ".")), "call" if match.group(4) == "C" else "put"


def settlement_value(instrument: Instrument, delivery_price: float) -> float:
    """What one unit of an expired contract settles at, in USD: the delivery price (future) or the intrinsic value (option)."""
    if instrument.market_type is not MarketType.CRYPTO_OPTION:
        return float(delivery_price)
    sign = 1.0 if instrument.option_type == "call" else -1.0
    return max(0.0, sign * (float(delivery_price) - float(instrument.strike)))


@register
class Deribit(MarketAdapter):
    id = "deribit"
    name = "Deribit options, dated futures and perpetuals (public data)"
    market_types = (MarketType.CRYPTO_OPTION, MarketType.CRYPTO_FUTURE, MarketType.CRYPTO_PERP)
    source_url = "https://docs.deribit.com/"
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.TRADES, DataKind.FUNDING, DataKind.CURVE)
    intervals = ("1d", "1h")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "trades"
    limitations = {
        MarketType.CRYPTO_OPTION: "History is the trade tape only (price, size, side, trade implied volatility, index): no historical quotes, "
                                  "order books or greeks surface, so option bars exist only for periods with trades and are sparse for far strikes. "
                                  "The full list of expired options is not downloaded: expired contracts are addressed by name or found on the tape. "
                                  "Coin-quoted premiums are converted to USD at each trade's index price. Margin, portfolio margin and liquidation "
                                  "are not modelled. Deribit does not accept US persons for trading: data research only.",
        MarketType.CRYPTO_FUTURE: "Chart bars for dated futures start about June 2018 (older contracts: trades only). Daily bars are hourly bars "
                                  "aggregated on UTC days, with the final bar set to the published delivery price. Inverse contracts are treated as "
                                  "USD-linear exposure; the coin collateral's own exposure, margin and liquidation are not modelled. The delivery fee "
                                  "is not charged by the bar engine (use `delivery_fee`). No US persons: data research only.",
        MarketType.CRYPTO_PERP: "Funding history starts 2019-04-30 (BTC-PERPETUAL listed 2018-08-14); Deribit funds continuously and the series is "
                                "its hourly accrual. Margin and liquidation are not modelled. No US persons: data research only.",
    }
    verify_spec = (
        {"symbol": "BTC-PERPETUAL", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-04-01", "min_rows": 91},
        {"symbol": "BTC-27DEC24", "kind": "bars", "interval": "1d", "start": "2024-10-01", "end": "2025-01-10", "min_rows": 88},
        {"symbol": "BTC-27DEC24-100000-C", "kind": "bars", "interval": "1d", "start": "2024-12-20", "end": "2024-12-28", "min_rows": 8},
        {"symbol": "BTC-PERPETUAL", "kind": "funding", "interval": "native", "start": "2024-03-01", "end": "2024-03-15", "min_rows": 336},
        {"symbol": "BTC-DVOL", "kind": "curve", "interval": "1d", "start": "2022-10-20", "end": "2022-11-20", "min_rows": 31},
    )
    research_universes = {
        "perps": {"symbols": ["BTC-PERPETUAL", "ETH-PERPETUAL"], "interval": "1d", "start": "2019-05-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.3)
        self._instruments: dict[str, Instrument] = {}
        self._delivery_pages: dict[tuple[str, int], tuple[int, list[tuple[pd.Timestamp, float]]]] = {}
        self._underlying: dict[str, float] = {}

    def _call(self, host: str, method: str, **params: Any) -> Any:
        url = host + method
        payload = self.http.get_json(url, params=params, timeout=90)
        if not isinstance(payload, dict) or "result" not in payload:
            raise HttpError(url, 400, json.dumps(payload)[:300])
        return payload["result"]

    # ---- instruments --------------------------------------------------------------------------------------
    def _build(self, record: dict[str, Any], specs_from: str | None = None) -> Instrument:
        """An `Instrument` from one of the venue's own instrument records."""
        name, kind, base = record["instrument_name"], record["kind"], record["base_currency"]
        if kind not in ("future", "option"):
            raise KeyError(f"deribit: {name} is a {kind}; only futures, perpetuals and options are served")
        perpetual = record.get("settlement_period") == "perpetual"
        inverse = record.get("settlement_currency", base) == base
        expiry = None if perpetual else pd.Timestamp(int(record["expiration_timestamp"]), unit="ms", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        market = MarketType.CRYPTO_OPTION if kind == "option" else MarketType.CRYPTO_PERP if perpetual else MarketType.CRYPTO_FUTURE
        meta = {"kind": kind, "inverse": inverse, "settlement_currency": record.get("settlement_currency"), "native_quote": record.get("quote_currency"),
                "contract_size": record.get("contract_size"), "tick_size_native": record.get("tick_size"), "tick_size_steps": record.get("tick_size_steps", []),
                "settlement_period": record.get("settlement_period"), "maker_commission": record.get("maker_commission"),
                "taker_commission": record.get("taker_commission"), "max_leverage": record.get("max_leverage"),
                "creation_timestamp": record.get("creation_timestamp"), "is_active": record.get("is_active"),
                "price_unit": "USD per 1 unit of the underlying" + (" (native coin price x index price)" if inverse and kind == "option" else "")}
        if kind == "option":
            meta["style"] = "European, cash-settled, exercised automatically at the 08:00 UTC delivery price"
        if specs_from:
            meta["specs_from"] = specs_from
        return Instrument(adapter=self.id, symbol=name, market_type=market, name=name, base=base, quote="USD", multiplier=1.0,
                          tick_size=record.get("tick_size"), lot_size=record.get("min_trade_amount"), expiry=expiry,
                          strike=record.get("strike"), option_type=record.get("option_type"), underlying=record.get("price_index"),
                          settlement="cash", meta=meta)

    def _reference(self, symbol: str) -> Instrument | None:
        match = _REFERENCE.match(symbol)
        if not match:
            return None
        prefix, series = match.groups()
        if series == "DVOL":
            return Instrument(self.id, symbol, MarketType.CRYPTO_OPTION, name=f"Deribit {prefix} volatility index (DVOL)", base=prefix, quote="vol points",
                              settlement="none", tradable=False, meta={"unit": "annualised implied volatility in percent, 30-day horizon", "currency": prefix})
        index_name = prefix.lower() + ("" if "_" in prefix else "_usd")
        if series == "DELIVERY":
            return Instrument(self.id, symbol, MarketType.CRYPTO_FUTURE, name=f"Deribit {index_name} delivery prices", base=prefix.split("_")[0], settlement="none",
                              tradable=False, underlying=index_name, meta={"index_name": index_name, "note": "30-minute TWAP of the index before 08:00 UTC"})
        return Instrument(self.id, symbol, MarketType.CRYPTO_OPTION, name=f"All Deribit {prefix} option trades (tape)", base=prefix, settlement="none",
                          tradable=False, meta={"currency": prefix, "note": "trades only; request short windows"})

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._instruments:
            reference = self._reference(symbol)
            if reference is None:
                record = None
                for host in (HIST, WWW):          # the history host also knows every expired contract
                    try:
                        record = self._call(host, "get_instrument", instrument_name=symbol)
                        break
                    except HttpError as exc:
                        if exc.status != 400:
                            raise
                if record is None:
                    raise KeyError(f"deribit has no instrument named {symbol!r}")
                reference = self._build(record)
            self._instruments[symbol] = reference
        return self._instruments[symbol]

    def list_instruments(self, kind: str | None = None, currency: str = "BTC", expired: bool = False, expiry: Any = None, **_: Any) -> list[Instrument]:
        """With no arguments: a curated set (the BTC and ETH perpetuals and the reference series).

        `kind="future"` (dated futures and perpetuals) or `kind="option"` lists every LIVE contract of `currency`.
        `expired=True` lists expired dated futures (all of them, back to 2016). For expired options give `expiry`
        (a date): the contracts returned are those that TRADED in the 24 hours before that expiry, read off the trade
        tape, with contract specifications taken from one of them (`meta["specs_from"]`)."""
        if kind is None:
            return [self.instrument(s) for s in _CURATED]
        if kind not in ("future", "option"):
            raise ValueError("kind must be 'future' or 'option'")
        if kind == "option" and expired:
            if expiry is None:
                raise ValueError("expired options are listed per expiry: pass expiry='YYYY-MM-DD'")
            day = pd.Timestamp(expiry).tz_localize(None).normalize().tz_localize("UTC")
            tape = self._tape(currency, day - pd.Timedelta(hours=16), day + pd.Timedelta(hours=8))
            names = sorted(tape.loc[tape["expiry"] == day.strftime("%Y-%m-%d"), "instrument"].unique())
            if not names:
                return []
            template = self._call(HIST, "get_instrument", instrument_name=names[0])
            out = []
            for name in names:
                _, _, strike, option_type = parse_option_name(name)
                out.append(self._build({**template, "instrument_name": name, "strike": strike, "option_type": option_type}, specs_from=names[0]))
            return out
        records = self._call(HIST if expired else WWW, "get_instruments", currency=currency, kind=kind, expired="true" if expired else "false")
        return [self._build(r) for r in records]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        inst = self.instrument(symbol)
        now = _now()
        end = min(end, now) if end is not None else now
        reference = _REFERENCE.match(symbol)
        if kind is DataKind.CURVE:
            if not reference or reference.group(2) == "OPTIONS":
                raise ValueError("deribit curves are <CCY>-DVOL and <CCY>-DELIVERY")
            if reference.group(2) == "DVOL":
                return self._dvol(reference.group(1), start if start is not None else pd.Timestamp("2021-03-24", tz="UTC"), end, interval)
            return self._delivery(inst.meta["index_name"], start if start is not None else end - pd.Timedelta(days=90), end)
        if kind is DataKind.TRADES:
            if reference:
                if reference.group(2) != "OPTIONS":
                    raise ValueError(f"{symbol} is a curve, not a traded contract")
                return self._tape(reference.group(1), start if start is not None else end - _HOUR, end)
            return self._trades(inst, start, end)
        if reference:
            raise ValueError(f"{symbol} is served as {'trades' if reference.group(2) == 'OPTIONS' else 'curve'}, not {kind.value}")
        if kind is DataKind.FUNDING:
            if inst.market_type is not MarketType.CRYPTO_PERP:
                raise ValueError(f"{symbol} is not a perpetual: no funding")
            return self._funding(symbol, start if start is not None else end - pd.Timedelta(days=30), end)
        if interval not in self.intervals:
            raise ValueError(f"interval must be one of {list(self.intervals)}")
        return self._bars(inst, start, end, interval)

    def _lifetime(self, inst: Instrument) -> tuple[pd.Timestamp, pd.Timestamp | None]:
        created = pd.Timestamp(int(inst.meta["creation_timestamp"]), unit="ms", tz="UTC")
        return created, (pd.Timestamp(inst.expiry) if inst.expiry else None)

    def _bars(self, inst: Instrument, start: pd.Timestamp | None, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        created, expiry = self._lifetime(inst)
        now = _now()
        freq, step = ("D", _DAY) if interval == "1d" else ("h", _HOUR)
        expired = expiry is not None and expiry <= now
        final = (expiry - pd.Timedelta(milliseconds=1)).floor(freq) if expired else None        # the bar that ends at expiry
        lo = created.floor(freq) if start is None else max(start.ceil(freq), created.floor(freq))
        hi = max(min(end.ceil(freq), now.floor("h"), expiry if expiry is not None else now), lo)
        if inst.market_type is MarketType.CRYPTO_OPTION:
            trades = self._trades(inst, lo, hi)
            grouped = trades.groupby(trades.index.floor(freq))
            frame = pd.DataFrame({"open": grouped["price"].first(), "high": grouped["price"].max(), "low": grouped["price"].min(),
                                  "close": grouped["price"].last(), "volume": grouped["size"].sum(), "close_native": grouped["price_native"].last(),
                                  "index_price": grouped["index_price"].last(), "iv": grouped["iv"].last(), "trades": grouped["size"].count()})
        else:
            hours = self._chart(inst.symbol, lo, hi)
            hours = hours[hours["volume"] > 0]                   # the feed repeats the last close through hours with no trade: not bars
            if interval == "1d":
                grouped = hours.groupby(hours.index.floor("D"))
                frame = pd.DataFrame({"open": grouped["open"].first(), "high": grouped["high"].max(), "low": grouped["low"].min(),
                                      "close": grouped["close"].last(), "volume": grouped["volume"].sum(), "volume_usd": grouped["volume_usd"].sum()})
            else:
                frame = hours
        frame = frame.astype(float)
        frame.index = to_utc_index(frame.index)
        frame = frame[(frame.index + step <= now) | (frame.index == final if expired else False)]     # completed bars only
        frame["last_trade"] = frame["close"]
        settled = expired and (start is None or final >= start) and final < end
        if settled:
            delivery = self.delivery_price(inst.underlying, expiry)
            value = settlement_value(inst, delivery)
            if final not in frame.index:                            # nothing traded in the final period: the settlement is its only price
                frame.loc[final, ["open", "high", "low", "volume"]] = [value, value, value, 0.0]
                frame = frame.sort_index()
            frame.loc[final, ["high", "low", "close"]] = [max(frame.at[final, "high"], value), min(frame.at[final, "low"], value), value]
            if inst.market_type is MarketType.CRYPTO_OPTION:
                frame.loc[final, ["close_native", "index_price"]] = [value / delivery if inst.meta["inverse"] else value, delivery]
                frame["trades"] = frame["trades"].fillna(0.0)
        frame["settlement"] = (frame.index == final) if settled else False
        frame = frame[(frame.index < end) & ((frame.index >= start) if start is not None else True)]
        if len(frame) and (frame[_OHLC] <= 0).any().any():
            frame.attrs["allow_nonpositive"] = True                 # an option that expired worthless settles at exactly 0.0
        return frame

    def _chart(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly chart bars with a stamp in [start, end). The endpoint returns at most 5000 bars (the latest in the range)."""
        parts, cursor = [], start
        while cursor < end:
            stop = min(cursor + 4800 * _HOUR, end)
            res = self._call(WWW, "get_tradingview_chart_data", instrument_name=symbol, start_timestamp=_ms(cursor), end_timestamp=_ms(stop) - 1, resolution="60")
            if res.get("ticks"):
                parts.append(pd.DataFrame({"open": res["open"], "high": res["high"], "low": res["low"], "close": res["close"], "volume": res["volume"],
                                           "volume_usd": res["cost"]}, index=to_utc_index(res["ticks"], unit="ms"), dtype=float))
            cursor = stop
        if not parts:
            return pd.DataFrame({c: pd.Series(dtype=float) for c in (*_OHLC, "volume", "volume_usd")}, index=to_utc_index([]))
        frame = pd.concat(parts)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame[(frame.index >= start) & (frame.index < end)]

    def _trade_rows(self, method: str, start: pd.Timestamp, end: pd.Timestamp, **params: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        cursor, end_ms = _ms(start), _ms(end)
        if cursor >= end_ms:
            return rows
        for _ in range(MAX_TRADE_PAGES):
            res = self._call(HIST, method, start_timestamp=cursor, end_timestamp=end_ms - 1, count=10000, sorting="asc", **params)
            batch = [t for t in res["trades"] if t["trade_id"] not in seen]
            rows.extend(batch)
            seen.update(t["trade_id"] for t in batch)
            if not res.get("has_more") or not res["trades"]:
                return rows
            last = int(res["trades"][-1]["timestamp"])
            cursor = last if last > cursor else last + 1
        raise ValueError(f"deribit: more than {MAX_TRADE_PAGES * 10000} trades in that window; request a shorter one")

    @staticmethod
    def _trade_frame(rows: list[dict[str, Any]], option: bool, inverse: bool | None = None) -> pd.DataFrame:
        raw = pd.DataFrame(rows, columns=["timestamp", "instrument_name", "price", "amount", "direction", "index_price", "mark_price", "iv", "trade_id"])
        native, index, amount = raw["price"].astype(float), raw["index_price"].astype(float), raw["amount"].astype(float)
        coin_quoted = pd.Series(inverse, index=raw.index) if inverse is not None else ~raw["instrument_name"].str.split("-").str[0].str.contains("_")
        if option:      # coin-quoted premium -> USD at the index of that trade; `amount` is already in coins
            price, size = native.where(~coin_quoted, native * index), amount
        else:           # futures are quoted in USD; an inverse contract's `amount` is USD notional
            price, size = native, amount.where(~coin_quoted, amount / native)
        frame = pd.DataFrame({"price": price.to_numpy(), "size": size.to_numpy(), "side": raw["direction"].to_numpy(), "price_native": native.to_numpy(),
                              "index_price": index.to_numpy(), "mark_price_native": pd.to_numeric(raw["mark_price"], errors="coerce").to_numpy(),
                              "instrument": raw["instrument_name"].to_numpy(), "trade_id": raw["trade_id"].astype(str).to_numpy()},
                             index=to_utc_index(raw["timestamp"].astype("int64").to_numpy(), unit="ms"))
        if option:
            frame.insert(3, "iv", (pd.to_numeric(raw["iv"], errors="coerce") / 100.0).to_numpy())     # the venue quotes percent; served as a fraction
        return frame

    def _trades(self, inst: Instrument, start: pd.Timestamp | None, end: pd.Timestamp) -> pd.DataFrame:
        """Every trade of one contract in [start, end): USD `price`, `size` in coins, taker `side`, and `iv` for options.
        With no `start`: an option's whole life, or the last day of a future or perpetual (their tapes are large)."""
        created, expiry = self._lifetime(inst)
        option = inst.market_type is MarketType.CRYPTO_OPTION
        end = min(end, expiry) if expiry is not None else end
        if start is None:
            start = created if option else end - _DAY
        rows = self._trade_rows("get_last_trades_by_instrument_and_time", max(start, created.floor("h")), end, instrument_name=inst.symbol)
        return self._trade_frame(rows, option, bool(inst.meta["inverse"]))

    def _tape(self, currency: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """All option trades of `currency` in [start, end), with each contract's expiry date, strike and type parsed from its name."""
        rows = [t for t in self._trade_rows("get_last_trades_by_currency_and_time", start, end, currency=currency, kind="option") if _OPTION.match(t["instrument_name"])]
        frame = self._trade_frame(rows, option=True)
        parsed = {name: parse_option_name(name) for name in frame["instrument"].unique()}
        frame["expiry"] = [parsed[n][1].strftime("%Y-%m-%d") for n in frame["instrument"]]
        frame["strike"] = [parsed[n][2] for n in frame["instrument"]]
        frame["option_type"] = [parsed[n][3] for n in frame["instrument"]]
        return frame

    def _funding(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly funding accruals stamped in [start, end): `rate` is the fraction of notional longs paid over the hour ending at the stamp."""
        rows: dict[int, dict[str, Any]] = {}
        cursor = start - _HOUR
        while cursor < end:                       # at most 744 rows a request
            stop = min(cursor + pd.Timedelta(days=30), end)
            for row in self._call(WWW, "get_funding_rate_history", instrument_name=symbol, start_timestamp=_ms(cursor), end_timestamp=_ms(stop)):
                rows[int(row["timestamp"])] = row
            cursor = stop
        stamps = sorted(t for t in rows if _ms(start) <= t < _ms(end))
        frame = pd.DataFrame({"rate": [float(rows[t]["interest_1h"]) for t in stamps], "interest_8h": [float(rows[t]["interest_8h"]) for t in stamps],
                              "index_price": [float(rows[t]["index_price"]) for t in stamps]}, index=to_utc_index(stamps, unit="ms"), dtype=float)
        frame.attrs["allow_nonpositive"] = True
        return frame

    def _dvol(self, currency: str, start: pd.Timestamp, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        if interval not in self.intervals:
            raise ValueError(f"interval must be one of {list(self.intervals)}")
        resolution, step = ("1D", _DAY) if interval == "1d" else ("3600", _HOUR)
        rows: dict[int, list[float]] = {}
        stop = _ms(end) - 1
        while stop >= _ms(start):                 # 1000 rows a request, newest first, with a continuation stamp for the older ones
            res = self._call(WWW, "get_volatility_index_data", currency=currency, start_timestamp=_ms(start), end_timestamp=stop, resolution=resolution)
            for row in res["data"]:
                rows[int(row[0])] = row
            if not res.get("continuation") or not res["data"]:
                break
            stop = int(res["continuation"])
        now_ms = _ms(_now() - step)
        stamps = sorted(t for t in rows if _ms(start) <= t < _ms(end) and t <= now_ms)
        return pd.DataFrame({"dvol": [float(rows[t][4]) for t in stamps], "dvol_open": [float(rows[t][1]) for t in stamps],
                             "dvol_high": [float(rows[t][2]) for t in stamps], "dvol_low": [float(rows[t][3]) for t in stamps]},
                            index=to_utc_index(stamps, unit="ms"), dtype=float)

    def _delivery_page(self, index_name: str, offset: int) -> tuple[int, list[tuple[pd.Timestamp, float]]]:
        key = (index_name, offset)
        if key not in self._delivery_pages:
            res = self._call(WWW, "get_delivery_prices", index_name=index_name, offset=offset, count=100)
            self._delivery_pages[key] = (int(res["records_total"]), [(pd.Timestamp(r["date"], tz="UTC"), float(r["delivery_price"])) for r in res["data"]])
        return self._delivery_pages[key]

    def _delivery(self, index_name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Published delivery prices stamped (date + 08:00 UTC) in [start, end). The endpoint pages newest-first, 100 a page,
        with at most one record a day (daily since early 2020, weekly before, back to 2016), so the page is found by date."""
        newest, oldest = end.normalize(), start.normalize() - _DAY
        found: dict[pd.Timestamp, float] = {}
        offset = max((_now().normalize() - newest).days - 1, 0)
        total, rows = self._delivery_page(index_name, offset)
        if offset >= total:
            offset = max(total - 100, 0)
            total, rows = self._delivery_page(index_name, offset)
        found.update(rows)
        first = offset
        while first > 0 and max(found, default=oldest) < newest:                                              # fewer records than days: step to newer pages
            first = max(first - 100, 0)
            found.update(self._delivery_page(index_name, first)[1])
        while found and min(found) > oldest and offset + 100 < total:                                        # then to older ones
            offset += 100
            found.update(self._delivery_page(index_name, offset)[1])
        days = sorted(d for d in found if start <= d + pd.Timedelta(hours=8) < end)
        return pd.DataFrame({"delivery_price": [found[d] for d in days]}, index=to_utc_index([d + pd.Timedelta(hours=8) for d in days]), dtype=float)

    def delivery_price(self, index_name: str, expiry: Any) -> float:
        """The published delivery price of `index_name` (for example "btc_usd") on the day of `expiry`."""
        day = pd.Timestamp(expiry)
        day = (day.tz_localize("UTC") if day.tzinfo is None else day.tz_convert("UTC")).normalize()
        frame = self._delivery(index_name, day, day + _DAY)
        if frame.empty:
            raise LookupError(f"deribit publishes no {index_name} delivery price for {day.date()}")
        return float(frame["delivery_price"].iloc[0])

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The venue's current best bid and ask (read-only public ticker), in USD per unit of the underlying."""
        inst = self.instrument(symbol)
        if not inst.tradable:
            raise ValueError(f"{symbol} is a reference series with no order book")
        tick = self._call(WWW, "ticker", instrument_name=symbol)
        option, inverse = inst.market_type is MarketType.CRYPTO_OPTION, bool(inst.meta["inverse"])
        scale = float(tick["index_price"]) if option and inverse else 1.0
        bid, ask = float(tick["best_bid_price"]) * scale, float(tick["best_ask_price"]) * scale

        def coins(amount: Any, price: float) -> float:      # an inverse future's book size is USD notional
            return float(amount) / price if inverse and not option and price > 0 else float(amount)

        return {"bid": bid, "ask": ask, "bid_size": coins(tick["best_bid_amount"], bid), "ask_size": coins(tick["best_ask_amount"], ask),
                "ts": pd.Timestamp(int(tick["timestamp"]), unit="ms", tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def _reference_underlying(self, inst: Instrument) -> float:
        """The index level an option's fee is a percentage of, when the caller gives none: the delivery price of an
        expired contract, otherwise the live index."""
        if inst.symbol not in self._underlying:
            expiry = pd.Timestamp(inst.expiry)
            self._underlying[inst.symbol] = (self.delivery_price(inst.underlying, expiry) if expiry <= _now()
                                             else float(self._call(WWW, "get_index_price", index_name=inst.underlying)["index_price"]))
        return self._underlying[inst.symbol]

    def cost_model(self, instrument: Instrument, underlying_price: float | None = None) -> CostModel:
        """Taker costs in the units of the served prices (USD per coin, quantity in coins).

        Options: pass `underlying_price` — the index when the trade is made — because the fee is a percentage of the
        underlying, not of the premium. Without it the contract's delivery price (expired) or the live index is used."""
        if not instrument.tradable:
            return CostModel(notes="Reference series: not tradable, so no costs apply.")
        taker = float(instrument.meta.get("taker_commission") or 0.0)
        if instrument.market_type is MarketType.CRYPTO_OPTION:
            underlying = float(underlying_price) if underlying_price else self._reference_underlying(instrument)
            tick_usd = float(instrument.meta["tick_size_native"]) * (underlying if instrument.meta["inverse"] else 1.0)

            def fee_fn(price: float, quantity: float, _rate: float = taker, _underlying: float = underlying) -> float:
                return abs(quantity) * min(_rate * _underlying, OPTION_FEE_CAP * max(price, 0.0))

            return CostModel(
                fee_fn=fee_fn, half_spread_abs=tick_usd, half_spread_bps=OPTION_HALF_SPREAD_FRAC * 1e4, max_participation=0.10,
                settlement="cash at 08:00 UTC on expiry (European)",
                notes=f"PUBLISHED: fee per unit of underlying = {taker:.4%} of the index (this contract's own taker rate from the venue's instrument "
                      f"record; here the index is {underlying:,.2f}), never more than {OPTION_FEE_CAP:.1%} of the option's price; at expiry a delivery fee of "
                      f"{DELIVERY_FEE['option']:.3%} of the index with the same cap, daily options exempt (`delivery_fee`; the engines do not charge it). "
                      f"ASSUMPTION: half-spread = one {instrument.meta['tick_size_native']} tick + {OPTION_HALF_SPREAD_FRAC:.1%} of the premium. Options are wide: "
                      "in one snapshot of the live BTC chain (2026-11-21, 884 two-sided quotes) the median half-spread was 29% of mid below 0.001 BTC, 10% for "
                      "0.001-0.005, 4.5% for 0.005-0.02, 2.2% for 0.02-0.05 and 1.3% above; the assumption is within about a factor of 1.5 of each. No "
                      "historical quotes exist to do better. No impact term. Margin and liquidation are NOT modelled.",
                sources=(FEES_URL, "https://www.deribit.com/api/v2/public/get_instrument", "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"))
        perpetual = instrument.market_type is MarketType.CRYPTO_PERP
        major = instrument.symbol in ("BTC-PERPETUAL", "ETH-PERPETUAL")
        delivery = 0.0 if perpetual or instrument.meta.get("settlement_period") == "week" else DELIVERY_FEE["future"]
        return CostModel(
            fee_bps=taker * 1e4, half_spread_bps=0.25 if major else 1.5 if not perpetual else 2.0, slippage_bps=1.0, impact_coeff=0.015, max_participation=0.05,
            has_funding=perpetual, settlement="continuous funding into session PnL, settled daily at 08:00 UTC" if perpetual else "cash at the 08:00 UTC delivery price",
            notes=f"PUBLISHED: taker fee {taker * 1e4:g} bps of notional (this contract's own rate from the venue's instrument record; the standard tier today is "
                  f"1.5 maker / 3.5 taker)" + ("" if perpetual else f"; delivery fee {delivery:.3%} of notional at expiry (weekly futures exempt), which the bar "
                  "engine does not charge - add `delivery_fee`") + ". ASSUMPTIONS: half-spread (BTC-PERPETUAL was 0.085 bps wide when checked on 2026-11-20; "
                  "dated futures and other perpetuals are wider), 1 bp slippage, sqrt impact. " + ("Funding is the venue's real hourly accrual. " if perpetual else "")
                  + "Margin, leverage limits and liquidation are NOT modelled.",
            sources=(FEES_URL, "https://www.deribit.com/api/v2/public/get_instrument"))

    def delivery_fee(self, instrument: Instrument, settlement_price: float, underlying_price: float, quantity: float = 1.0) -> float:
        """The published fee charged when a position is carried into expiry, in USD: 0.025 % of notional for futures
        (weekly futures exempt), 0.015 % of the index per unit for options, capped at 12.5 % of the option's settlement
        value (so a worthless option pays nothing; daily options are exempt). Fee discounts never apply to it."""
        period = instrument.meta.get("settlement_period")
        if instrument.market_type is MarketType.CRYPTO_OPTION:
            return 0.0 if period == "day" else abs(quantity) * min(DELIVERY_FEE["option"] * underlying_price, OPTION_FEE_CAP * max(settlement_price, 0.0))
        if instrument.market_type is MarketType.CRYPTO_FUTURE:
            return 0.0 if period == "week" else abs(quantity) * DELIVERY_FEE["future"] * settlement_price
        return 0.0
