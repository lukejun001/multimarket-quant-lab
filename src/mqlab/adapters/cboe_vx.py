"""Cboe VIX futures (VX) — every individual contract since 2013, including expired ones, plus the VIX index. No key.

Source: Cboe's published market-statistics files (`cdn.cboe.com/data/us/futures/market_statistics/historical_data`)
and the contract index JSON. This is real CONTRACT-LEVEL futures history: daily open/high/low, last trade, the
official daily settlement price, volume and open interest for each expiry, ending on the final settlement value.
So a backtest can hold a specific contract, roll it explicitly (paying both legs) and be cash-settled at expiry.

Symbols
  `VX_2020-03-18`  one contract, named by its final settlement date (monthly and weekly expiries both exist)
  `VIX`            the spot index (reference series; not tradable)
  `VX1`, `VX2`     front and second MONTHLY contract chained into a continuous return series, rolled 5 trading days
                   before expiry. Reference series for signals only (not tradable): a real position must be held in
                   the individual contracts so that roll trades are charged.

Bar conventions (documented because the files have quirks)
  * `close` is the official daily SETTLEMENT price — what positions are marked and margined at. The last traded
    price is kept in `last_trade`. Cboe's files carry no settlement before 2013-05-20; for those rows `close` is the
    last trade and `official_settle` is False.
  * On days a contract did not trade (volume 0) the file's open/high/low are not trade prices; such bars carry
    the settlement in all four fields and `traded` = False.
  * `high`/`low` are widened where needed to include the settlement (a settlement can fall outside the traded range,
    notably the final special-opening-quotation settlement on expiry day).
Coverage starts in 2013 (Cboe's older archive uses another format and a x10 price scale before March 2007).
"""
from __future__ import annotations

import io
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType

INDEX_URL = "https://www.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/"
FILE_URL = "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{expiry}.csv"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
MULTIPLIER = 1000.0          # USD per 1.00 of VX price (Cboe contract specification)
TICK = 0.05                  # minimum price increment for outright VX orders
FEE_PER_CONTRACT = 2.40      # assumption: broker commission + exchange + regulatory, one side
ROLL_DAYS = 5
_SYMBOL = re.compile(r"^VX_(\d{4}-\d{2}-\d{2})$")
_CONTINUOUS = {"VX1": 0, "VX2": 1}


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _utc_days(values: Any) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values)).tz_localize("UTC").normalize().rename("ts")


@register
class CboeVX(MarketAdapter):
    id = "cboe_vx"
    name = "Cboe VIX futures, individual contracts (2013 onward), and the VIX index"
    market_types = (MarketType.VOLATILITY, MarketType.FUTURE)
    source_url = "https://www.cboe.com/us/futures/market_statistics/historical_data/"
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    trading_days = 252.0
    session_hours = 6.5
    fidelity = "bars"
    verify_spec = (
        {"symbol": "VX_2020-03-18", "kind": "bars", "interval": "1d", "start": "2019-01-01", "end": "2020-04-01", "min_rows": 186},
        {"symbol": "VX_2013-06-19", "kind": "bars", "interval": "1d", "start": "2013-01-01", "end": "2013-07-01", "min_rows": 117},
        {"symbol": "VIX", "kind": "bars", "interval": "1d", "start": "2020-01-01", "end": "2021-01-01", "min_rows": 253},
    )

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.35)
        self._contracts: pd.DataFrame | None = None

    # ---- instruments --------------------------------------------------------------------------------------
    def contracts(self) -> pd.DataFrame:
        """All listed VX contracts: expiry (UTC date), monthly flag, Cboe display code."""
        if self._contracts is None:
            rows = [{"expiry": pd.Timestamp(item["expire_date"], tz="UTC"), "monthly": item.get("duration_type") == "M",
                     "display": item.get("product_display", "")} for items in self.http.get_json(INDEX_URL).values() for item in items]
            self._contracts = pd.DataFrame(rows).drop_duplicates("expiry").sort_values("expiry").reset_index(drop=True)
        return self._contracts

    def contract_symbols(self, start: Any, end: Any, monthly_only: bool = True) -> list[str]:
        """Symbols of contracts expiring in [start, end)."""
        c = self.contracts()
        start, end = _utc(start), _utc(end)
        keep = c[(c["expiry"] >= start) & (c["expiry"] < end) & (c["monthly"] | (not monthly_only))]
        return [f"VX_{d:%Y-%m-%d}" for d in keep["expiry"]]

    def instrument(self, symbol: str) -> Instrument:
        if symbol == "VIX":
            return Instrument(self.id, "VIX", MarketType.VOLATILITY, name="Cboe Volatility Index (spot)", settlement="none", tradable=False,
                              meta={"note": "index computed from S&P 500 option quotes; trade it through VX futures"})
        if symbol in _CONTINUOUS:
            return Instrument(self.id, symbol, MarketType.VOLATILITY, name=f"VX continuous, monthly contract #{_CONTINUOUS[symbol] + 1}", settlement="none",
                              tradable=False, multiplier=MULTIPLIER,
                              meta={"derived": True, "roll": f"{ROLL_DAYS} trading days before expiry", "note": "chained daily settlement returns of the "
                                    "held contract; a signal series - hold the individual contracts to trade it so that rolls are charged"})
        match = _SYMBOL.match(symbol)
        if not match:
            raise KeyError(f"unknown cboe_vx symbol {symbol!r}; use VX_YYYY-MM-DD, VIX, VX1 or VX2")
        expiry = pd.Timestamp(match.group(1), tz="UTC")
        row = self.contracts()[self.contracts()["expiry"] == expiry]
        if row.empty:
            raise KeyError(f"Cboe lists no VX contract expiring {match.group(1)}")
        return Instrument(self.id, symbol, MarketType.FUTURE, name=f"VIX future expiring {match.group(1)}", base="VX", quote="USD",
                          multiplier=MULTIPLIER, tick_size=TICK, lot_size=1.0, expiry=match.group(1), underlying="VIX", settlement="cash",
                          meta={"monthly": bool(row["monthly"].iloc[0]), "cboe_code": row["display"].iloc[0],
                                "final_settlement": "special opening quotation of VIX on the expiry date (the last bar's close)"})

    def list_instruments(self, start: Any = "2013-01-01", end: Any = None, monthly_only: bool = True, **_: Any) -> list[Instrument]:
        """Contracts expiring in [start, end) (monthly expiries by default), plus the VIX index and the continuous signal series."""
        end = end or pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=400)
        return [self.instrument(s) for s in ["VIX", "VX1", "VX2", *self.contract_symbols(start, end, monthly_only)]]

    # ---- data ---------------------------------------------------------------------------------------------
    def _contract_bars(self, symbol: str) -> pd.DataFrame:
        expiry = _SYMBOL.match(symbol).group(1)
        raw = pd.read_csv(io.StringIO(self.http.get_text(FILE_URL.format(expiry=expiry))))
        official = pd.to_numeric(raw["Settle"], errors="coerce").fillna(0.0).to_numpy() > 0
        last = pd.to_numeric(raw["Close"], errors="coerce").fillna(0.0).to_numpy()
        raw = raw[official | (last > 0)]                       # files before 2013-05-20 carry no settlement: the last trade stands in
        official = pd.to_numeric(raw["Settle"], errors="coerce").fillna(0.0).to_numpy() > 0
        settle = np.where(official, raw["Settle"].astype(float).to_numpy(), raw["Close"].astype(float).to_numpy())
        traded = raw["Total Volume"].astype(float).to_numpy() > 0

        def traded_price(column: str) -> np.ndarray:
            values = raw[column].astype(float).to_numpy()
            return np.where(traded & (values > 0), values, settle)

        open_, high, low = traded_price("Open"), traded_price("High"), traded_price("Low")
        return pd.DataFrame({
            "open": open_, "high": np.maximum.reduce([high, open_, settle]), "low": np.minimum.reduce([low, open_, settle]), "close": settle,
            "volume": raw["Total Volume"].astype(float).to_numpy(), "open_interest": raw["Open Interest"].astype(float).to_numpy(),
            "last_trade": np.where(raw["Close"].astype(float).to_numpy() > 0, raw["Close"].astype(float).to_numpy(), np.nan), "traded": traded,
            "official_settle": official,
        }, index=_utc_days(raw["Trade Date"]))

    def _vix(self) -> pd.DataFrame:
        raw = pd.read_csv(io.StringIO(self.http.get_text(VIX_URL)))
        frame = pd.DataFrame({c.lower(): raw[c].astype(float).to_numpy() for c in ("OPEN", "HIGH", "LOW", "CLOSE")},
                             index=_utc_days(pd.to_datetime(raw["DATE"], format="%m/%d/%Y")))
        frame["high"] = frame[["open", "high", "close"]].max(axis=1)
        frame["low"] = frame[["open", "low", "close"]].min(axis=1)
        frame["volume"] = 0.0
        return frame

    def _continuous(self, rank: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Chain the daily settlement returns of the monthly contract held on each day (the `rank`-th to expire after the roll cut-off)."""
        symbols = self.contract_symbols(start - pd.Timedelta(days=5), end + pd.Timedelta(days=45 * (rank + 2)))
        if len(symbols) <= rank:
            raise ValueError("no VX contracts cover that window")
        bars = {s: self._contract_bars(s) for s in symbols}
        days = pd.DatetimeIndex(sorted(set().union(*(b.index for b in bars.values())))).rename("ts")
        days = days[(days >= start - pd.Timedelta(days=5)) & (days < end)]
        held = held_contract(days, symbols, ROLL_DAYS, rank)
        level, rows, prev_day, prev_symbol = None, [], None, None
        for day, symbol in zip(days, held):
            if symbol is None or day not in bars[symbol].index:
                continue
            if level is None:
                level = float(bars[symbol].loc[day, "close"])
            else:
                prior = bars[prev_symbol]      # the contract held coming INTO today earns today's settle-to-settle move; any roll is at today's close
                if day in prior.index:
                    level *= float(prior.loc[day, "close"]) / float(prior.loc[prev_day, "close"])
            rows.append((day, level, float(bars[symbol].loc[day, "volume"]), symbol))
            prev_day, prev_symbol = day, symbol
        frame = pd.DataFrame(rows, columns=["ts", "close", "volume", "held_contract"]).set_index("ts")
        frame["open"] = frame["high"] = frame["low"] = frame["close"]     # a chained settlement index: no intraday range is claimed
        return frame[["open", "high", "low", "close", "volume", "held_contract"]][frame.index >= start]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("cboe_vx serves daily bars only")
        start = start if start is not None else pd.Timestamp("2013-01-01", tz="UTC")
        end = end if end is not None else pd.Timestamp.now(tz="UTC").normalize()
        if symbol in _CONTINUOUS:
            return self._continuous(_CONTINUOUS[symbol], start, end)
        if symbol == "VIX":
            frame = self._vix()
        else:
            self.instrument(symbol)
            frame = self._contract_bars(symbol)
        today = pd.Timestamp.now(tz="UTC").normalize()
        return frame[(frame.index >= start) & (frame.index < end) & (frame.index < today)]

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        if not instrument.tradable:
            return CostModel(notes="Reference series: not tradable, so no costs apply.")
        return CostModel(
            fee_per_unit=FEE_PER_CONTRACT / MULTIPLIER,              # the engine counts units of quoted price; a contract is 1000 of them
            half_spread_abs=TICK / 2, impact_coeff=0.02, max_participation=0.02, settlement="daily mark-to-market, cash-settled at expiry",
            notes=f"Per contract and side: ${FEE_PER_CONTRACT:.2f} of commission and exchange fees (assumption) plus half of one {TICK} tick "
                  f"(${TICK / 2 * MULTIPLIER:.0f}), the usual cost of crossing a one-tick-wide front-month market - an absolute amount, so it is a larger "
                  "share of the price when VX is low. Back-month and weekly contracts are often wider. Final settlement itself is free. "
                  "Exchange margin and intraday limits are NOT modelled.",
            sources=("https://www.cboe.com/tradable_products/vix/vix_futures/specifications/", "https://www.cboe.com/us/futures/fee_schedule/"))


def held_contract(days: pd.DatetimeIndex, symbols: Sequence[str], roll_days: int = ROLL_DAYS, rank: int = 0) -> list[str | None]:
    """For each day, the contract a roller holds: the `rank`-th contract whose expiry is still more than `roll_days`
    TRADING days away (counted on `days`). Uses only the calendar, never prices: no look-ahead."""
    expiries = sorted((pd.Timestamp(_SYMBOL.match(s).group(1), tz="UTC"), s) for s in symbols)
    position = {d: i for i, d in enumerate(days)}
    out: list[str | None] = []
    for day in days:
        alive = [s for e, s in expiries if e > day and (position.get(e, len(days) + roll_days) - position[day] > roll_days if e in position
                                                         else np.busday_count(day.date(), e.date()) > roll_days)]
        out.append(alive[rank] if len(alive) > rank else None)
    return out


def roll_weights(days: pd.DatetimeIndex, symbols: Sequence[str], exposure: pd.Series | float, roll_days: int = ROLL_DAYS, rank: int = 0,
                 adapter_id: str = "cboe_vx") -> pd.DataFrame:
    """Target weights over individual contracts for a rolling position: `exposure` (fraction of equity, negative = short) sits in
    the held contract and 0 everywhere else, so the engine sells the old contract and buys the new one on each roll and charges both."""
    held = held_contract(days, symbols, roll_days, rank)
    exposure = exposure if isinstance(exposure, pd.Series) else pd.Series(float(exposure), index=days)
    weights = pd.DataFrame(0.0, index=days, columns=[f"{adapter_id}:{s}" for s in symbols])
    for day, symbol in zip(days, held):
        if symbol is not None:
            weights.at[day, f"{adapter_id}:{symbol}"] = float(exposure.get(day, 0.0))
    return weights
