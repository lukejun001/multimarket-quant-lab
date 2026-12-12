"""Shared vocabulary: market types, data kinds, instruments, and the canonical frame schemas.

Every adapter returns data in these shapes so strategies and engines never see venue-specific formats.
All timestamps are tz-aware UTC and mark the START of the bar (a daily bar for 2024-01-02 is stamped 2024-01-02T00:00Z).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class MarketType(str, Enum):
    EQUITY = "equity"
    ETF = "etf"
    INDEX = "index"
    FUTURE = "future"
    OPTION = "option"
    BOND = "bond"
    RATE = "rate"
    FX = "fx"
    COMMODITY = "commodity"
    VOLATILITY = "volatility"
    CRYPTO_SPOT = "crypto_spot"
    CRYPTO_PERP = "crypto_perp"
    CRYPTO_FUTURE = "crypto_future"
    CRYPTO_OPTION = "crypto_option"
    DEX_SPOT = "dex_spot"
    DEX_LP = "dex_lp"
    LENDING_RATE = "lending_rate"
    YIELD = "yield"
    PREDICTION = "prediction_market"
    BETTING_EXCHANGE = "betting_exchange"
    SPORTSBOOK = "sportsbook_odds"
    POWER = "power"
    EMISSIONS = "emissions"
    VIRTUAL_ECONOMY = "virtual_economy"
    COLLECTIBLE = "collectible"
    OTHER = "other"


class DataKind(str, Enum):
    BARS = "bars"            # open, high, low, close, volume
    TRADES = "trades"        # price, size, side
    QUOTES = "quotes"        # bid, ask, bid_size, ask_size
    FUNDING = "funding"      # rate (per funding interval, as a fraction)
    OPEN_INTEREST = "open_interest"
    CURVE = "curve"          # one column per tenor (yields, forward curves)
    CHAIN = "chain"          # option chain snapshot rows
    ODDS = "odds"            # decimal odds per selection, with results
    EVENTS = "events"        # settled event contracts / matches with outcomes


#: Required columns per kind. Adapters may add columns; they may not omit these.
SCHEMAS: dict[DataKind, tuple[str, ...]] = {
    DataKind.BARS: ("open", "high", "low", "close", "volume"),
    DataKind.TRADES: ("price", "size"),
    DataKind.QUOTES: ("bid", "ask"),
    DataKind.FUNDING: ("rate",),
    DataKind.OPEN_INTEREST: ("open_interest",),
    DataKind.CURVE: (),
    DataKind.CHAIN: ("expiry", "strike", "option_type", "bid", "ask"),
    DataKind.ODDS: (),
    DataKind.EVENTS: (),
}

#: Kinds that are a time series indexed by a UTC DatetimeIndex named "ts".
TIME_INDEXED = {DataKind.BARS, DataKind.TRADES, DataKind.QUOTES, DataKind.FUNDING, DataKind.OPEN_INTEREST, DataKind.CURVE}


@dataclass(frozen=True)
class Instrument:
    """One tradable thing on one venue. `id` is globally unique: "<adapter>:<symbol>"."""

    adapter: str
    symbol: str
    market_type: MarketType
    name: str = ""
    base: str = ""              # what is bought/sold (BTC, AAPL, an outcome token)
    quote: str = "USD"          # what it is priced in
    multiplier: float = 1.0     # contract size: PnL per 1.0 price move per contract
    tick_size: float | None = None
    lot_size: float | None = None
    min_notional: float | None = None
    expiry: str | None = None   # ISO date/time for dated instruments
    strike: float | None = None
    option_type: str | None = None  # "call" | "put"
    underlying: str | None = None
    settlement: str = "cash"    # cash | physical | binary | none (non-tradable reference series)
    tradable: bool = True       # False for reference series (an index level, a yield) that need a proxy to trade
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.adapter}:{self.symbol}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["market_type"] = self.market_type.value
        d["id"] = self.id
        return d


def to_utc_index(values: Any, unit: str | None = None) -> pd.DatetimeIndex:
    """A tz-aware UTC DatetimeIndex named "ts" from epoch numbers (give `unit`) or date-like values."""
    idx = pd.DatetimeIndex(pd.to_datetime(values, unit=unit, utc=True))
    return idx.rename("ts")


def validate_frame(df: pd.DataFrame, kind: DataKind) -> pd.DataFrame:
    """Check a frame against the canonical schema and return it sorted and (except trades) de-duplicated by timestamp.
    Raises ValueError on violations."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{kind.value}: expected a DataFrame, got {type(df).__name__}")
    missing = [c for c in SCHEMAS[kind] if c not in df.columns]
    if missing:
        raise ValueError(f"{kind.value}: missing required columns {missing}; got {list(df.columns)}")
    if kind in TIME_INDEXED:
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
            raise ValueError(f"{kind.value}: index must be a tz-aware DatetimeIndex")
        if str(df.index.tz) != "UTC":
            df = df.tz_convert("UTC")
        df.index = df.index.rename("ts")
        if kind is DataKind.TRADES:
            df = df.sort_index(kind="stable")          # several fills can share a timestamp: all of them are kept
        else:
            df = df[~df.index.duplicated(keep="last")].sort_index()
    if kind is DataKind.BARS and len(df):
        px = df[["open", "high", "low", "close"]]
        if (px <= 0).any().any() and not df.attrs.get("allow_nonpositive"):
            raise ValueError("bars: non-positive prices (set df.attrs['allow_nonpositive']=True for series that can go <= 0)")
        bad = (df["high"] < df[["open", "close", "low"]].max(axis=1) - 1e-9) | (df["low"] > df[["open", "close", "high"]].min(axis=1) + 1e-9)
        if bad.any():
            raise ValueError(f"bars: {int(bad.sum())} rows where high/low do not bound open/close")
    return df
