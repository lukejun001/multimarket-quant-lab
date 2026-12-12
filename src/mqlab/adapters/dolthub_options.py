"""US equity and ETF option chains, end of day, from the public DoltHub database `post-no-preference/options`. No key.

Source: DoltHub's SQL read API (`/api/v1alpha1/post-no-preference/options/master?q=...`), table `option_chain`
(date, act_symbol, expiration, strike, call_put, bid, ask, vol, delta, gamma, theta, vega, rho), February 2019 onward,
roughly 1,500 underlyings. It is the only free multi-year source of historical US option QUOTES this project found.
It is a community-maintained scrape: no stated licence, provenance or snapshot time. Read "What it is not" below.

Symbols
  `SPY`                    an underlying: `DataKind.CHAIN` returns every contract quoted on each snapshot date
  `SPY 2021-08-20 C 382`   one contract (underlying, expiration, C or P, strike): `DataKind.QUOTES` and `DataKind.BARS`

What it is (measured on SPY, 2026-11-20)
  * One snapshot per quoted day. 2019: weekly, stamped on SATURDAY (the quotes of Friday's close). 2020 to
    August 2024: Monday, Wednesday and Friday only. Daily from September 2024. Multi-day holes exist (16 days
    in November 2023, 14 in August 2024). A few snapshots are stamped on exchange holidays and repeat stale quotes.
  * Only 3-4 expirations per day: about two weeks out, about four weeks out, and a monthly one seven to nine weeks
    out. No expiration nearer than about two weeks is ever quoted, so there are no quotes for the last days of any
    contract's life and none on its expiration day.
  * A sparse strike grid (about 11-27 strikes per expiration, roughly 2 % apart) that is RE-CENTRED ON SPOT EVERY DAY.
    Most contracts are therefore quoted on a single day only (386 of the 416 SPY contracts seen in the week of
    2021-06-14 appear once). A position cannot be marked to market between entry and expiry from this data, and
    a contract can rarely be closed at a quote before expiry: this is data for entering at a real quote and
    holding to expiry, and for cross-sections (smiles, parity), not for contract time series.
  * Bid, ask, an implied volatility and greeks. No last trade, no volume, no open interest, no sizes.

Conventions
  * `ts` is the source's snapshot date at 00:00 UTC, exactly as published (a Saturday stays a Saturday). Nothing is
    re-dated or forward-filled.
  * Bars are built from the one daily quote: open = high = low = close = the bid/ask MID, `volume` = 0.0, and the real
    `bid` and `ask` are kept as columns. No intraday range is claimed.
  * A contract's bars end, when the window includes its expiration, on a SETTLEMENT bar (`settlement` = True) stamped
    on the expiration date: all four prices are the intrinsic value max(S - K, 0) or max(K - S, 0), where S is the
    underlying's close on the expiration date (`underlying_close`). A worthless expiry is 0.0, so every bars frame
    carries `attrs["allow_nonpositive"]`. Typically that is ONE quote bar, a gap of weeks, and the settlement bar.
  * Splits: strikes are in the share units of the quote date. S is Yahoo's split-adjusted close (`close_raw` of the
    `yahoo` adapter) multiplied back by every split with an ex-date after the contract's last quote (split table of
    the sibling DoltHub database `post-no-preference/stocks`), i.e. the price in the units the strike was quoted in.
    Contract adjustments after a split (new strike, new deliverable) are NOT linked: the series simply ends.

The API (measured): at most 1,000 rows per query, signalled by `query_execution_status = "RowLimit"`; paged here with
`ORDER BY <primary key> LIMIT 1000 OFFSET n`. Errors arrive as HTTP 200 with status "Error". The primary key starts
with (`date`, `act_symbol`), and a date RANGE for one symbol scans every underlying and hits the server's query
deadline ("context deadline exceeded", sometimes with a partial page attached - never used here), as does an
IN-list of ~260 dates; so every query here names its dates in a short IN-list. Latency is 1-50 seconds per query. Keep requests targeted: one underlying, bounded dates.
For bulk work use `dolt clone post-no-preference/options` instead.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from mqlab.adapters import base
from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/{db}/master"
ROW_LIMIT = 1000                 # rows per query (measured; the API reports "RowLimit" when it truncates)
CHAIN_DAYS_PER_QUERY = 7         # calendar days named per chain query (3-5 snapshots, 450-1,100 SPY rows)
QUOTE_DAYS_PER_QUERY = 45        # calendar days named per single-contract query
SNAPSHOT_DAYS_PER_QUERY = 92     # calendar days named per query of the small snapshot-calendar table
MAX_CHAIN_SPAN_DAYS = 100       # a chain request longer than this is refused: loop over windows, or clone the database
LISTING_LOOKBACK_DAYS = 90       # an expiration first appears at most about nine weeks ahead; quotes are searched this far back
MULTIPLIER = 100.0               # shares per standard US equity/ETF option contract (OCC)
COMMISSION = 0.65                # USD per contract and side: published retail online rate (Fidelity, Schwab, IBKR fixed)
PENNY_EVERYWHERE = ("SPY", "QQQ", "IWM")   # quoted in $0.01 at every premium (penny-interval programme)
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_CONTRACT = re.compile(r"^([A-Z][A-Z0-9.\-]{0,9}) (\d{4}-\d{2}-\d{2}) ([CP]) (\d+(?:\.\d{1,2})?)$")
_PK = "`date`, act_symbol, expiration, strike, call_put"
_NUMERIC = {"bid": "bid", "ask": "ask", "vol": "iv", "delta": "delta", "gamma": "gamma", "theta": "theta", "vega": "vega", "rho": "rho"}


def contract_symbol(underlying: str, expiry: Any, option_type: str, strike: float) -> str:
    """`SPY 2021-08-20 C 382` - stable and readable; the strike keeps at most two decimals and no trailing zeros."""
    text = f"{float(strike):.2f}".rstrip("0").rstrip(".")
    return f"{underlying} {pd.Timestamp(expiry):%Y-%m-%d} {option_type[0].upper()} {text}"


def parse_symbol(symbol: str) -> tuple[str, str, str, float]:
    """(underlying, expiry 'YYYY-MM-DD', 'call' | 'put', strike) of a contract symbol."""
    match = _CONTRACT.match(symbol)
    if not match:
        raise KeyError(f"not a dolthub_options contract symbol: {symbol!r} (expected e.g. 'SPY 2021-08-20 C 382')")
    pd.Timestamp(match.group(2))                      # a real calendar date, or ValueError
    return match.group(1), match.group(2), "call" if match.group(3) == "C" else "put", float(match.group(4))


def intrinsic_value(option_type: str, strike: float, underlying_price: float) -> float:
    """What a contract is worth at expiry, per share: max(S - K, 0) for a call, max(K - S, 0) for a put."""
    return max(underlying_price - strike, 0.0) if option_type == "call" else max(strike - underlying_price, 0.0)


def select_contract(chain: pd.DataFrame, option_type: str, target_delta: float, min_days: float, tolerance: float = 0.10) -> pd.Series | None:
    """From ONE day's chain: in the first expiration at least `min_days` away, the `option_type` contract with a positive bid
    whose quoted |delta| is nearest `target_delta`; None if the sparse strike grid has nothing within `tolerance` of it.
    Uses only that day's quotes."""
    side = chain[(chain["option_type"] == option_type) & (chain["dte"] >= min_days) & (chain["bid"] > 0) & (chain["ask"] >= chain["bid"]) & chain["delta"].notna()]
    if side.empty:
        return None
    side = side[side["expiry"] == side["expiry"].min()]
    gap = (side["delta"].abs() - abs(target_delta)).abs().to_numpy()
    best = int(np.argmin(gap))
    return side.iloc[best] if gap[best] <= tolerance else None


def _day(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).normalize()


def _in_list(days: Iterable[pd.Timestamp]) -> str:
    return ", ".join(f"'{d:%Y-%m-%d}'" for d in days)


@register
class DoltHubOptions(MarketAdapter):
    id = "dolthub_options"
    name = "US equity/ETF option chains, end of day (DoltHub post-no-preference/options, 2019 onward)"
    market_types = (MarketType.OPTION,)
    source_url = "https://www.dolthub.com/repositories/post-no-preference/options"
    access = "keyless"
    kinds = (DataKind.CHAIN, DataKind.QUOTES, DataKind.BARS)
    intervals = ("1d",)
    trading_days = 252.0
    session_hours = 6.5
    fidelity = "quotes"
    limitations = {
        MarketType.OPTION: "partial chains only: 3-4 expirations (about 2, 4 and 7-9 weeks out) and a sparse strike grid re-centred on spot each "
                           "day, so most contracts are quoted on ONE day only, none in its last ~2 weeks and none at expiry: positions cannot be "
                           "marked or closed at a quote before expiry, and settlement is computed from the underlying's close, not observed; "
                           "no volume, open interest, sizes or last trade (no liquidity constraint can come from the data); one snapshot per day "
                           "at an unstated time; weekly (Saturday-stamped) in 2019, Monday/Wednesday/Friday until August 2024, daily after, with "
                           "multi-day holes and some stale holiday snapshots; community-maintained scrape with no stated provenance or licence; "
                           "US equity and ETF options only (no index options); early exercise and assignment before expiry, contract adjustments "
                           "after splits and margin for short options are not modelled",
    }
    verify_spec = (
        {"symbol": "SPY", "kind": "chain", "interval": "1d", "start": "2021-06-14", "end": "2021-06-19", "min_rows": 400},
        {"symbol": "SPY 2021-08-20 C 382", "kind": "quotes", "interval": "1d", "start": "2021-06-01", "end": "2021-08-21", "min_rows": 2},
        {"symbol": "SPY 2021-08-20 P 382", "kind": "bars", "interval": "1d", "start": "2021-06-01", "end": "2021-08-21", "min_rows": 3},
    )
    research_universes: dict[str, dict[str, Any]] = {}     # contracts are chosen from a day's chain, not from a fixed list

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0, timeout_s=75.0, retries=1)
        self._splits: dict[str, pd.Series] = {}
        self.n_queries = 0

    # ---- SQL ----------------------------------------------------------------------------------------------
    def _sql(self, db: str, query: str) -> list[dict[str, Any]]:
        """One read-only query. Raises on the API's in-band errors; a full page comes back as it is (callers page)."""
        message = ""
        for attempt in range(2):
            self.n_queries += 1
            data = self.http.get_json(API.format(db=db), params={"q": query})
            status = data.get("query_execution_status")
            if status in ("Success", "RowLimit"):
                return list(data.get("rows") or [])
            message = str(data.get("query_execution_message") or status)
            if "deadline" not in message:              # only the server's own time-out is worth another try
                break
            time.sleep(5.0)
        raise RuntimeError(f"DoltHub query failed: {message[:200]} | {query[:160]}")

    def _select(self, db: str, columns: str, table: str, where: str, order: str) -> list[dict[str, Any]]:
        """All rows of a query, 1,000 at a time, in a deterministic order so that pages neither overlap nor skip."""
        rows: list[dict[str, Any]] = []
        while True:
            page = self._sql(db, f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order} LIMIT {ROW_LIMIT} OFFSET {len(rows)}")
            rows.extend(page)
            if len(page) < ROW_LIMIT:
                return rows

    @staticmethod
    def _ticker(underlying: str) -> str:
        if not _TICKER.match(underlying):              # the value goes into SQL text: only plain tickers are accepted
            raise KeyError(f"not an underlying ticker: {underlying!r}")
        return underlying

    @staticmethod
    def _frame(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
        raw = pd.DataFrame(rows, columns=["date", "act_symbol", "expiration", "strike", "call_put", *_NUMERIC])
        out = pd.DataFrame({"underlying": raw["act_symbol"].astype(str), "expiry": raw["expiration"].astype(str),
                            "strike": pd.to_numeric(raw["strike"], errors="coerce").astype(float),
                            "option_type": raw["call_put"].astype(str).str.lower()})
        out.insert(0, "symbol", [contract_symbol(u, e, t, k) for u, e, t, k in zip(out["underlying"], out["expiry"], out["option_type"], out["strike"])])
        for source, name in _NUMERIC.items():
            out[name] = pd.to_numeric(raw[source], errors="coerce").astype(float)
        out.insert(out.columns.get_loc("ask") + 1, "mid", (out["bid"] + out["ask"]) / 2.0)
        out.index = to_utc_index(raw["date"])
        out["dte"] = (pd.to_datetime(out["expiry"]).to_numpy() - out.index.tz_localize(None).to_numpy()) / np.timedelta64(1, "D")
        return out.sort_values(["expiry", "strike", "option_type"], kind="stable").sort_index(kind="stable")

    # ---- chains -------------------------------------------------------------------------------------------
    def chain(self, underlying: str, dates: Any) -> pd.DataFrame:
        """The chain quoted on one date or on each of several dates (one row per contract; `ts` is the snapshot date).
        Dates with no snapshot simply return no rows. This is the targeted call a strategy uses on a roll date."""
        days = sorted({_day(d) for d in ([dates] if isinstance(dates, (str, pd.Timestamp)) or not isinstance(dates, Iterable) else dates)})
        rows: list[dict[str, Any]] = []
        for i in range(0, len(days), CHAIN_DAYS_PER_QUERY):
            rows += self._select("options", "*", "option_chain", f"`date` IN ({_in_list(days[i:i + CHAIN_DAYS_PER_QUERY])}) AND act_symbol = '{self._ticker(underlying)}'", _PK)
        return self._frame(rows)

    def snapshot_dates(self, underlying: str, start: Any, end: Any) -> pd.DatetimeIndex:
        """Dates in [start, end) on which the source published a snapshot for `underlying`, read from the small sibling
        table `volatility_history` (same scrape, one row per underlying and day) by naming the calendar days, a quarter
        per query. (Range scans of that table worked on one day and hit the query deadline on the next.)"""
        start, end = _day(start), min(_day(end), pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1))
        days = pd.date_range(start, end, inclusive="left", tz="UTC") if end > start else []
        rows: list[dict[str, Any]] = []
        for i in range(0, len(days), SNAPSHOT_DAYS_PER_QUERY):
            rows += self._select("options", "`date`", "volatility_history",
                                 f"`date` IN ({_in_list(days[i:i + SNAPSHOT_DAYS_PER_QUERY])}) AND act_symbol = '{self._ticker(underlying)}'", "`date`")
        return to_utc_index([r["date"] for r in rows])

    def _contract_quotes(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        underlying, expiry, option_type, strike = parse_symbol(symbol)
        days = pd.date_range(start, end, inclusive="left", tz="UTC") if end > start else []
        rows: list[dict[str, Any]] = []
        for i in range(0, len(days), QUOTE_DAYS_PER_QUERY):
            rows += self._select("options", "*", "option_chain",
                                 f"`date` IN ({_in_list(days[i:i + QUOTE_DAYS_PER_QUERY])}) AND act_symbol = '{self._ticker(underlying)}' "
                                 f"AND expiration = '{expiry}' AND strike = {strike:.2f} AND call_put = '{option_type.capitalize()}'", _PK)
        return self._frame(rows)

    # ---- the underlying, in the share units the strike was quoted in ---------------------------------------
    def splits(self, underlying: str) -> pd.Series:
        """Split ratios (new shares per old share) by ex-date, from DoltHub `post-no-preference/stocks`.`split`."""
        if underlying not in self._splits:
            rows = self._sql("stocks", f"SELECT ex_date, to_factor, for_factor FROM split WHERE act_symbol = '{self._ticker(underlying)}' ORDER BY ex_date")
            self._splits[underlying] = pd.Series([float(r["to_factor"]) / float(r["for_factor"]) for r in rows], dtype=float,
                                                 index=to_utc_index([r["ex_date"] for r in rows]))
        return self._splits[underlying]

    def split_factor(self, underlying: str, as_of: Any) -> float:
        """Product of the ratios of every split with an ex-date AFTER `as_of`: multiply a split-adjusted price by it to
        get the price in the share units of `as_of`."""
        splits = self.splits(underlying)
        return float(splits[splits.index > _day(as_of)].prod()) if len(splits) else 1.0

    def underlying_closes(self, underlying: str, start: Any, end: Any) -> pd.DataFrame:
        """Daily closes of the underlying in [start, end) from the `yahoo` adapter: `close` (total return, for
        benchmarks), `close_raw` (split-adjusted) and `close_unadjusted` (as traded that day: `close_raw` times the
        splits that came later). Strikes quoted on a date compare with `close_unadjusted` of that date."""
        bars = base.get("yahoo").history(underlying, "bars", _day(start), _day(end), "1d")[["close", "close_raw"]].copy()
        splits = self.splits(underlying)
        factor = np.array([float(splits[splits.index > d].prod()) for d in bars.index]) if len(splits) else 1.0
        bars["close_unadjusted"] = bars["close_raw"] * factor
        return bars

    def underlying_close(self, underlying: str, date: Any, units_as_of: Any = None) -> tuple[float, pd.Timestamp]:
        """(close, session date) of the underlying on `date` - or on the last session before it if `date` was not a
        trading day - in the share units of `units_as_of` (default: of `date` itself, i.e. the unadjusted close)."""
        day = _day(date)
        bars = base.get("yahoo").history(underlying, "bars", day - pd.Timedelta(days=7), day + pd.Timedelta(days=1), "1d")
        bars = bars[bars.index <= day]
        if bars.empty:
            raise ValueError(f"no {underlying} close on or just before {day.date()}")
        factor = self.split_factor(underlying, day if units_as_of is None else units_as_of)
        return round(float(bars["close_raw"].iloc[-1]) * factor, 4), bars.index[-1]     # Yahoo's closes carry float32 noise (443.359985...)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        """Contract metadata, read from the symbol itself (no request): the source has no contract master. An
        underlying ticker returns a non-tradable handle for its chain."""
        if _TICKER.match(symbol):
            return Instrument(self.id, symbol, MarketType.OPTION, name=f"option chain of {symbol}", base=symbol, underlying=symbol,
                              multiplier=MULTIPLIER, settlement="none", tradable=False, meta={"note": "chain handle: use DataKind.CHAIN"})
        underlying, expiry, option_type, strike = parse_symbol(symbol)
        return Instrument(
            self.id, symbol, MarketType.OPTION, name=f"{underlying} {expiry} {strike:g} {option_type}", base=underlying, quote="USD",
            multiplier=MULTIPLIER, tick_size=0.01 if underlying in PENNY_EVERYWHERE else None, lot_size=1.0, expiry=expiry, strike=strike,
            option_type=option_type, underlying=underlying, settlement="physical",
            meta={"exercise": "American", "deliverable": "100 shares (standard contract; adjusted deliverables after corporate actions are not tracked)",
                  "expiry_settlement": "automatic exercise if at least $0.01 in the money at the close on the expiration date (OCC)",
                  "tick_note": "penny-interval classes: $0.01 below $3.00 and $0.05 above; other classes $0.05 / $0.10; class membership is not in the data",
                  "bars": "mid of the daily bid/ask snapshot; final bar = intrinsic value from the underlying's close"})

    def list_instruments(self, underlying: str = "SPY", date: Any = None, **_: Any) -> list[Instrument]:
        """Every contract quoted for `underlying` on `date` (default: SPY on its latest snapshot). This is the chain
        as the source has it - 3-4 near expirations and a limited strike band - not the full listed chain."""
        if date is None:
            now = pd.Timestamp.now(tz="UTC").normalize()
            recent = self.snapshot_dates(underlying, now - pd.Timedelta(days=14), now + pd.Timedelta(days=1))
            if recent.empty:
                return []
            date = recent[-1]
        return [self.instrument(s) for s in self.chain(underlying, date)["symbol"]]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("dolthub_options serves one end-of-day snapshot per quoted day ('1d') only")
        tomorrow = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)
        if kind is DataKind.CHAIN:
            end = min(_day(end), tomorrow) if end is not None else tomorrow
            start = _day(start) if start is not None else end - pd.Timedelta(days=CHAIN_DAYS_PER_QUERY)
            if (end - start).days > MAX_CHAIN_SPAN_DAYS:
                raise ValueError(f"chain requests are limited to {MAX_CHAIN_SPAN_DAYS} days (about 1,000 rows per SPY week over a slow API); "
                                 "request shorter windows, or `dolt clone post-no-preference/options` for bulk history")
            return self.chain(self._ticker(symbol), pd.date_range(start, end, inclusive="left", tz="UTC"))
        underlying, expiry, option_type, strike = parse_symbol(symbol)
        expiry_day = _day(expiry)
        listed_from = expiry_day - pd.Timedelta(days=LISTING_LOOKBACK_DAYS)
        start = max(_day(start), listed_from) if start is not None else listed_from
        end = min(_day(end), tomorrow) if end is not None else tomorrow
        if kind is DataKind.QUOTES:
            quotes = self._contract_quotes(symbol, start, min(end, expiry_day + pd.Timedelta(days=1)))
            return quotes[["bid", "ask", "mid", "iv", "delta", "gamma", "theta", "vega", "rho", "dte"]]
        # Bars. The contract's whole quoted life is read (not just the window) so that the settlement bar is only ever
        # attached to a contract the source really quoted, in the share units of its last quote.
        life = self._contract_quotes(symbol, listed_from, min(tomorrow, expiry_day + pd.Timedelta(days=1)))
        if life.empty:
            raise ValueError(f"the source never quoted {symbol!r} in the {LISTING_LOOKBACK_DAYS} days before its expiration")
        quoted = life[(life["ask"] > 0) & life["bid"].notna() & (life.index < expiry_day)]
        mid = quoted["mid"]
        bars = pd.DataFrame({"open": mid, "high": mid, "low": mid, "close": mid, "volume": 0.0, "bid": quoted["bid"], "ask": quoted["ask"],
                             "iv": quoted["iv"], "delta": quoted["delta"], "settlement": False, "underlying_close": np.nan})
        if expiry_day < tomorrow - pd.Timedelta(days=1):                      # expired: the final bar is the intrinsic value
            close, session = self.underlying_close(underlying, expiry_day, units_as_of=life.index[-1])
            value = round(intrinsic_value(option_type, strike, close), 4)
            on_expiry = life[life.index == expiry_day]                         # (never seen in practice: contracts drop out ~2 weeks earlier)
            final = pd.DataFrame({"open": value, "high": value, "low": value, "close": value, "volume": 0.0,
                                  "bid": float(on_expiry["bid"].iloc[0]) if len(on_expiry) else np.nan,
                                  "ask": float(on_expiry["ask"].iloc[0]) if len(on_expiry) else np.nan,
                                  "iv": np.nan, "delta": np.nan, "settlement": True, "underlying_close": close}, index=pd.DatetimeIndex([expiry_day]))
            bars = pd.concat([bars, final])
        bars = bars.astype({"settlement": bool})
        bars.index = pd.DatetimeIndex(bars.index).rename("ts")
        bars = bars[(bars.index >= start) & (bars.index < end)]
        bars.attrs["allow_nonpositive"] = True                                 # a worthless expiry settles at 0.0
        return bars

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The real bid and ask of the contract's most recent END-OF-DAY snapshot in the last ten days - not a live market."""
        now = pd.Timestamp.now(tz="UTC").normalize()
        quotes = self._contract_quotes(symbol, now - pd.Timedelta(days=10), now + pd.Timedelta(days=1))
        if quotes.empty:
            raise AdapterUnavailable(f"{self.id}: no snapshot of {symbol!r} in the last ten days (most contracts are quoted on one day only)")
        return {"bid": float(quotes["bid"].iloc[-1]), "ask": float(quotes["ask"].iloc[-1]), "ts": quotes.index[-1].isoformat(), "source": "eod_snapshot"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        if not instrument.tradable:
            return CostModel(notes="Chain handle: not tradable, so no costs apply.")
        tick = instrument.tick_size or 0.05
        return CostModel(
            fee_per_unit=COMMISSION / MULTIPLIER,                # the engine counts units of quoted price; one contract is 100 of them
            half_spread_abs=tick / 2, settlement="premium T+1; exercise and assignment deliver 100 shares, T+1",
            notes=f"Published fact: ${COMMISSION:.2f} per contract and side, no base commission (retail online rate at Fidelity, Schwab and "
                  "Interactive Brokers' fixed tier, which also has a $1.00 order minimum that is not charged here). Not charged: the exchanges' "
                  "options regulatory fee, OCC clearing and the FINRA/SEC sell-side fees, together a few cents per contract; exercise and "
                  "assignment are free at these brokers. The SPREAD is in the data, not assumed: bars are bid/ask mids, so either trade at the "
                  "quoted side directly (sell at `bid`, buy at `ask` - what examples/dolthub_options.py does in its ledger) or give the bar "
                  "engine `cost_at_quote(instrument, bid, ask)`, which sets `half_spread_abs` to (ask - bid) / 2 of the entry-day quote so a "
                  f"fill at the mid less that cost IS the quoted side. The default here is only a floor of half a {tick:g} tick (a one-tick-"
                  "wide market - an assumption, and optimistic away from the money). No volume or size exists in the data, so no liquidity "
                  "cap is applied; margin for short options and early assignment are not modelled.",
            sources=("https://www.fidelity.com/trading/commissions-margin-rates", "https://www.schwab.com/pricing",
                     "https://www.interactivebrokers.com/en/pricing/commissions-options.php",
                     "https://www.theocc.com/company-information/schedule-of-fees"))

    def cost_at_quote(self, instrument: Instrument, bid: float, ask: float) -> CostModel:
        """The cost model with the half-spread taken from a real quote, so that mid -/+ cost is exactly the bid / ask."""
        if not (ask >= bid >= 0):
            raise ValueError(f"not a two-sided quote: bid {bid}, ask {ask}")
        return self.cost_model(instrument).with_(half_spread_abs=(ask - bid) / 2.0)
