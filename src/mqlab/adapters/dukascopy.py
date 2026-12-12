"""Dukascopy historical datafeed — spot FX and precious metals with REAL bid/ask ticks, no key.

Source: `https://datafeed.dukascopy.com/datafeed/<SYMBOL>/<YYYY>/<MM-1>/<DD>/<HH>h_ticks.bi5` — one LZMA-compressed
file per instrument-hour (the month in the URL is 0-indexed, times are UTC). Each tick is a 20-byte big-endian record:
millisecond offset in the hour, ask, bid (integers: price x 10^5, or x 10^3 for JPY-quoted pairs and metals), ask
volume, bid volume (float32, in millions of base units: currency units for FX, troy ounces for the metals).
An hour with no ticks (weekend, the metals' daily break) is a 200 with an empty body; a future hour is a 404.

Why it matters: every other FX source in the lab is an indicative daily quote with no spread. Here the spread is
MEASURED from the ticks, so a backtest can charge what the book actually showed instead of an assumed number.

What it is not: this is ONE Swiss ECN broker's (Dukascopy Bank) own feed and its own quoted sizes — not a consolidated
interbank tape. There are no trades, only top-of-book quotes. Overnight rollover (swap) is not modelled or charged.
The provider's terms restrict redistribution: the raw cache stays on this machine and is never committed.

Retrieval is slow by design. The server answers HTTP 503 to bursts, so requests are spaced `SPACING_S` apart with
back-off, each hour is downloaded once ever into a persistent raw cache (`data/cache/dukascopy/raw_bi5/`), and
`fetch` refuses windows that would need more than `max_downloads_per_fetch` new files. A daily bar needs 24 hourly
files, so daily history is expensive: keep windows to days or a few weeks.

Bars are built from the ticks: OHLC of the MID price; `volume` is the sum of the quoted bid and ask sizes over the
bar's ticks in base units (quoted liquidity as reported — NOT traded volume); `ticks` is the tick count;
`spread_avg` (tick-weighted mean of ask - bid), `spread_close`, `bid_close`, `ask_close` are in price units.
Bars exist only where ticks exist: weekends and closures leave gaps, nothing is filled.

Daily bars use the conventional FX day, rolled at 17:00 New York: the bar for weekday D covers ticks from 17:00
New York on the previous weekday up to 17:00 New York on D, and is stamped `D 00:00Z`. Sunday-evening trading
therefore belongs to Monday's bar and there are five bars a week. Intraday bars sit on the UTC clock.
"""
from __future__ import annotations

import lzma
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, Verification, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.paths import cache_dir
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://datafeed.dukascopy.com/datafeed"
FEES_URL = "https://www.dukascopy.com/swiss/english/forex/forex_trading_accounts/commission-policy/"
NY = "America/New_York"
ROLL_HOUR_NY = 17

#: Seconds between requests. Measured from this machine on 2026-11-20/21 over one keep-alive session: at 1 s and 2 s
#: spacing the server answered 503 after 4-5 files and kept refusing for 10+ s; 3 s passed 20 files once and was refused
#: three times in five on another run; 4.5 s delivered 97 consecutive files without a refusal. Whatever the spacing, the
#: server also has spells of 5-10 minutes in which it answers slowly (5-20 s to first byte) or refuses connections
#: outright: a 224-file run at 4.5 s took 44 minutes with 14 refusals in three such spells. Budget 5-15 s per file.
SPACING_S = 4.5
_RECOVER_AFTER = 20                      # consecutive successes before a widened spacing is narrowed again
_BACKOFF_S = (15.0, 30.0, 60.0, 120.0, 240.0)   # pauses after a 503 / dropped connection before giving up on a file
_MAX_SPACING_S = 12.0
_MAX_DECOMPRESSED = 64 * 1024 * 1024     # a busy hour is ~2 MB of records; anything near this is not a tick file
_MAX_QUOTE_HOURS = 48
_EMPTY_IS_FINAL_AFTER = pd.Timedelta(days=3)   # an empty answer for a recent hour may only mean "not published yet"
_FREQ = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "1d": None}
_REC = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("ask_size", ">f4"), ("bid_size", ">f4")])
_QUOTE_COLS = ["bid", "ask", "bid_size", "ask_size"]
_BAR_COLS = ["open", "high", "low", "close", "volume", "ticks", "spread_avg", "spread_close", "bid_close", "ask_close"]

# symbol: (base, quote, price scale of the integer prices, pip, market type)
_FX, _CM = MarketType.FX, MarketType.COMMODITY
_SPEC: dict[str, tuple[str, str, float, float, MarketType]] = {
    "EURUSD": ("EUR", "USD", 1e5, 1e-4, _FX), "GBPUSD": ("GBP", "USD", 1e5, 1e-4, _FX), "USDJPY": ("USD", "JPY", 1e3, 1e-2, _FX),
    "USDCHF": ("USD", "CHF", 1e5, 1e-4, _FX), "AUDUSD": ("AUD", "USD", 1e5, 1e-4, _FX), "USDCAD": ("USD", "CAD", 1e5, 1e-4, _FX),
    "NZDUSD": ("NZD", "USD", 1e5, 1e-4, _FX), "EURGBP": ("EUR", "GBP", 1e5, 1e-4, _FX), "EURJPY": ("EUR", "JPY", 1e3, 1e-2, _FX),
    "EURCHF": ("EUR", "CHF", 1e5, 1e-4, _FX), "GBPJPY": ("GBP", "JPY", 1e3, 1e-2, _FX), "AUDJPY": ("AUD", "JPY", 1e3, 1e-2, _FX),
    "EURAUD": ("EUR", "AUD", 1e5, 1e-4, _FX),
    "XAUUSD": ("XAU", "USD", 1e3, 1e-2, _CM), "XAGUSD": ("XAG", "USD", 1e3, 1e-2, _CM),
}
_SIZE_UNIT = {_FX: 1e6, _CM: 1e6}        # raw tick sizes are in millions of base units (a typical gold quote is 0.00045 = 450 oz)
_LIMITATION = ("One Swiss ECN broker's (Dukascopy) own top-of-book quotes and quoted sizes, not a consolidated interbank tape; no trades. "
               "Retrieval is throttled to one hourly file every several seconds, so long tick histories and long daily histories are "
               "impractical (a daily bar costs 24 files; fetch refuses windows needing many new files). Overnight rollover (swap) is "
               "not charged. Curated instrument list. The provider's terms restrict redistribution: the cache is local only.")


def _fx_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The FX trading day each UTC timestamp belongs to (17:00 New York roll), as midnight-UTC labels.
    Anything between Friday 17:00 and Sunday 17:00 New York belongs to Monday."""
    wall = index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=24 - ROLL_HOUR_NY)
    day = wall.normalize()
    day = day + pd.to_timedelta(np.select([day.day_of_week == 5, day.day_of_week == 6], [2, 1], 0), unit="D")
    return pd.DatetimeIndex(day).tz_localize("UTC")


def _roll_utc(day: pd.Timestamp) -> pd.Timestamp:
    """17:00 New York on calendar date `day`, in UTC (21:00Z under daylight time, 22:00Z under standard time)."""
    return (pd.Timestamp(day.date()).tz_localize(NY) + pd.Timedelta(hours=ROLL_HOUR_NY)).tz_convert("UTC")


def _never_open(hour: pd.Timestamp) -> bool:
    """Hours inside the weekend closure for which no request is made: all of Saturday and Sunday before 20:00 UTC.
    (The market shuts Friday 17:00 New York = 21:00/22:00Z and reopens Sunday 17:00 New York; the margin is deliberate.)"""
    return hour.day_of_week == 5 or (hour.day_of_week == 6 and hour.hour < 20)


@register
class Dukascopy(MarketAdapter):
    id = "dukascopy"
    name = "Dukascopy historical tick datafeed (spot FX and metals, bid/ask)"
    market_types = (MarketType.FX, MarketType.COMMODITY)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.QUOTES)
    intervals = tuple(_FREQ)
    trading_days = 260.0                 # five FX days a week
    session_hours = 24.0
    fidelity = "quotes"
    limitations = {MarketType.FX: _LIMITATION, MarketType.COMMODITY: "Spot gold and silver (XAUUSD, XAGUSD) only. " + _LIMITATION}
    verify_spec = (
        {"symbol": "EURUSD", "kind": "quotes", "interval": "native", "start": "2024-06-12T14:00", "end": "2024-06-12T15:00", "min_rows": 5000},
        {"symbol": "EURUSD", "kind": "bars", "interval": "5m", "start": "2024-06-12T12:00", "end": "2024-06-12T15:00", "min_rows": 36},
        {"symbol": "XAUUSD", "kind": "bars", "interval": "1h", "start": "2020-03-16T13:00", "end": "2020-03-16T15:00", "min_rows": 2},
    )
    #: Only the window the example already downloads: anything longer costs one throttled request per instrument-hour.
    research_universes = {
        "fx_week_5m": {"symbols": ["EURUSD", "USDJPY", "XAUUSD"], "interval": "5m", "start": "2024-06-09T21:00", "end": "2024-06-14T21:00"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=SPACING_S, timeout_s=45.0, retries=0)   # retries are handled here, slowly
        self.max_downloads_per_fetch = 400      # new hourly files one fetch may request; raise deliberately, never casually
        self.downloads = 0                       # hourly files requested from the server by this instance
        self.refusals = 0                        # of which answered 503 / failed at the network level (each backed off)
        self._streak = 0                         # consecutive successful downloads
        self._refresh = False                    # verify(): bypass the raw cache too
        self._refreshed: set[Path] = set()

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        """Static conventions (the datafeed has no metadata endpoint). `tick_size` is the pip; the quoted price
        increment is `meta["price_increment"]` (a tenth of a pip for FX, 0.001 for metals)."""
        if symbol not in _SPEC:
            raise KeyError(f"dukascopy: unknown symbol {symbol!r}; curated set is {sorted(_SPEC)}")
        base, quote, scale, pip, market = _SPEC[symbol]
        metal = market is MarketType.COMMODITY
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=market, name=f"{base}/{quote} spot", base=base, quote=quote, tick_size=pip,
            settlement="cash",
            meta={"price_scale": scale, "price_increment": 1.0 / scale, "pip": pip, "unit": "troy ounce" if metal else base,
                  "value_date": "T+1" if symbol == "USDCAD" else "T+2", "rollover": "17:00 New York; swap not modelled",
                  "daily_bar": "FX day ending 17:00 New York, stamped at 00:00Z of that weekday", "prices": "mid of Dukascopy bid/ask",
                  "feed": "single broker (Dukascopy Bank SA ECN)"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """A curated set: seven USD majors, six liquid crosses, spot gold and silver. The datafeed carries many more
        symbols; only these have had their price scale checked against an independent price level."""
        return [self.instrument(s) for s in _SPEC]

    # ---- raw hourly files ---------------------------------------------------------------------------------
    def _raw_path(self, symbol: str, hour: pd.Timestamp) -> Path:
        return cache_dir() / self.id / "raw_bi5" / symbol / f"{hour.year:04d}" / f"{hour:%Y%m%d}_{hour.hour:02d}.bi5"

    def _is_cached(self, symbol: str, hour: pd.Timestamp) -> bool:
        path = self._raw_path(symbol, hour)
        return path.is_file() and not (self._refresh and path not in self._refreshed)

    def _download(self, url: str) -> bytes:
        """One hourly file, politely (see SPACING_S). A 503 or a dropped connection widens the spacing by half (capped;
        narrowed again only after a run of successes) and is retried after long pauses; if the server still refuses,
        the error says so rather than hammering it."""
        for pause in (*_BACKOFF_S, None):
            try:
                self.downloads += 1
                raw = self.http.get_bytes(url)
                self._streak += 1
                if self._streak % _RECOVER_AFTER == 0:
                    self.http.min_interval_s = max(self.http.min_interval_s / 1.5, SPACING_S)
                return raw
            except HttpError as exc:
                if exc.status == 404:
                    return b""                   # no file for this hour
                if exc.status not in (None, 429, 500, 502, 503, 504):
                    raise
                self.refusals, self._streak = self.refusals + 1, 0
                self.http.min_interval_s = min(self.http.min_interval_s * 1.5, _MAX_SPACING_S)
                if pause is None:
                    raise AdapterUnavailable(f"{self.id}: the datafeed kept refusing ({exc.status or 'network error'}) after pauses of "
                                             f"{_BACKOFF_S} s for {url}; it throttles hard — try again later") from exc
                time.sleep(pause)
        raise AssertionError("unreachable")

    def _hour_raw(self, symbol: str, hour: pd.Timestamp) -> bytes:
        """The compressed file for one instrument-hour: from the raw cache if present, else downloaded once and kept."""
        path = self._raw_path(symbol, hour)
        if self._is_cached(symbol, hour):
            return path.read_bytes()
        raw = self._download(f"{BASE}/{symbol}/{hour.year:04d}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5")
        _records(raw)                            # must parse before it is allowed into the cache
        age = pd.Timestamp.now(tz="UTC") - (hour + pd.Timedelta(hours=1))
        if age >= (pd.Timedelta(hours=2) if raw else _EMPTY_IS_FINAL_AFTER):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(path)
            self._refreshed.add(path)
        return raw

    def _ticks(self, symbol: str, hour: pd.Timestamp) -> pd.DataFrame:
        _, _, scale, _, market = _SPEC[symbol]
        rec = _records(self._hour_raw(symbol, hour))
        ts = int(hour.timestamp()) * 1000 + rec["ms"].astype("int64")
        unit = _SIZE_UNIT[market]
        size = lambda column: np.round(rec[column].astype("float64") * unit, 0)   # noqa: E731  float32 millions -> whole base units
        return pd.DataFrame({"bid": rec["bid"] / scale, "ask": rec["ask"] / scale, "bid_size": size("bid_size"), "ask_size": size("ask_size")},
                            index=to_utc_index(ts, unit="ms"))

    def _plan(self, symbol: str, first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
        """Completed, possibly-open hours in [first, last), after checking the request is not absurd."""
        if symbol not in _SPEC:
            raise KeyError(f"dukascopy: unknown symbol {symbol!r}; curated set is {sorted(_SPEC)}")
        last = min(last, pd.Timestamp.now(tz="UTC").floor("h"))
        if first >= last:
            return []
        span = pd.date_range(first.floor("h"), last.ceil("h"), freq="h", inclusive="left")
        hours = list(span[~((span.day_of_week == 5) | ((span.day_of_week == 6) & (span.hour < 20)))])    # as _never_open
        missing = 0
        for hour in hours:
            missing += 0 if self._is_cached(symbol, hour) else 1
            if missing > self.max_downloads_per_fetch:
                spacing = self.http.min_interval_s
                raise ValueError(
                    f"dukascopy: {symbol} {first:%Y-%m-%d %H:%M}..{last:%Y-%m-%d %H:%M} UTC spans {len(hours)} market hours and more than "
                    f"{self.max_downloads_per_fetch} of those hourly files are not in the local cache. The datafeed is one file per "
                    f"instrument-hour, tolerates about one request every {spacing:g} s and is often slower, so {len(hours)} files would take "
                    f"at least {len(hours) * spacing / 60:.0f} minutes; the limit is {self.max_downloads_per_fetch} new files per fetch. Ask for a "
                    f"smaller window (a daily bar alone costs 24 files) or fetch it in pieces — every hour is cached permanently once "
                    f"downloaded — or raise `adapter.max_downloads_per_fetch` deliberately.")
        return hours

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Ticks (`QUOTES`, any `interval`) or mid-price bars built from them, for timestamps / bar starts in [start, end).
        `start=None` means the last hour (quotes), day (intraday bars) or week (daily bars) before `end`."""
        kind = DataKind(kind)
        now = pd.Timestamp.now(tz="UTC").floor("h")
        end = now if end is None else min(end, now)
        if kind is DataKind.QUOTES:
            start = end - pd.Timedelta(hours=1) if start is None else start
            if end - start > pd.Timedelta(hours=_MAX_QUOTE_HOURS):
                raise ValueError(f"dukascopy: a tick request may span at most {_MAX_QUOTE_HOURS} hours (asked for {end - start}); "
                                 f"use bars for longer windows")
            frames = [self._ticks(symbol, h) for h in self._plan(symbol, start, end)]
            ticks = pd.concat(frames) if frames else _empty(_QUOTE_COLS)
            return ticks[(ticks.index >= start) & (ticks.index < end)] if len(ticks) else _empty(_QUOTE_COLS)
        if kind is not DataKind.BARS:
            raise ValueError(f"dukascopy serves bars and quotes, not {kind.value}")
        if interval not in _FREQ:
            raise ValueError(f"interval must be one of {list(_FREQ)}")
        if interval == "1d":
            first_day = (end - pd.Timedelta(days=7) if start is None else start).ceil("D")
            last_day = end.ceil("D") - pd.Timedelta(days=1)                     # labels are < end
            first_day += pd.Timedelta(days={5: 2, 6: 1}.get(first_day.day_of_week, 0))
            last_day -= pd.Timedelta(days={5: 1, 6: 2}.get(last_day.day_of_week, 0))
            while last_day >= first_day and _roll_utc(last_day) > now:           # only completed FX days
                last_day -= pd.Timedelta(days={0: 3}.get(last_day.day_of_week, 1))
            if last_day < first_day:
                return _empty(_BAR_COLS)
            opened = first_day - pd.Timedelta(days={0: 3}.get(first_day.day_of_week, 1))   # the previous weekday's roll
            lo, hi = _roll_utc(opened), _roll_utc(last_day)
        else:
            lo = (end - pd.Timedelta(days=1) if start is None else start)
            hi = end
        parts = []
        for hour in self._plan(symbol, lo, hi):
            ticks = self._ticks(symbol, hour)
            if len(ticks):
                parts.append(_aggregate(ticks, interval))
        if not parts:
            return _empty(_BAR_COLS)
        merged = pd.concat(parts).groupby(level=0, sort=True).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "ticks": "sum", "spread_sum": "sum",
             "spread_close": "last", "bid_close": "last", "ask_close": "last"})
        merged["spread_avg"] = merged.pop("spread_sum") / merged["ticks"]
        merged.index = to_utc_index(merged.index)
        if interval == "1d":
            keep = (merged.index >= first_day) & (merged.index <= last_day)
        else:
            keep = (merged.index >= lo) & (merged.index < hi)
        return merged.loc[keep, _BAR_COLS]

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The last tick of the most recent published hour — a DELAYED historical quote (up to hours old, older over a
        weekend), good enough to mark a paper position, not a live price."""
        hour, asked = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1), 0
        for _ in range(96):
            if not _never_open(hour):
                asked += 0 if self._is_cached(symbol, hour) else 1
                ticks = self._ticks(symbol, hour)
                if len(ticks):
                    last = ticks.iloc[-1]
                    return {"bid": float(last["bid"]), "ask": float(last["ask"]), "bid_size": float(last["bid_size"]), "ask_size": float(last["ask_size"]),
                            "ts": ticks.index[-1].isoformat(), "source": "delayed_tick"}
                if asked >= 6:                   # never walk far back through the server
                    break
            hour -= pd.Timedelta(hours=1)
        raise AdapterUnavailable(f"{self.id}: no recent ticks published for {symbol}")

    def verify(self) -> Verification:
        """As the base class, but the raw hourly cache is bypassed too, so the sample really comes off the network."""
        self._refresh, self._refreshed = True, set()
        try:
            return super().verify()
        finally:
            self._refresh = False

    # ---- frictions ----------------------------------------------------------------------------------------
    def measured_spread(self, symbol: str, start: Any, end: Any, interval: str = "5m") -> dict[str, float]:
        """Spread statistics measured from the ticks behind the bars of a window (cached like any history call).
        `half_spread_bps_close` — the mean over bars of half the closing spread relative to the closing mid — is what a
        strategy trading at bar closes pays on average, and is what `measured_cost_model` charges."""
        bars = self.history(symbol, DataKind.BARS, start, end, interval)
        if bars.empty:
            raise ValueError(f"dukascopy: no ticks for {symbol} in {start}..{end}; cannot measure a spread")
        pip = _SPEC[symbol][3]
        return {"bars": float(len(bars)), "ticks": float(bars["ticks"].sum()),
                "half_spread_bps_close": float((bars["spread_close"] / bars["close"]).mean() * 1e4 / 2.0),
                "half_spread_bps_tick_avg": float((bars["spread_avg"] * bars["ticks"] / bars["close"]).sum() / bars["ticks"].sum() * 1e4 / 2.0),
                "spread_pips_close_mean": float(bars["spread_close"].mean() / pip), "spread_pips_close_median": float(bars["spread_close"].median() / pip),
                "spread_pips_close_max": float(bars["spread_close"].max() / pip)}

    def measured_cost_model(self, symbol: str, start: Any, end: Any, interval: str = "5m") -> CostModel:
        """The venue cost model with the half-spread MEASURED on this window's bars instead of the fallback figure."""
        stats = self.measured_spread(symbol, start, end, interval)
        base = self.cost_model(self.instrument(symbol))
        return base.with_(half_spread_bps=stats["half_spread_bps_close"],
                          notes=f"Half-spread MEASURED: mean closing half-spread of {int(stats['bars'])} {interval} bars, {start}..{end} "
                                f"({stats['spread_pips_close_mean']:.2f} pips full spread on average). " + _COST_NOTES)

    def cost_model(self, instrument: Instrument) -> CostModel:
        metal = instrument.market_type is MarketType.COMMODITY
        return CostModel(
            fee_bps=0.525 if metal else 0.35,    # published: USD 52.5 (metals) / USD 35 (FX) per USD 1 million traded, base tier
            half_spread_bps=_FALLBACK_HALF_SPREAD_BPS[instrument.symbol],
            slippage_bps=0.0,                    # fills assumed at the quoted top of book; see notes
            max_participation=0.05,              # of the bar's summed QUOTED size (there is no traded volume); assumption
            settlement="T+1" if instrument.symbol == "USDCAD" else "T+2",
            notes="Half-spread here is a FALLBACK measured from this instrument's ticks in one hour (2024-06-12 12:00-13:00 UTC); a liquid-hour "
                  "figure understates the all-day average — use measured_cost_model(symbol, start, end) to charge the spread of your own window. "
                  + _COST_NOTES,
            sources=(FEES_URL,))


_COST_NOTES = ("Published fact: Dukascopy volume commission, base tier (net deposit < USD 5,000), USD 35 per USD 1 million traded for currency "
               "pairs and USD 52.5 for precious metals, per side; larger accounts pay less. Measured: the spread, from this broker's own ticks. "
               "Assumptions: fills at the quoted top of book with no extra slippage or impact (reasonable only for orders below the quoted "
               "size, roughly 1 million base units); a 5 % cap against summed quoted size. NOT charged: overnight rollover (swap) at 17:00 "
               "New York, including the triple roll on Wednesdays. One broker's feed, not a consolidated interbank tape.")

#: Fallback only. Half of the tick-weighted mean quoted spread, in bp of the mid, measured by this adapter from each
#: instrument's own ticks in ONE hour: 2024-06-12 12:00-13:00 UTC (7,300-22,900 ticks each; a London/New York hour that
#: contained a US CPI release). Asian hours and the 17:00 New York roll are wider, so prefer `measured_cost_model`.
_FALLBACK_HALF_SPREAD_BPS: dict[str, float] = {
    "EURUSD": 0.158, "GBPUSD": 0.354, "USDJPY": 0.260, "USDCHF": 0.570, "AUDUSD": 0.817, "USDCAD": 0.475, "NZDUSD": 1.056,
    "EURGBP": 0.726, "EURJPY": 0.443, "EURCHF": 0.795, "GBPJPY": 0.701, "AUDJPY": 0.662, "EURAUD": 0.892,
    "XAUUSD": 0.953, "XAGUSD": 6.202,
}


def _records(raw: bytes) -> np.ndarray:
    """Decode one .bi5 payload into its 20-byte records. Data only: nothing is executed; size is capped."""
    if not raw:
        return np.empty(0, dtype=_REC)
    decoder = lzma.LZMADecompressor()
    data = decoder.decompress(raw, max_length=_MAX_DECOMPRESSED)
    if len(data) >= _MAX_DECOMPRESSED:
        raise ValueError("dukascopy: hourly file decompresses beyond the size cap; refusing it")
    if len(data) % _REC.itemsize:
        raise ValueError(f"dukascopy: {len(data)} bytes is not a whole number of {_REC.itemsize}-byte tick records (truncated download?)")
    rec = np.frombuffer(data, dtype=_REC)
    if len(rec) and int(rec["ms"].max()) >= 3_600_000:
        raise ValueError("dukascopy: tick offset beyond one hour; not an hourly tick file")
    return rec


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in columns}, index=to_utc_index([]))


def _aggregate(ticks: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Partial bars for one hour of ticks, keyed by bar start (or FX-day label); `fetch` merges partials across hours."""
    label = _fx_day(ticks.index) if interval == "1d" else ticks.index.floor(_FREQ[interval])
    work = pd.DataFrame({"mid": (ticks["bid"] + ticks["ask"]) / 2.0, "size": ticks["bid_size"] + ticks["ask_size"],
                         "spread": ticks["ask"] - ticks["bid"], "bid": ticks["bid"], "ask": ticks["ask"]})
    grouped = work.groupby(label, sort=True)
    return pd.DataFrame({
        "open": grouped["mid"].first(), "high": grouped["mid"].max(), "low": grouped["mid"].min(), "close": grouped["mid"].last(),
        "volume": grouped["size"].sum(), "ticks": grouped["mid"].size().astype("float64"), "spread_sum": grouped["spread"].sum(),
        "spread_close": grouped["spread"].last(), "bid_close": grouped["bid"].last(), "ask_close": grouped["ask"].last()})
