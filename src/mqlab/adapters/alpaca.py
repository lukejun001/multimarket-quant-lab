"""Alpaca market data — US stocks and ETFs: daily AND intraday bars from the consolidated tape since 2016, and a live
two-sided quote for paper trading. Needs the free paper-account keys (ALPACA_API_KEY, ALPACA_API_SECRET), sent in
headers. DATA ONLY: this adapter never touches Alpaca's trading API, paper or live.

Source: https://data.alpaca.markets/v2/stocks (https://docs.alpaca.markets/reference/stockbars). Verified with a
real key on 2026-12-03.

Conventions (tested):
  * Bars are consolidated-tape (SIP) aggregates with `adjustment=all`: total-return, like the other equity adapters.
    Daily bars also carry `close_raw`, the close as traded. That close is the last consolidated trade in the day's
    bar, which can sit a few tenths of a percent from the official closing-auction price other vendors report
    (SPY, 23 March 2020: 222.68 here, 222.95 official).
  * A daily bar is stamped 00:00 UTC of its New York trading date. An intraday bar is stamped at its start, in UTC,
    and only regular-session bars (09:30-16:00 New York) are returned; pre-market and after-hours bars are dropped.
  * The free plan serves the consolidated tape only for data older than 15 minutes, so the newest bars lag by that much.
  * `live_quote` is the latest quote on IEX, one exchange with a few percent of volume: its spread is usually wider
    than the national best bid and offer. Outside market hours it falls back to the last bar.
  * A symbol written `TICKER@YEAR` (`FB@2018`) means the company that traded under that ticker at the end of that
    year, whatever it is called now and whether or not it still trades: the request is made with Alpaca's `asof`
    parameter. Its history ends where the company's does (bought, merged, delisted), or earlier where this module
    cuts it (see `history_end`), and its live quote is always the last bar, never a book.
"""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import pandas as pd

from mqlab.adapters._index_members import BAD_BARS, CUT, ENDED, MEASURED_HALF_SPREAD_BPS_DATED, UNIVERSE_2015, UNMEASURED_HALF_SPREAD_BPS_DATED
from mqlab.adapters._us_equity import KNOWN_ETFS, regular_hours, session_dates, session_is_final, us_stock_cost_model
from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://data.alpaca.markets/v2/stocks"
_TIMEFRAME = {"1d": ("1Day", 1440), "1h": ("1Hour", 60), "15m": ("15Min", 15), "5m": ("5Min", 5), "1m": ("1Min", 1)}
#: Half-spread of the national best bid and offer, in basis points, MEASURED from this adapter's consolidated quote
#: history: the 95th percentile, across 84 trading days from November 2025 to October 2026 (every third session), of
#: the median half-spread in the minute from 15:30 New York. Medians were 0.07, 0.13, 0.19, 0.58 and 0.36; the worst
#: single day was 0.27, 0.52, 0.52, 0.65 and 1.28. The generic US stock model assumes 1.0 for an ETF, several times
#: too wide for these. `measure_half_spread` reproduces one day's figure.
MEASURED_HALF_SPREAD_BPS = {"SPY": 0.16, "QQQ": 0.29, "IWM": 0.35, "TLT": 0.63, "GLD": 0.65}
#: MEASURED the same way for the sector ETFs and the large stocks, on fewer days and at two times of day: the 95th
#: percentile of the national best bid and offer half-spread over one minute at 10:00 and at 15:30 New York on 18 trading
#: days (every 14th session from 2025-11-03 to 2026-10-15), 36 readings a symbol. Several large stocks are far wider
#: than the 2 bp a stock is assumed to cost when unmeasured.
MEASURED_HALF_SPREAD_BPS_2026 = {
    "XLB": 1.11, "XLE": 1.09, "XLF": 1.01, "XLI": 0.98, "XLK": 1.0, "XLP": 0.66, "XLU": 1.22, "XLV": 0.88, "XLY": 1.45, "MSFT": 1.49, "AAPL": 1.07,
    "AMZN": 1.39, "GOOGL": 1.48, "JPM": 3.55, "XOM": 2.61, "V": 4.26, "WMT": 1.42, "BAC": 1.04, "UNH": 3.68, "PG": 2.87, "VZ": 1.28, "CVX": 3.19,
    "INTC": 1.65, "MA": 6.19, "KO": 1.23, "HD": 5.21, "WFC": 2.67, "CSCO": 1.83, "BA": 7.07, "DIS": 2.49, "PEP": 3.8, "CMCSA": 2.3, "ORCL": 5.44,
    "C": 3.32, "MCD": 4.49, "ABT": 4.07, "NFLX": 1.41, "LLY": 8.33, "ADBE": 6.74, "MDT": 3.69, "PM": 9.07, "ABBV": 8.99, "AMGN": 7.94, "NKE": 1.79,
    "UNP": 11.58, "HON": 9.41, "AVGO": 3.95, "CRM": 7.06, "PYPL": 2.16,
}
#: Forty of the largest US-listed companies at the end of 2018, the year before the stock universe's sample starts. Chosen
#: as of then so the list does not select later winners. It is the author's list from memory of that ranking, not an
#: index's official membership, and it leaves out companies since renamed (Facebook), with unusual tickers (Berkshire)
#: or later reshaped by large spin-offs (Johnson & Johnson, Pfizer, AT&T, Merck, IBM, 3M), which is a mild survivorship bias.
LARGE_STOCKS_2018 = ("MSFT", "AAPL", "AMZN", "GOOGL", "JPM", "XOM", "V", "WMT", "BAC", "UNH", "PG", "VZ", "CVX", "INTC", "MA", "KO", "HD", "WFC",
                     "CSCO", "BA", "DIS", "PEP", "CMCSA", "ORCL", "C", "MCD", "ABT", "NFLX", "LLY", "ADBE", "MDT", "PM", "ABBV", "AMGN", "NKE",
                     "UNP", "HON", "AVGO", "CRM", "PYPL")
_PLAN = "free plan: consolidated-tape bars from 2016, delayed 15 minutes; the live quote is IEX only, not the national best bid and offer"


@register
class Alpaca(MarketAdapter):
    id = "alpaca"
    name = "Alpaca market data (US stocks and ETFs: daily and intraday consolidated bars, live IEX quote)"
    market_types = (MarketType.EQUITY, MarketType.ETF)
    source_url = BASE
    access = "free_key"
    env_keys = ("ALPACA_API_KEY", "ALPACA_API_SECRET")
    kinds = (DataKind.BARS,)
    intervals = ("1d", "1h", "15m", "5m", "1m")
    fidelity = "bars"
    limitations = {MarketType.EQUITY: _PLAN, MarketType.ETF: _PLAN}
    verify_spec = (
        {"symbol": "SPY", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 250},
        {"symbol": "AAPL", "kind": "bars", "interval": "1h", "start": "2024-03-04", "end": "2024-03-09", "min_rows": 35},
        {"symbol": "QQQ", "kind": "bars", "interval": "5m", "start": "2024-03-04", "end": "2024-03-05", "min_rows": 78},
    )
    research_universes = {
        # Intraday history starts where the free plan's does (2016): a verdict needs years, not months, of out-of-sample bars.
        "etfs_1h": {"symbols": ["SPY", "QQQ", "IWM", "TLT", "GLD"], "interval": "1h", "start": "2016-01-01", "end": "2026-11-01", "market_type": "etf"},
        "etfs_15m": {"symbols": ["SPY", "QQQ", "IWM"], "interval": "15m", "start": "2016-01-01", "end": "2026-11-01", "market_type": "etf"},
        "sector_etfs_1h": {"symbols": ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"], "interval": "1h",
                           "start": "2016-01-01", "end": "2026-11-01", "market_type": "etf",
                           "note": "the market and nine sectors: relative value between a sector and the market, within the day"},
        "large_stocks_1h": {"symbols": list(LARGE_STOCKS_2018), "interval": "1h", "start": "2019-01-01", "end": "2026-11-01", "market_type": "equity",
                            "note": "40 of the largest US companies as of the end of 2018, fixed before the sample starts so that later winners "
                                    "are not picked with hindsight; enough names for cross-sectional (long some, short others) rules"},
        "sector_etfs": {"symbols": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"], "interval": "1d",
                        "start": "2016-01-01", "end": "2026-11-01", "market_type": "etf"},
        # The same list as of the end of 2018 (`FB@2018` ...) was the universe from 2026-12-04 to 2026-12-05 and ideas 155, 156 and
        # 162 were judged on it; its symbols still work. This one starts three years earlier, as early as Alpaca's history does.
        "sp500_2015": {"symbols": list(UNIVERSE_2015), "interval": "1d", "start": "2016-01-01", "end": "2026-11-01", "market_type": "equity",
                       "note": "every company in the S&P 500 at the end of 2015, fixed before the sample starts: includes the ones later "
                               "bought, merged or delisted, whose columns end early. Built for cross-sectional rules: rank all of them, "
                               "hold the extremes"},
        "large_stocks": {"symbols": list(LARGE_STOCKS_2018), "interval": "1d", "start": "2019-01-01", "end": "2026-11-01", "market_type": "equity",
                         "note": "the same 40 companies on daily bars: one selective rule checked on 40 names every day makes many "
                                 "separate bets a year even when it fires rarely on any one of them"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.35)      # 200 requests a minute on the free plan

    def _get(self, path: str, **params: Any) -> Any:
        self.require()
        return self.http.get_json(f"{BASE}/{path}", params=params, headers={
            "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"]})

    @staticmethod
    def as_of(symbol: str) -> tuple[str, str | None]:
        """("FB", "2018-12-31") for "FB@2018": the ticker to ask for and the date it had that meaning. (symbol, None) otherwise."""
        ticker, sep, year = symbol.partition("@")
        if not sep:
            return symbol, None
        if not (ticker and len(year) == 4 and year.isdigit()):
            raise ValueError(f"alpaca: a dated symbol looks like 'FB@2018' (the ticker as of the end of that year), not {symbol!r}")
        return ticker, f"{year}-12-31"

    def instrument(self, symbol: str) -> Instrument:
        ticker, asof = self.as_of(symbol)
        etf = ticker.upper() in KNOWN_ETFS
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.ETF if etf else MarketType.EQUITY, name=symbol, base=ticker,
                          quote="USD", tick_size=0.01, lot_size=1.0, settlement="physical",
                          meta={"feed": "sip (consolidated tape), 15 minutes delayed", "adjusted": "total return (splits and dividends)",
                                **({"ticker_as_of": asof} if asof else {})})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """The symbols of the research universes. Any US-listed ticker can still be requested directly."""
        return [self.instrument(s) for s in dict.fromkeys(s for u in self.research_universes.values() for s in u["symbols"])]

    def _bars(self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp, adjustment: str) -> pd.DataFrame:
        rows, token = [], None
        ticker, asof = self.as_of(symbol)
        dated = {"asof": asof} if asof else {}
        while True:
            page = self._get(f"{quote(ticker, safe='')}/bars", timeframe=timeframe, start=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             end=end.strftime("%Y-%m-%dT%H:%M:%SZ"), adjustment=adjustment, feed="sip", limit=10000, **dated,
                             **({"page_token": token} if token else {}))
            rows.extend(page.get("bars") or [])
            token = page.get("next_page_token")
            if not token:
                break
        frame = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
        out = frame.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}).drop(columns="t").astype("float64")
        out.index = to_utc_index(frame["t"])
        return out

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval not in _TIMEFRAME:
            raise ValueError(f"alpaca adapter serves bars at {self.intervals}")
        timeframe, minutes = _TIMEFRAME[interval]
        now = pd.Timestamp.now(tz="UTC")
        delayed = now - pd.Timedelta(minutes=16)                 # the free plan refuses consolidated data newer than 15 minutes
        start = start if start is not None else pd.Timestamp("2016-01-01", tz="UTC")
        end = min(end, delayed) if end is not None else delayed
        if start >= end:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=to_utc_index([]))
        out = self._bars(symbol, timeframe, start, end - pd.Timedelta(seconds=1), "all")
        if interval == "1d":
            raw = self._bars(symbol, timeframe, start, end - pd.Timedelta(seconds=1), "raw")
            out.index, raw.index = session_dates(out.index), session_dates(raw.index)
            out["close_raw"] = raw["close"].reindex(out.index)
            if len(out) and not session_is_final(out.index[-1], now):
                out = out.iloc[:-1]
        else:
            out = out[regular_hours(out.index, minutes).to_numpy()]
            out = out[out.index + pd.Timedelta(minutes=minutes) <= delayed]      # a bar still forming is not returned
        cut = self.history_end(symbol)
        if cut is not None:
            out = out[out.index < cut + pd.Timedelta(days=1)]
        if symbol in BAD_BARS and interval == "1d":
            out = out[~out.index.isin([pd.Timestamp(day, tz="UTC") for day in BAD_BARS[symbol]])]
        return out[(out.index >= start.normalize() if interval == "1d" else out.index >= start) & (out.index < end)]

    def history_end(self, symbol: str) -> pd.Timestamp | None:
        """The last bar this adapter serves for a dated symbol whose series Alpaca stitches wrongly after a
        reorganisation (see `_index_members.CUT`), or None. A position held on that bar is paid out in cash at its close."""
        return pd.Timestamp(CUT[symbol], tz="UTC") if symbol in CUT else None

    def quotable(self, symbol: str) -> bool:
        return symbol not in ENDED and symbol not in CUT

    def live_quote(self, symbol: str) -> dict[str, Any]:
        ticker, asof = self.as_of(symbol)
        if not self.quotable(symbol):         # the company no longer trades: its last price, which is what a holder was paid out at
            last = pd.Timestamp(ENDED.get(symbol) or CUT[symbol], tz="UTC") + pd.Timedelta(days=1)
            bars = self.fetch(symbol, DataKind.BARS, last - pd.Timedelta(days=10), last, "1d")
            close, half = float(bars["close"].iloc[-1]), self.cost_model(self.instrument(symbol)).half_spread_bps / 1e4
            return {"bid": close * (1 - half), "ask": close * (1 + half), "ts": bars.index[-1].isoformat(), "source": "last_bar"}
        try:
            if asof:                  # the ticker may have changed hands since: ask for the latest quote of the company that had it then
                now = pd.Timestamp.now(tz="UTC")
                page = self._get(f"{quote(ticker, safe='')}/quotes", feed="iex", asof=asof, sort="desc", limit=1,
                                 start=(now - pd.Timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"), end=now.strftime("%Y-%m-%dT%H:%M:%SZ"))
                q = (page.get("quotes") or [{}])[0]
            else:
                q = self._get(f"{quote(symbol, safe='')}/quotes/latest", feed="iex").get("quote") or {}
            bid, ask = float(q.get("bp") or 0.0), float(q.get("ap") or 0.0)
            if 0 < bid < ask and (ask - bid) / ask < 0.02:           # a real two-sided market; IEX shows empty or absurd quotes when closed
                return {"bid": bid, "ask": ask, "ts": str(q.get("t")), "source": "book"}
        except Exception:
            pass
        return super().live_quote(symbol)

    def measure_half_spread(self, symbol: str, day: str, time: str = "15:30") -> float:
        """Median NBBO half-spread in basis points over one minute of consolidated quotes (New York `time` on `day`)."""
        start = pd.Timestamp(f"{day} {time}").tz_localize("America/New_York").tz_convert("UTC")
        ticker, asof = self.as_of(symbol)
        page = self._get(f"{quote(ticker, safe='')}/quotes", start=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         end=(start + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), feed="sip", limit=1000, **({"asof": asof} if asof else {}))
        spreads = sorted((q["ap"] - q["bp"]) / (q["ap"] + q["bp"]) * 1e4 for q in page.get("quotes") or [] if 0 < q.get("bp", 0) < q.get("ap", 0))
        if not spreads:
            raise ValueError(f"alpaca returned no two-sided quotes for {symbol} at {day} {time}")
        return float(spreads[len(spreads) // 2])

    def cost_model(self, instrument: Instrument) -> CostModel:
        model = us_stock_cost_model(instrument.market_type is MarketType.ETF)
        ticker, asof = self.as_of(instrument.symbol.upper())
        if asof:
            own = MEASURED_HALF_SPREAD_BPS_DATED.get(instrument.symbol.upper())
            return model.with_(
                half_spread_bps=own if own is not None else UNMEASURED_HALF_SPREAD_BPS_DATED, slippage_bps=0.5,
                notes=("Half-spread is MEASURED: the 95th percentile of six readings of the national best bid and offer half-spread, one minute "
                       "from 15:30 New York on six days across the company's last year of trading in the sample (see MEASURED_HALF_SPREAD_BPS_DATED); "
                       "the afternoon, because a daily-bar rule trades at the close. " if own is not None else
                       "Half-spread could not be measured for this company and is set to the 90th percentile of those that could. ")
                      + "It is applied to the whole history, so earlier years are costed at recent spreads. Slippage of 0.5 bp beyond the quote is an "
                        "assumption. The rest is the broker's model. " + model.notes,
                sources=model.sources + ("https://docs.alpaca.markets/reference/stockquotes-1",))
        measured = MEASURED_HALF_SPREAD_BPS.get(instrument.symbol.upper())
        wider_sample = MEASURED_HALF_SPREAD_BPS_2026.get(instrument.symbol.upper())
        if measured is None and wider_sample is not None:
            return model.with_(
                half_spread_bps=wider_sample, slippage_bps=0.5,
                notes="Half-spread is MEASURED: the 95th percentile of the national best bid and offer half-spread at 10:00 and at 15:30 New York on "
                      "18 days (see MEASURED_HALF_SPREAD_BPS_2026). Slippage of 0.5 bp beyond the quote is an assumption. The rest is the broker's model. "
                      + model.notes,
                sources=model.sources + ("https://docs.alpaca.markets/reference/stockquotes-1",))
        if measured is None:
            return model
        return model.with_(
            half_spread_bps=measured, slippage_bps=0.25,
            notes="Half-spread is MEASURED: the 95th percentile of the national best bid and offer half-spread at 15:30 New York on 84 days "
                  "(see MEASURED_HALF_SPREAD_BPS). Slippage of 0.25 bp beyond the quote is an assumption for a marketable order in an ETF this "
                  "liquid; it would be too low for large orders or at the open. The rest is the broker's model. " + model.notes,
            sources=model.sources + ("https://docs.alpaca.markets/reference/stockquotes-1",))
