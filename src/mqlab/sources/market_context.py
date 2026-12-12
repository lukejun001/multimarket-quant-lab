"""Market-wide daily series that no price adapter carries, read from keyless public files.

Series (one function each, returning a daily `pd.Series` indexed by the date the value belongs to, the value as published at
that day's close):
  vvix()                 Cboe VVIX, volatility of VIX (index level)                   cdn.cboe.com .../VVIX_History.csv
  skew()                 Cboe SKEW index                                                 .../SKEW_History.csv
  vix9d()                Cboe 9-day VIX (CLOSE column)                                   .../VIX9D_History.csv
  bid_to_cover_10y()     bid-to-cover ratio of each 10-year note auction (reopenings included, TIPS excluded), dated the auction day
  bid_to_cover_30y()     the same for 30-year bonds
  equity_put_call()      Cboe equity put/call ratio. NOT in `frame`: the public file `equitypc.csv` stops on 2019-10-04, so this function
                         refuses with `StaleSeriesError` (as does the sibling `totalpc.csv`). It is kept so that it starts working by itself if Cboe
                         revives the file.
and `auction_flags(index)`, 1.0/0.0 flags of Treasury coupon auction days by term (auction_2y_day ... auction_30y_day).
Treasury data comes from Fiscal Data's `auctions_query` (auction_date, bid_to_cover_ratio; announced auctions whose results are not yet in carry a null ratio and are skipped).

Point in time: `frame(index)` lags every series by one day, like the lab's other context series (api.py `CONTEXT_SERIES`): a value
dated day D is usable from 00:00 UTC of D+1 (Cboe publishes after the 16:00 close, Treasury auction results come out at about 13:00
New York), and is carried forward only `carry_days` (a week for Cboe; 45 days for auctions, which happen monthly), after which it is NaN.

Stale data is refused, never extended: a series whose last value is older than its `max_age_days` at the as-of date raises
`StaleSeriesError`; `frame` drops such a series and names it in `frame.attrs["missing"]` (as `signal_features` does). For `frame`
the as-of date is the end of `index` (capped at today), so a backtest over past dates is not refused because the file has moved on.
Cached under data/cache/market_context for `MAX_CACHE_HOURS`; no API key, nothing personal in any request.
"""
from __future__ import annotations

import calendar
import io
import time
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from mqlab import cache
from mqlab.http import http
from mqlab.sources.macro_releases import _new_york_dates

CBOE_HISTORY = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
CBOE_EQUITY_PC = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv"
AUCTIONS_URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
AUCTION_TERMS = ("2-Year", "3-Year", "5-Year", "7-Year", "10-Year", "20-Year", "30-Year")
MAX_CACHE_HOURS = 6.0


class StaleSeriesError(RuntimeError):
    def __init__(self, name: str, last: date, as_of: date, max_age_days: int):
        super().__init__(f"{name} ends on {last}, {(as_of - last).days} days before {as_of} (limit {max_age_days}); refusing to extend it")
        self.name, self.last, self.as_of, self.max_age_days = name, last, as_of, max_age_days


def _today() -> date:
    return pd.Timestamp.now(tz="UTC").date()


def _get_text(url: str, **kwargs) -> str:
    return http.get_text(url, **kwargs)                 # follows redirects; throttled per host


# ---- parsers (pure) ---------------------------------------------------------------------------------------------

def _series(dates: pd.Series, values: pd.Series, name: str) -> pd.Series:
    out = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(float), index=pd.DatetimeIndex(dates).normalize(), name=name)
    out = out[out.notna()].sort_index()
    out = out[~out.index.duplicated(keep="last")]
    if out.empty:
        raise ValueError(f"{name}: no numeric rows")
    return out


def parse_cboe_index(text: str, name: str, column: str | None = None) -> pd.Series:
    """A Cboe `<NAME>_History.csv`: header `DATE,<NAME>` or `DATE,OPEN,HIGH,LOW,CLOSE`, dates as MM/DD/YYYY. `column` defaults to the
    last column (the value, or CLOSE)."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip() for c in df.columns]
    if "DATE" not in df.columns:
        raise ValueError(f"{name}: no DATE column in {list(df.columns)}")
    column = column or df.columns[-1]
    if column not in df.columns:
        raise ValueError(f"{name}: no column {column!r} in {list(df.columns)}")
    return _series(pd.to_datetime(df["DATE"], format="%m/%d/%Y"), df[column], name)


def parse_cboe_put_call(text: str, name: str = "equity_put_call") -> pd.Series:
    """Cboe `equitypc.csv`: disclaimer lines, a `PRODUCT:` line, then `DATE,CALL,PUT,TOTAL,P/C Ratio` with M/D/YYYY dates."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip().upper().startswith("DATE,")), None)
    if start is None:
        raise ValueError(f"{name}: no DATE header row")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [str(c).strip() for c in df.columns]
    return _series(pd.to_datetime(df["DATE"], format="%m/%d/%Y"), df["P/C Ratio"], name)


def parse_auctions(payload: dict) -> pd.DataFrame:
    """Fiscal Data `auctions_query` JSON -> one row per nominal fixed-rate Note/Bond auction: auction_date, term (e.g. "10-Year", the
    original term, so reopenings count), bid_to_cover (NaN while results are not in). TIPS and floating-rate notes are dropped."""
    rows = payload["data"]
    df = pd.DataFrame(rows, columns=["auction_date", "security_type", "original_security_term", "bid_to_cover_ratio", "inflation_index_security", "floating_rate"])
    df = df.replace("null", np.nan)
    df = df[(df["inflation_index_security"] != "Yes") & (df["floating_rate"] != "Yes") & df["security_type"].isin(["Note", "Bond"])]
    out = pd.DataFrame({"auction_date": pd.to_datetime(df["auction_date"]).dt.normalize(), "term": df["original_security_term"].astype(str),
                        "bid_to_cover": pd.to_numeric(df["bid_to_cover_ratio"], errors="coerce").astype(float)})
    out = out.sort_values(["auction_date", "term"]).drop_duplicates(["auction_date", "term"], keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError("no coupon auctions in the payload")
    return out


# ---- loading with a small cache ---------------------------------------------------------------------------------

def _cached(kind: str, symbol: str, url: str, build: Callable[[], pd.DataFrame], refresh: bool) -> pd.DataFrame:
    path = cache.cache_path("market_context", kind, symbol, "1d", None, None)
    record = cache.manifest(path)
    if not refresh and record and path.is_file():
        age_h = (time.time() - calendar.timegm(time.strptime(record["fetched_at"], "%Y-%m-%dT%H:%M:%SZ"))) / 3600.0
        if age_h < MAX_CACHE_HOURS:
            return cache.read(path)
    df = build()
    cache.write(path, df, {"source": url, "note": "market_context"})
    return df


def _guard(series: pd.Series, name: str, max_age_days: int, as_of: date | None) -> pd.Series:
    as_of = as_of or _today()
    last = series.index[-1].date()
    if (as_of - last).days > max_age_days:
        raise StaleSeriesError(name, last, as_of, max_age_days)
    return series[series.index.date <= as_of] if as_of < last else series


def _cboe(name: str, column: str | None, as_of: date | None, refresh: bool, max_age_days: int = 7) -> pd.Series:
    url = CBOE_HISTORY.format(name=name)
    df = _cached("cboe", name, url, lambda: parse_cboe_index(_get_text(url), name.lower(), column).to_frame(), refresh)
    return _guard(df.iloc[:, 0].rename(name.lower()), name.lower(), max_age_days, as_of)


def vvix(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Cboe VVIX close, from 2006-03-06."""
    return _cboe("VVIX", None, as_of, refresh)


def skew(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Cboe SKEW close, from 1990-01-02."""
    return _cboe("SKEW", None, as_of, refresh)


def vix9d(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Cboe 9-day VIX close, from 2011-01-04."""
    return _cboe("VIX9D", "CLOSE", as_of, refresh)


def equity_put_call(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Cboe equity put/call ratio. The public file ends on 2019-10-04, so this raises `StaleSeriesError` today."""
    df = _cached("cboe", "equitypc", CBOE_EQUITY_PC, lambda: parse_cboe_put_call(_get_text(CBOE_EQUITY_PC)).to_frame(), refresh)
    return _guard(df.iloc[:, 0].rename("equity_put_call"), "equity_put_call", 7, as_of)


def _auction_table(refresh: bool) -> pd.DataFrame:
    def build() -> pd.DataFrame:
        params = {"fields": "auction_date,security_type,original_security_term,bid_to_cover_ratio,inflation_index_security,floating_rate",
                  "filter": f"security_type:in:(Note,Bond),original_security_term:in:({','.join(AUCTION_TERMS)})",
                  "sort": "auction_date", "page[size]": 10000}
        rows, page, pages = [], 1, 1
        while page <= pages:
            payload = http.get_json(AUCTIONS_URL, params={**params, "page[number]": page})
            rows += payload["data"]
            pages, page = int(payload["meta"]["total-pages"]), page + 1
        return parse_auctions({"data": rows})
    return _cached("treasury", "coupon_auctions", AUCTIONS_URL, build, refresh)


def _bid_to_cover(term: str, as_of: date | None, refresh: bool, max_age_days: int = 45) -> pd.Series:
    table = _auction_table(refresh)
    rows = table[(table["term"] == term) & table["bid_to_cover"].notna()]
    s = _series(rows["auction_date"], rows["bid_to_cover"], f"bid_to_cover_{term[:-5].lower()}y")
    return _guard(s, s.name, max_age_days, as_of)


def bid_to_cover_10y(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Bid-to-cover of each 10-year note auction, indexed by auction date (results are public the same afternoon)."""
    return _bid_to_cover("10-Year", as_of, refresh)


def bid_to_cover_30y(as_of: date | None = None, refresh: bool = False) -> pd.Series:
    """Bid-to-cover of each 30-year bond auction, indexed by auction date."""
    return _bid_to_cover("30-Year", as_of, refresh)


# ---- point-in-time frames ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    fetch: Callable[..., pd.Series]
    carry_days: int


SERIES: dict[str, Spec] = {"vvix": Spec(vvix, 7), "skew": Spec(skew, 7), "vix9d": Spec(vix9d, 7),
                           "bid_to_cover_10y": Spec(bid_to_cover_10y, 45), "bid_to_cover_30y": Spec(bid_to_cover_30y, 45)}


def lag_to_index(series: pd.Series, index: pd.DatetimeIndex, carry_days: int) -> pd.Series:
    """The series as known at each bar of `index` (UTC): a value dated day D is usable from 00:00 UTC of D+1, carried forward for at most
    `carry_days` and NaN beyond (and before the first value). Never reads a value from a later date."""
    available = (series.index.normalize() + pd.Timedelta(days=1)).to_numpy()
    bars = index.tz_convert("UTC").tz_localize(None).to_numpy()
    position = np.searchsorted(available, bars, side="right") - 1
    valid = position >= 0
    picked = series.to_numpy(float)[np.maximum(position, 0)]
    age = bars - available[np.maximum(position, 0)]
    valid &= age <= np.timedelta64(carry_days, "D")
    return pd.Series(np.where(valid, picked, np.nan), index=index, name=series.name)


def frame(index: pd.DatetimeIndex, names: tuple[str, ...] | None = None, refresh: bool = False) -> pd.DataFrame:
    """The kept series on the bars of `index` (a UTC DatetimeIndex), each lagged one day (see the module docstring). A series that is stale or
    cannot be fetched is left out and named in `attrs["missing"]`."""
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("index must be a timezone-aware (UTC) DatetimeIndex")
    index = index.tz_convert("UTC")
    as_of = min(index.max().date(), _today()) if len(index) else _today()
    columns, missing = {}, []
    for name in (names or tuple(SERIES)):
        spec = SERIES[name]
        try:
            columns[name] = lag_to_index(spec.fetch(as_of=as_of, refresh=refresh), index, spec.carry_days)
        except Exception as exc:
            missing.append(f"{name}: {type(exc).__name__}: {exc}"[:200])
    out = pd.DataFrame(columns, index=index)
    out.attrs["missing"] = missing
    return out


def auction_flags(index: pd.DatetimeIndex, refresh: bool = False, daily: bool | None = None) -> pd.DataFrame:
    """auction_<term>_day (2y, 3y, 5y, 7y, 10y, 20y, 30y): 1.0 on the New York date of a nominal Treasury Note or Bond auction, else 0.0.
    Auctions are announced about a week ahead, so the flag is a schedule fact. NaN after the last auction date in the data (a missing
    0.0 would be false). Bars stamped exactly 00:00 UTC throughout are read as daily bars of that date."""
    table = _auction_table(refresh)
    dates = _new_york_dates(index, daily)
    covered = dates <= table["auction_date"].max()
    out = pd.DataFrame(index=index)
    for term in AUCTION_TERMS:
        days = pd.DatetimeIndex(table.loc[table["term"] == term, "auction_date"])
        out[f"auction_{term[:-5]}y_day"] = np.where(covered, dates.isin(days).astype(float), np.nan)
    return out
