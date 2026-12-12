"""Point-in-time short-sale data from FINRA (keyless): daily short-sale volume and twice-monthly short interest.

Files (generic `User-Agent: research-client`, nothing identifying, at most 3 requests a second, one worker):
  daily volume     https://cdn.finra.org/equity/regsho/daily/CNMSshvolYYYYMMDD.txt
                   `Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market`, one row per symbol per day (the
                   consolidated file; `Market` lists the reporting facilities, e.g. "B,Q,N"). Rows of one symbol and day
                   are summed anyway (older or split files may list facilities on separate rows). Verified present from
                   2018-08-01 (2018-07-31 and every earlier date tried answered 403), so nothing earlier is requested.
  short interest   https://cdn.finra.org/equity/otcmarket/biweekly/shrtYYYYMMDD.csv  (quoted in newer files)
                   columns accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|
                   currentShortPositionQuantity|previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|
                   daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate. Verified present
                   from the 2017-12-29 settlement (2017-12-15 and every earlier date tried answered 403).

Settlement dates: the 15th of each month and the last business day of each month, each moved back to the previous
NYSE business day when it is not one (2018-01-15 was a holiday: the file is shrt20180112). Every date this rule
produces from 2017-12-29 to the last one published was found (the run's `absent` list is in the cache manifests).

Which ticker on which day. A file lists a company under the ticker it had THAT day; the lab's symbol (FB@2015) names it
by a ticker of one year. `_ticker_history_2015` holds, for each of the 502 companies, rows (ticker, first day, last day)
(both inclusive, None = open) built from the FINRA files themselves; see its header. A symbol without a history is
unmapped and is NaN everywhere. Class shares are spelled BRK/B and BF/B in the daily files and BRKB and BFB in the
short-interest files; histories use the dotted form (BRK.B) and `daily_symbol`/`interest_symbol` convert it.

Rules (every value is usable only after it was public; when in doubt, later):
  Daily. The file for day D is published after the close, so its values are usable from the FIRST BAR STRICTLY AFTER D.
         `short_volume_ratio` = sum(ShortVolume) / sum(TotalVolume) over the rows of the symbol on D (NaN when the total
         is 0). `short_volume_ratio_20d` = mean of the company's last 20 daily ratios (at least 15 of them present, over
         the company's own series, so a ticker change does not break it), dated like the ratio. A value is not carried
         more than 5 calendar days past its file day (a delisted or halted symbol turns NaN).
  Interest. FINRA publishes a report on the 7th NYSE business day after its settlement date (its schedule: settlement
         2026-11-13 published 2026-11-24, 2026-11-30 published 2026-12-09, 2026-12-15 published 2026-12-24,
         2026-12-31 published 2027-01-12; all four are exactly 7 business days). The lab treats it as usable from the
         first bar STRICTLY AFTER that publication day (the 8th business day), whatever the hour it appeared, and keeps it
         for 40 calendar days (a company with no new report turns NaN). `short_interest` = shares short (current
         position), `short_days_to_cover` = FINRA's days-to-cover (NaN when FINRA prints its 999.99 sentinel or the
         average daily volume is 0), `short_interest_change` = shares minus the company's previous report's shares
         (NaN for the first report).

Cache: `data/cache/finra_short/`, a distilled table restricted to the tickers of `_ticker_history_2015`, one parquet per
month (daily) or year (interest) with a sidecar manifest holding `through` (the last file day or settlement date
fetched) and `absent` (days with no file). The download resumes at the last finished month; a second call makes no
request. Nothing after the last bar of `index` is requested.
"""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from dateutil.easter import easter

from mqlab import cache
from mqlab.http import Http, HttpError

USER_AGENT = "research-client"
ADAPTER = "finra_short"
DAILY_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt"
INTEREST_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
DAILY_START = pd.Timestamp("2018-08-01")
INTEREST_START = pd.Timestamp("2017-12-29")
PUBLICATION_LAG_BDAYS = 7           # FINRA publishes a short-interest report on the 7th business day after settlement
DAILY_WINDOW, DAILY_MIN_OBS = 20, 15
DAILY_STALE_DAYS = 5
INTEREST_STALE_DAYS = 40
KEYS = ("short_volume_ratio", "short_volume_ratio_20d", "short_interest", "short_days_to_cover", "short_interest_change")
DAILY_COLUMNS = ["date", "symbol", "short", "exempt", "total"]
INTEREST_COLUMNS = ["settle", "symbol", "shares", "previous", "avg_volume", "days_to_cover"]

_client: Http | None = None
STATS = {"requests": 0, "seconds": 0.0}


def _http() -> Http:
    global _client
    if _client is None:
        _client = Http(min_interval_s=0.34)     # at most 3 requests a second, one worker
        _client.session.headers["User-Agent"] = USER_AGENT
    return _client


def fetch_text(url: str) -> str | None:
    """The one network call (tests replace it). The text, or None when FINRA has no such file (403/404)."""
    t0 = time.monotonic()
    try:
        return _http().request("GET", url).text
    except HttpError as exc:
        if exc.status in (403, 404):
            return None
        raise
    finally:
        STATS["requests"] += 1
        STATS["seconds"] += time.monotonic() - t0


# ---- NYSE business days ----------------------------------------------------------------------------------------

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    day = 1 + (weekday - first.weekday()) % 7 + 7 * (n - 1)
    return date(year, month, day)


def _last_monday(year: int, month: int) -> date:
    last = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    return (last - pd.Timedelta(days=last.weekday())).date()


def _observed(d: date) -> date | None:
    wd = d.weekday()
    return d - pd.Timedelta(days=1) if wd == 5 else d + pd.Timedelta(days=1) if wd == 6 else d      # type: ignore[return-value]


def nyse_holidays(year: int) -> list[pd.Timestamp]:
    """Full-day NYSE closures of a year (weekday ones), including the two special closures of 2018-12-05 and 2025-01-09."""
    days: list[date | None] = [
        date(year, 1, 1) if date(year, 1, 1).weekday() != 5 else None,       # a Saturday New Year is not observed on the Friday
        _nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3), easter(year) - pd.Timedelta(days=2),   # type: ignore[operator]
        _last_monday(year, 5), _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 11, 3, 4),
        _observed(date(year, 7, 4)), _observed(date(year, 12, 25)),
    ]
    if date(year, 1, 1).weekday() == 6:
        days[0] = date(year, 1, 2)
    if year >= 2022:
        days.append(_observed(date(year, 6, 19)))
    out = [pd.Timestamp(d) for d in days if d is not None]
    out += [pd.Timestamp(s) for s in ("2018-12-05", "2025-01-09") if s.startswith(str(year))]
    return sorted(out)


_HOLIDAYS = [h for y in range(2015, 2032) for h in nyse_holidays(y)]
BDAY = pd.offsets.CustomBusinessDay(holidays=_HOLIDAYS)


def trading_days(start: Any, end: Any) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=BDAY)


def settlement_dates(start: Any, end: Any) -> list[pd.Timestamp]:
    """The 15th and the last business day of each month (each moved back to a business day), from `start` to `end`."""
    out = []
    for m in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M"):
        for d in (pd.Timestamp(m.year, m.month, 15), pd.Timestamp(m.year, m.month, 1) + pd.offsets.MonthEnd(0)):
            d = BDAY.rollback(d)
            if pd.Timestamp(start) <= d <= pd.Timestamp(end):
                out.append(d)
    return sorted(set(out))


def publication_date(settle: Any) -> pd.Timestamp:
    """FINRA's dissemination day: the 7th NYSE business day after the settlement date."""
    return pd.Timestamp(settle) + PUBLICATION_LAG_BDAYS * BDAY


# ---- ticker histories -------------------------------------------------------------------------------------------

def history() -> dict[str, tuple[tuple[str, str | None, str | None], ...]]:
    from mqlab.sources._ticker_history_2015 import TICKER_HISTORY
    return TICKER_HISTORY


def daily_symbol(ticker: str) -> str:
    return ticker.replace(".", "/")


def interest_symbol(ticker: str) -> str:
    return ticker.replace(".", "").replace("/", "")


def _keep(fmt: Callable[[str], str]) -> set[str]:
    return {fmt(t) for rows in history().values() for t, _, _ in rows}


def _intervals(symbol: str) -> tuple[tuple[str, str | None, str | None], ...]:
    return history().get(symbol.split(":", 1)[-1], ())


# ---- parsing ----------------------------------------------------------------------------------------------------

def _read(text: str) -> pd.DataFrame:
    from io import StringIO
    # quoting is switched off: a real issueName can hold a stray double quote ("EOF inside string"); fields are unquoted by hand
    df = pd.read_csv(StringIO(text), sep="|", dtype=str, keep_default_na=False, quoting=3)
    df.columns = [str(c).strip('"') for c in df.columns]
    return df.apply(lambda col: col.str.strip('"'))


def parse_daily(text: str, keep: set[str] | None = None) -> pd.DataFrame:
    """A daily file as DAILY_COLUMNS, one row per (date, symbol): the rows of a symbol on a day are summed."""
    raw = _read(text)
    if keep is not None:
        raw = raw[raw["Symbol"].isin(keep)]
    out = pd.DataFrame({"date": pd.to_datetime(raw["Date"], format="%Y%m%d", errors="coerce"), "symbol": raw["Symbol"],
                        "short": pd.to_numeric(raw["ShortVolume"], errors="coerce"),
                        "exempt": pd.to_numeric(raw["ShortExemptVolume"], errors="coerce"),
                        "total": pd.to_numeric(raw["TotalVolume"], errors="coerce")}).dropna(subset=["date"])
    out = out.groupby(["date", "symbol"], as_index=False).sum(min_count=1)
    return out[DAILY_COLUMNS]


def parse_interest(text: str, settle: pd.Timestamp, keep: set[str] | None = None) -> pd.DataFrame:
    """A short-interest file as INTEREST_COLUMNS, stamped with the settlement date asked for."""
    raw = _read(text)
    if keep is not None:
        raw = raw[raw["symbolCode"].isin(keep)]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame({"settle": settle, "symbol": raw["symbolCode"].to_numpy(), "shares": num("currentShortPositionQuantity").to_numpy(),
                        "previous": num("previousShortPositionQuantity").to_numpy(), "avg_volume": num("averageDailyVolumeQuantity").to_numpy(),
                        "days_to_cover": num("daysToCoverQuantity").to_numpy()})
    return out.groupby(["settle", "symbol"], as_index=False).sum(min_count=1)[INTEREST_COLUMNS]


# ---- cache: resumable download ----------------------------------------------------------------------------------

def _path(kind: str, period: str) -> Path:
    return cache.cache_path(ADAPTER, kind, period, "part", None, None)


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _sync(kind: str, dates: Sequence[pd.Timestamp], period: Callable[[pd.Timestamp], str], url: str,
          fetch_one: Callable[[pd.Timestamp, str], pd.DataFrame | None], sort_cols: list[str]) -> dict[str, int]:
    """Fetch what the cache lacks, one period (month or year) at a time; a period is written when it is done, so an
    interrupted run resumes at the first unfinished period. Returns counts for the run."""
    stats = {"fetched": 0, "absent": 0}
    periods: dict[str, list[pd.Timestamp]] = {}
    for d in dates:
        periods.setdefault(period(d), []).append(d)
    for key, days in periods.items():
        path = _path(kind, key)
        hit, rec = cache.read(path), cache.manifest(path)
        through = pd.Timestamp(rec["through"]) if hit is not None and rec and rec.get("through") else None
        absent = set(rec.get("absent", [])) if rec else set()
        todo = [d for d in days if through is None or d > through]
        if not todo:
            continue
        frames = [hit] if hit is not None else []
        found: list[pd.Timestamp] = []
        missed: list[pd.Timestamp] = []
        for d in todo:
            df = fetch_one(d, url.format(d=d.strftime("%Y%m%d")))
            if df is None:
                missed.append(d)
            else:
                found.append(d)
                frames.append(df)
        stats["fetched"] += len(found)
        if not found:
            continue
        last = max(found)
        absent |= {_iso(d) for d in missed if d < last}       # a trailing miss may just be unpublished: asked again next time
        stats["absent"] += len([d for d in missed if d < last])
        table = pd.concat(frames, ignore_index=True).drop_duplicates(sort_cols[:2], keep="last").sort_values(sort_cols).reset_index(drop=True)
        cache.write(path, table, {"adapter": ADAPTER, "kind": kind, "through": _iso(last), "absent": sorted(absent),
                                  "source": url.rsplit("/", 1)[0]})
    return stats


def _load(kind: str, columns: list[str]) -> pd.DataFrame:
    folder = _path(kind, "x").parent
    parts = [p for p in sorted(folder.glob("*.parquet"))] if folder.is_dir() else []
    frames = [pd.read_parquet(p) for p in parts]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def sync_daily(end: Any) -> dict[str, int]:
    """Download the daily files from 2018-08-01 to `end` (a trading day on or before it is the last)."""
    keep = _keep(daily_symbol)

    def one(d: pd.Timestamp, url: str) -> pd.DataFrame | None:
        text = fetch_text(url)
        return None if text is None else parse_daily(text, keep)
    return _sync("daily", list(trading_days(DAILY_START, end)), lambda d: d.strftime("%Y%m"), DAILY_URL, one, ["date", "symbol"])


def sync_interest(last_bar: Any) -> dict[str, int]:
    """Download the short-interest reports published before `last_bar` (see `publication_date`)."""
    keep = _keep(interest_symbol)
    last_bar = pd.Timestamp(last_bar)
    due = [s for s in settlement_dates(INTEREST_START, last_bar) if publication_date(s) < last_bar]

    def one(d: pd.Timestamp, url: str) -> pd.DataFrame | None:
        text = fetch_text(url)
        return None if text is None else parse_interest(text, d, keep)
    return _sync("interest", due, lambda d: str(d.year), INTEREST_URL, one, ["settle", "symbol"])


def cache_manifests(kind: str) -> list[dict[str, Any]]:
    folder = _path(kind, "x").parent
    return [m for p in sorted(folder.glob("*.parquet")) if (m := cache.manifest(p)) is not None] if folder.is_dir() else []


# ---- features ---------------------------------------------------------------------------------------------------

def _day_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def _company_rows(table: pd.DataFrame, groups: dict[str, pd.DataFrame], symbol: str, fmt: Callable[[str], str], date_col: str) -> pd.DataFrame | None:
    """The rows of `table` for one company: each ticker's rows inside that ticker's (first day, last day)."""
    parts = []
    for ticker, first, last in _intervals(symbol):
        g = groups.get(fmt(ticker))
        if g is None:
            continue
        keep = np.ones(len(g), dtype=bool)
        if first is not None:
            keep &= (g[date_col] >= pd.Timestamp(first)).to_numpy()
        if last is not None:
            keep &= (g[date_col] <= pd.Timestamp(last)).to_numpy()
        parts.append(g[keep])
    if not parts:
        return None
    out = pd.concat(parts).sort_values(date_col)
    return out if len(out) else None


def _asof(pos: np.ndarray, usable_from: np.ndarray, values: np.ndarray, days: np.ndarray, stale_days: int) -> np.ndarray:
    """At each bar, the latest event whose usable position is <= the bar, or NaN if it is older than `stale_days`
    calendar days (`usable_from` = the event's reference day, compared with the bar's day)."""
    n = len(days)
    out = np.full(n, np.nan)
    if len(pos) == 0:
        return out
    k = np.searchsorted(pos, np.arange(n), side="right") - 1
    ok = k >= 0
    kk = np.where(ok, k, 0)
    age = (days.values.astype("datetime64[D]") - usable_from[kk].astype("datetime64[D]")).astype(float)
    out[ok & (age <= stale_days)] = values[kk][ok & (age <= stale_days)]
    return out


def _daily_series(rows: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    total = rows["total"].to_numpy(float)
    ratio = np.where(total > 0, rows["short"].to_numpy(float) / np.where(total > 0, total, 1.0), np.nan)
    s = pd.Series(ratio, index=pd.DatetimeIndex(rows["date"]))
    avg = s.rolling(DAILY_WINDOW, min_periods=DAILY_MIN_OBS).mean().to_numpy()
    dates = pd.DatetimeIndex(rows["date"]).values
    pos = days.searchsorted(dates, side="right")            # first bar strictly after the file day
    inside = pos < len(days)
    return _place(pos, inside, dates, ratio, len(days), days), _place(pos, inside, dates, avg, len(days), days)


def _place(pos: np.ndarray, inside: np.ndarray, dates: np.ndarray, values: np.ndarray, n: int, days: pd.DatetimeIndex) -> np.ndarray:
    return _asof(pos[inside], dates[inside], values[inside], days, DAILY_STALE_DAYS)


def _interest_series(rows: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    settle = pd.DatetimeIndex(rows["settle"])
    pub = np.array([publication_date(s) for s in settle], dtype="datetime64[ns]")
    pos = days.searchsorted(pub, side="right")              # first bar strictly after the publication day
    shares = rows["shares"].to_numpy(float)
    change = np.concatenate([[np.nan], np.diff(shares)])
    dtc = rows["days_to_cover"].to_numpy(float)
    dtc = np.where((dtc >= 999.99) | (rows["avg_volume"].to_numpy(float) <= 0), np.nan, dtc)
    inside = pos < len(days)
    f = lambda v: _asof(pos[inside], pub[inside], v[inside], days, INTEREST_STALE_DAYS)  # noqa: E731
    return f(shares), f(dtc), f(change)


def short_activity(symbols: Sequence[str], index: pd.DatetimeIndex, offline: bool = False) -> dict[str, pd.DataFrame]:
    """{key: frame on `index`, one column per symbol} for KEYS (see the module docstring). NaN for a symbol without a
    ticker history, before the data starts, or where there is no value public yet. With `offline` nothing is
    downloaded (only what the cache holds is used)."""
    index = pd.DatetimeIndex(index)
    days = _day_index(index)
    if not offline and len(days):
        last_bar = min(days[-1], pd.Timestamp.today().normalize())
        sync_daily(last_bar - pd.Timedelta(days=1))
        sync_interest(last_bar)
    daily = _load("daily", DAILY_COLUMNS)
    interest = _load("interest", INTEREST_COLUMNS)
    daily_groups = {k: g.reset_index(drop=True) for k, g in daily.groupby("symbol")} if len(daily) else {}
    interest_groups = {k: g.reset_index(drop=True) for k, g in interest.groupby("symbol")} if len(interest) else {}
    n = len(days)
    cols: dict[str, dict[str, np.ndarray]] = {k: {} for k in KEYS}
    for symbol in symbols:
        nan = np.full(n, np.nan)
        d = _company_rows(daily, daily_groups, symbol, daily_symbol, "date") if n else None
        if d is not None:
            cols["short_volume_ratio"][symbol], cols["short_volume_ratio_20d"][symbol] = _daily_series(d, days)
        i = _company_rows(interest, interest_groups, symbol, interest_symbol, "settle") if n else None
        if i is not None:
            cols["short_interest"][symbol], cols["short_days_to_cover"][symbol], cols["short_interest_change"][symbol] = _interest_series(i, days)
        for k in KEYS:
            cols[k].setdefault(symbol, nan)
    return {k: pd.DataFrame(cols[k], index=index, columns=list(symbols)) for k in KEYS}


# ---- building a ticker history (used once to generate _ticker_history_2015) -------------------------------------

HANDOVER_BEFORE, HANDOVER_AFTER, HANDOVER_SHARE = 10, 5, 0.3


def find_handover(v_old: pd.Series, v_new: pd.Series) -> pd.Timestamp | None:
    """The first day a company's volume moves from ticker `v_old` to ticker `v_new` (daily total volume on one common
    daily index, 0 or NaN where the ticker is absent), or None. A candidate that merely appears is not enough: SEC lists
    preferred shares, second share classes and tickers that another company held before (META was an ETF from 2021-06,
    a year before Facebook took it). The handover day S needs, with pre = the median of the old ticker's volume over the
    10 days before: the old ticker's median over the 5 days from S at most 30 % of pre, the new ticker's at least 30 % of
    pre, and the new ticker's median over the 10 days before at most 30 % of pre (it was not already trading as big)."""
    a = v_old.fillna(0.0).astype(float)
    b = v_new.reindex(a.index).fillna(0.0).astype(float)
    n, w, k = len(a), HANDOVER_BEFORE, HANDOVER_AFTER
    av, bv = a.to_numpy(), b.to_numpy()
    for i in range(w, n):
        pre = float(np.median(av[i - w:i]))
        if pre <= 0:
            continue
        if (np.median(av[i:i + k]) <= HANDOVER_SHARE * pre and np.median(bv[i:i + k]) >= HANDOVER_SHARE * pre
                and np.median(bv[i - w:i]) <= HANDOVER_SHARE * pre):
            for j in range(i, min(i + 3, n)):                 # the median passes up to two days early: the day the volume really moves
                if bv[j] >= HANDOVER_SHARE * pre and av[j] <= HANDOVER_SHARE * pre:
                    return a.index[j]
    return None                                               # (the new ticker must take over within 2 days of the old one's collapse)


def derive_history(old: str, candidates: Sequence[str], volumes: dict[str, pd.Series],
                   stop: str | None = None) -> list[tuple[str, str | None, str | None]]:
    """Rows (ticker, first day, last day), both inclusive, for one company. It uses `old` until the day its volume is
    handed to a candidate ticker (`find_handover`; the earliest candidate wins, and the chain goes on from there for a
    second rename), and never an earlier ticker again. A candidate that never takes the volume over is ignored (not a
    rename). `volumes` maps a ticker to its daily total volume on one common index. `stop` (ENDED/CUT date) closes the
    last row; a switch after it is dropped."""
    chain: list[tuple[str, pd.Timestamp | None]] = [(old, None)]
    used = {old}
    while True:
        cur = chain[-1][0]
        if cur not in volumes:
            break
        found = []
        for c in candidates:
            if c in used or c not in volumes:
                continue
            day = find_handover(volumes[cur], volumes[c])
            if day is not None and (chain[-1][1] is None or day > chain[-1][1]):
                found.append((day, c))
        if not found:
            break
        day, c = min(found)
        chain.append((c, day))
        used.add(c)
    rows = []
    for i, (t, start) in enumerate(chain):
        if stop is not None and start is not None and _iso(start) > stop:
            break
        end = _iso(chain[i + 1][1] - pd.Timedelta(days=1)) if i + 1 < len(chain) else None
        if stop is not None and (end is None or end > stop):
            end = stop
        rows.append((t, None if start is None else _iso(start), end))
    return rows
