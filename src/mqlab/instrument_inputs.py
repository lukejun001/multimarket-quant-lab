"""Per-instrument inputs for generated signals, from the point-in-time sources in `mqlab/sources`. `Lab.signal_features`
adds them to `features` when, and only when, the instruments have them.

Groups (a universe names the groups its instruments have in its "inputs" field: `groups`):
  earnings_day       `earnings_day`: 1.0 on the first daily bar that can react to an earnings release (8-K item 2.02),
                     else 0.0 (`sec_edgar.earnings_days`). Dated Alpaca stock symbols of the 2015 S&P 500 that are in
                     the CIK map, daily bars only.
  sec_fundamentals   `sec_<field>` for each field of `sec_edgar.FIELDS`, `sec_<flow>_period_days` for the flow fields
                     and `sec_days_since_filing` (`sec_edgar.fundamentals`): usable from the trading day after the
                     filing date. The same symbols.
  cot_positioning    `cot_<field>` for each field of `cftc_cot.FIELDS` (`cftc_cot.positioning`), lagged to after the
                     Friday release. The futures and currency pairs in `cftc_cot.CONTRACTS`.
  insider_transactions  `insider_...` (`sec_insiders.FRAMES`): open-market purchases and sales by officers and directors
                     (SEC Form 4), trailing 90 and 30 days, usable from the trading day after the filing date
                     (`sec_insiders.insider_activity`). The same symbols as the SEC groups, daily bars only. NaN before
                     2016-01 (the 90-day window needs filings from 2015q4), and after the last published quarter.
  short_activity     `short_...` (`finra_short.KEYS`): FINRA daily short-sale volume ratio (from 2018-08, usable the next
                     trading day) and twice-monthly short interest and days to cover (usable after publication)
                     (`finra_short.short_activity`). The dated Alpaca stock symbols with a ticker history, daily bars only.

Shape. Every input is one DataFrame on the price index, one column per instrument of the panel in the panel's order
(NaN for an instrument the source does not cover), under a flat key. The sandbox receives a flat dict of frames and
cuts each at the same row as the prices for the look-ahead check, so nothing nested would survive.

Freshness. SEC data is cached per company and never refreshed by a backtest (reproducibility). Filings made after a
cache was fetched are unknown, so the values on bars from the fetch day on are NaN rather than a false 0 or an old
figure. A forward (paper) step (`refresh=True`) first re-fetches the companies whose cache is older than
`SEC_MAX_AGE_HOURS`, so the newest bar is covered.

Insiders and short sales. A backtest never downloads them (the caches are filled by hand and reused); a forward step
tries to bring them up to date: the insider tables older than `INSIDER_MAX_AGE_HOURS` (SEC publishes quarterly) and the
FINRA files up to the last bar. A missing SEC_CONTACT_EMAIL or a network failure is named in `missing`, and the cached
files are used.

A source that fails is left out and named in the returned `missing` list; it never fails a backtest.
"""
from __future__ import annotations

import calendar
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

GROUPS = ("earnings_day", "sec_fundamentals", "cot_positioning", "insider_transactions", "short_activity")
#: A forward step re-downloads the SEC insider data sets when a company's table is older than this (the sets are quarterly).
INSIDER_MAX_AGE_HOURS = 24.0 * 30
#: A forward step re-fetches a company's SEC files once they are older than this.
SEC_MAX_AGE_HOURS = 20.0
#: A refresh that fails this many times in a row stops (the service is down): the cached files are used, the newest bars stay NaN.
MAX_FAILURES_IN_A_ROW = 5


def _sec():
    from mqlab.sources import sec_edgar
    return sec_edgar


def _cot():
    from mqlab.sources import cftc_cot
    return cftc_cot


def sec_keys() -> list[str]:
    se = _sec()
    return ([f"sec_{f}" for f in se.FIELDS] + [f"sec_{f}_period_days" for f in se.FIELDS if f in se.FLOW_FIELDS]
            + ["sec_days_since_filing"])


def cot_keys() -> list[str]:
    return [f"cot_{f}" for f in _cot().FIELDS]


def _insiders():
    from mqlab.sources import sec_insiders
    return sec_insiders


def _short():
    from mqlab.sources import finra_short
    return finra_short


def insider_keys() -> list[str]:
    return list(_insiders().FRAMES)


def short_keys() -> list[str]:
    return list(_short().KEYS)


def keys(group: str) -> list[str]:
    """The feature keys of one group."""
    return {"earnings_day": lambda: ["earnings_day"], "sec_fundamentals": sec_keys, "cot_positioning": cot_keys,
            "insider_transactions": insider_keys, "short_activity": short_keys}[group]()


def short_symbols(instruments: Sequence[str], interval: str = "1d") -> list[str]:
    """The dated Alpaca stock symbols with a FINRA ticker history, on daily bars."""
    if interval != "1d":
        return []
    hist = _short().history()
    return [i for i in instruments if str(i).startswith("alpaca:") and "@" in str(i) and hist.get(str(i).split(":", 1)[1])]


def sec_symbols(instruments: Sequence[str], interval: str = "1d") -> list[str]:
    """The instruments with SEC data: dated Alpaca symbols (`alpaca:FB@2015`) in the CIK map, on daily bars. On intraday
    bars a release day would mark the session's first bar although the release may come later that day, so none."""
    if interval != "1d":
        return []
    ciks = _sec()._cik_map()
    return [i for i in instruments if str(i).startswith("alpaca:") and "@" in str(i) and str(i).split(":", 1)[1] in ciks]


def cot_instruments(instruments: Sequence[str]) -> list[str]:
    return [i for i in instruments if i in _cot().CONTRACTS]


def groups(instruments: Sequence[str], interval: str | None = "1d") -> list[str]:
    """The input groups these instruments have (empty for most universes)."""
    out = []
    if sec_symbols(instruments, interval or "1d"):
        out += ["earnings_day", "sec_fundamentals", "insider_transactions"]
    if cot_instruments(instruments):
        out.append("cot_positioning")
    if short_symbols(instruments, interval or "1d"):
        out.append("short_activity")
    return out


# ---- building ------------------------------------------------------------------------------------------------------
def _widen(frame: pd.DataFrame, instruments: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    """The frame on `index` with one column per instrument, NaN for those it lacks."""
    values = frame.reindex(columns=instruments).to_numpy(dtype=float)
    return pd.DataFrame(values, index=index, columns=instruments)


def _fetched_day(kind: str, symbol: str) -> pd.Timestamp | None:
    """The UTC day the oldest of the symbol's SEC cache files was fetched, or None when one is missing."""
    se = _sec()
    days = []
    for cik in se._resolve(symbol, se._cik_map()):
        record = se.cache_manifest(kind, cik)
        if not record or not record.get("fetched_at"):
            return None
        days.append(pd.Timestamp(record["fetched_at"]).tz_convert("UTC").tz_localize(None).normalize())
    return min(days) if days else None


def _fetch_days(kind: str, symbols: list[str]) -> np.ndarray:
    """Per symbol, the day its cache was fetched (far future when unknown: `earnings_days` then reads NaN anyway)."""
    return np.array([(_fetched_day(kind, s) or pd.Timestamp.max).to_datetime64() for s in symbols], dtype="datetime64[ns]")


def _mask_after_fetch(frame: pd.DataFrame, cut: np.ndarray, symbols: list[str], include_fetch_day: bool) -> pd.DataFrame:
    """NaN on the bars a symbol's cache cannot speak for: from its fetch day on (`include_fetch_day`, earnings: a
    release before the open of that day may have come after the fetch) or after it (fundamentals: usable the day after
    filing, so filings up to the day before the fetch are all in). `cut`: `_fetch_days` of the symbols."""
    days = frame.index.tz_convert("UTC").tz_localize(None).normalize() if frame.index.tz is not None else frame.index.normalize()
    day_values = days.to_numpy(dtype="datetime64[ns]")[:, None]
    unknown = (day_values >= cut[None, :]) if include_fetch_day else (day_values > cut[None, :])
    if not unknown.any():
        return frame
    values = frame[symbols].to_numpy(dtype=float, copy=True)
    values[unknown] = np.nan
    return pd.DataFrame(values, index=frame.index, columns=symbols)


def _age_hours(record: dict[str, Any] | None) -> float:
    if not record or not record.get("fetched_at"):
        return float("inf")
    return (time.time() - calendar.timegm(time.strptime(record["fetched_at"], "%Y-%m-%dT%H:%M:%SZ"))) / 3600.0


def refresh_sec(symbols: Sequence[str], max_age_hours: float = SEC_MAX_AGE_HOURS) -> list[str]:
    """Re-fetch the SEC files of the symbols' companies that are older than `max_age_hours`. Returns problems, if any."""
    se = _sec()
    ciks = se._cik_map()
    failed, in_a_row, problems = 0, 0, []
    for symbol in symbols:
        for cik in se._resolve(symbol, ciks):
            for kind, load in (("filings", se.filings), ("facts", se.facts)):
                if _age_hours(se.cache_manifest(kind, cik)) < max_age_hours:
                    continue
                try:
                    load(cik, refresh=True)
                    in_a_row = 0
                except Exception as exc:
                    failed, in_a_row = failed + 1, in_a_row + 1
                    if in_a_row >= MAX_FAILURES_IN_A_ROW:
                        return problems + [f"sec_edgar refresh stopped after {MAX_FAILURES_IN_A_ROW} failures in a row "
                                           f"({type(exc).__name__}: {exc}"[:160] + "); cached files used, the newest bars are NaN"]
    if failed:
        problems.append(f"sec_edgar refresh: {failed} files could not be fetched; cached files used, the newest bars are NaN")
    return problems


def refresh_insiders(symbols: Sequence[str], max_age_hours: float = INSIDER_MAX_AGE_HOURS) -> list[str]:
    """Re-download the insider data sets when a company's table is missing or older than `max_age_hours`. Never raises:
    returns the problem, if any (no contact address configured, SEC unreachable), and the cached tables are used."""
    try:
        si, se = _insiders(), _sec()
        ciks = se._cik_map()
        due = {c for s in symbols for c in se._resolve(s, ciks)
               if si.transactions(c) is None or _age_hours(si.cache_manifest(c)) >= max_age_hours}
        if due:
            si.ensure(due, refresh=True)
    except Exception as exc:
        return [f"insider_transactions refresh: {type(exc).__name__}: {exc}"[:160] + "; cached tables used, the newest bars are NaN"]
    return []


def build(instruments: Sequence[str], index: pd.DatetimeIndex, interval: str, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """({key: frame}, missing): every per-instrument input these instruments have, on `index`. A source that fails is
    left out and named in `missing`. No SEC file is read for a panel without a mapped symbol."""
    instruments = list(instruments)
    out: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    sec = sec_symbols(instruments, interval)
    if sec:
        se = _sec()
        if refresh:
            missing += refresh_sec(sec)
        try:
            flags = se.earnings_days(sec, index)
            out["earnings_day"] = _widen(_mask_after_fetch(flags, _fetch_days("filings", sec), sec, include_fetch_day=True), instruments, index)
        except Exception as exc:
            missing.append(f"earnings_day: {type(exc).__name__}: {exc}"[:160])
        try:
            funds = se.fundamentals(sec, index)
            names = {**{f: f"sec_{f}" for f in se.FIELDS}, **{f"{f}__period_days": f"sec_{f}_period_days" for f in se.FIELDS if f in se.FLOW_FIELDS},
                     "days_since_filing": "sec_days_since_filing"}
            cut = _fetch_days("facts", sec)
            for source_key, key in names.items():
                out[key] = _widen(_mask_after_fetch(funds[source_key], cut, sec, include_fetch_day=False), instruments, index)
        except Exception as exc:
            missing.append(f"sec_fundamentals: {type(exc).__name__}: {exc}"[:160])
        if refresh:
            missing += refresh_insiders(sec)
        try:
            for key, frame in _insiders().insider_activity(sec, index, offline=True).items():
                out[key] = _widen(frame, instruments, index)
        except Exception as exc:
            missing.append(f"insider_transactions: {type(exc).__name__}: {exc}"[:160])
    shorts = short_symbols(instruments, interval)
    if shorts:
        frames = None
        if refresh:                                 # bring the FINRA files up to the last bar; on failure the cached ones serve
            try:
                frames = _short().short_activity(shorts, index)
            except Exception as exc:
                missing.append(f"short_activity refresh: {type(exc).__name__}: {exc}"[:160] + "; cached files used, the newest bars are NaN")
        try:
            frames = frames if frames is not None else _short().short_activity(shorts, index, offline=True)
            for key, frame in frames.items():
                out[key] = _widen(frame, instruments, index)
        except Exception as exc:
            missing.append(f"short_activity: {type(exc).__name__}: {exc}"[:160])
    cot =cot_instruments(instruments)
    if cot:
        try:
            frames = _cot().positioning(cot, index, refresh=refresh)
            for field, frame in frames.items():
                out[f"cot_{field}"] = _widen(frame, instruments, index)
        except Exception as exc:
            missing.append(f"cot_positioning: {type(exc).__name__}: {exc}"[:160])
    return out, missing
