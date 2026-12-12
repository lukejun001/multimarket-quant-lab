"""CRSP daily stock bars: LICENSED data read from a local cache built by `python -m mqlab crsp build` from files in
data/cache/wrds/. The cache is never refreshed from the network, and CRSP data itself is never fetched live.

Two universes share this adapter (each needs its own cache file; see `mqlab.sources.crsp_cache`):
  * `sp500_1995`, a replication universe: the S&P 500 members on 1995-12-31 held fixed, dead companies included. Instrument
    ids are `crsp:<permno>`; a series runs from 1994 to the company's last trading day or 2025-12-31. Never live.
  * `sp500_pit`, a research universe: the index AS IT WAS. Every company that was a member between 1996 and 2025 has bars only
    inside its membership window (from its join, or from 1994 for the members of 1996-01-01, to the day it left), so it
    cannot be traded outside the index. For the members at the end of 2025 the series continues past 2025-12-31 with the
    lab's Alpaca bars (see below) and they alone can be quoted live. Instrument ids are `crsp:<permno + 1000000>`: the same
    permno is a different (shorter) series here than in `sp500_1995`, so it needs its own id, and the id stays all digits.

The permno is CRSP's permanent security number; no name or ticker is carried in an instrument. Without the cache files the
adapter reports itself unavailable and nothing else is affected.

Conventions (see `mqlab.sources.crsp_cache` for how a bar is made):
  * A daily bar is stamped 00:00 UTC of its trading date, like the other daily stock adapters.
  * `close` is a total-return index (splits, dividends and the delisting return included) scaled to the last raw price,
    so recent values look like real prices. `close_raw` is the price as traded; `volume_raw` the share volume (NASDAQ
    double counting removed) and `volume` is chosen so that `volume * close` is the true dollar volume.
  * A company that stops trading (or, in `sp500_pit`, leaves the index) has no bars after its last day; a position held then
    is paid out in cash at the last close by the engine. `history_end` names that day.
  * Bars are served from memory (one read of the cache per process), not through the per-symbol disk cache. The Alpaca tail of
    a stitched `sp500_pit` series is fetched through the alpaca adapter's own `history` (its disk cache and rate limit) and
    kept in memory per process.

The stitch (members at the end of 2025 only). The company is the one that had the ticker on 2025-12-31 (Alpaca's dated symbol
`TICKER@2025`). From 2026-01-01 on the series is Alpaca's bars, chained by return: its open/high/low/close are multiplied by
CRSP's close on 2025-12-31 divided by Alpaca's close the same day (the last day both have a bar if that one is missing), so the
level is continuous and the returns after the seam are Alpaca's total returns. `volume` is divided by the same factor so
that volume * close stays Alpaca's dollar volume; `close_raw` and `volume_raw` are Alpaca's. Guard: the median absolute
difference between the two vendors' close-to-close returns over the days of the last 16 calendar days up to the seam that
both have must be at most 0.5 %, else the symbol is taken for the wrong company or a bad adjustment and is NOT stitched (it
then stops at 2025-12-31, is not quotable and the manifest says why). The same holds if Alpaca is unavailable, the symbol
cannot be resolved or the request fails: CRSP only, the reason in the manifest, never an exception.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters._us_equity import us_stock_cost_model
from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.sources import crsp_cache
from mqlab.types import DataKind, Instrument, MarketType

SNAPSHOT_KEY = "sp500_1995"
PIT_KEY = crsp_cache.PIT_KEY
PIT_OFFSET = crsp_cache.PIT_OFFSET
SEAM_LOOKBACK_DAYS = 16                  # Alpaca is asked from this many calendar days before the seam, so the two vendors overlap
SEAM_MAX_MEDIAN_DIFF = 0.005             # the guard: median |Alpaca return - CRSP return| over the overlap
_LIMITS = ("Licensed CRSP data from a local cache, never live except for the tail of the point-in-time universe's members at the end of 2025 "
           "(Alpaca bars and quotes). Borrow and financing rates are today's assumptions applied to every year, and the SEC/TAF/CAT fees are today's "
           "schedule. Spreads are CLOSING quoted spreads, which overstate what is paid at other times of day, and CRSP has no closing quotes for some "
           "early NYSE days (the cross-section's recent median stands in); from 2026-01-01 the static Alpaca figure applies. No intraday data. CRSP data "
           "ends 2025-12-31. Point-in-time universe: a company has no bars outside its membership window, so a new member has no history before it "
           "joined; a company that left and came back is two instruments, with no bars in between; the index's membership after 2025-12-31 is frozen at the end-2025 list until the next CRSP release (a company "
           "bought in 2026 simply ends, a company added in 2026 is absent); a company that left the index while still trading is not a "
           "delisting, so its later returns are not earned (when its delisting row is the very next row after its last member day, that row is "
           "included and the company counts as delisted).")


class _Lazy:
    """A class attribute computed on first access, from the cache, so an empty dict appears where no cache exists."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        return self.fn()


def _replication_universes() -> dict[str, dict[str, Any]]:
    if not crsp_cache.available(SNAPSHOT_KEY):
        return {}
    try:
        meta = _load(SNAPSHOT_KEY).meta
    except Exception:
        return {}
    permnos = meta["permnos"]
    return {SNAPSHOT_KEY: {
        "instruments": [f"crsp:{p}" for p in permnos], "interval": "1d", "start": "1996-01-01", "end": "2026-01-01", "market_type": "equity",
        "description": f"the {len(permnos)} S&P 500 members on {meta['snapshot']}, fixed, with the companies since bought, merged, bankrupt or "
                       "delisted (their columns end early); CRSP daily total-return bars. For re-testing a rule on the years before Alpaca's history."}}


def _research_universes() -> dict[str, dict[str, Any]]:
    if not crsp_cache.available(PIT_KEY):
        return {}
    try:
        meta = _load(PIT_KEY).meta
    except Exception:
        return {}
    inst = meta["instruments"]
    at_end = [p for p in meta["permnos"] if inst[str(p)].get("ended") == "member_at_end"]
    rest = [p for p in meta["permnos"] if inst[str(p)].get("ended") != "member_at_end"]
    text = (f"the S&P 500 as it was at each date, 1996 to today: {len(meta['permnos'])} instruments (a company that left and came back is two), each with bars only while it was an index member "
            f"(a stock has no bars outside its membership window, so a new member has no history before it joined, and one that left stops there). "
            f"History is CRSP daily total-return bars through {meta['last_member_day']}; from 2026-01-01 the {len(at_end)} companies in the index at the end of "
            "2025 continue with Alpaca bars and live quotes, chained by return. Membership after 2025-12-31 is frozen at the end-2025 list until the "
            "next CRSP release. Bid/ask half-spreads are dated through 2025 (closing quotes), the static Alpaca figure after.")
    return {PIT_KEY: {
        "symbols": [str(p) for p in at_end + rest], "interval": "1d", "start": "1996-01-01", "market_type": "equity",
        "has_funding": False, "membership": "point_in_time", "live_instruments": len(at_end), "description": text, "note": text}}


@dataclass
class Stitch:
    """How the Alpaca tail of one end-of-2025 member was (or was not) chained to its CRSP bars."""
    status: str                              # stitched | rejected_seam | unresolved | not_applicable
    reason: str = ""
    alpaca_symbol: str = ""
    factor: float = float("nan")
    overlap_day: pd.Timestamp | None = None
    used_last_common_day: bool = False
    overlap_days: int = 0
    seam_diff: float = float("nan")          # median |Alpaca return - CRSP return| over the overlap
    tail: pd.DataFrame | None = field(default=None, repr=False)
    transient: bool = False                  # the attempt failed for a reason that may pass (network, no key): remembered in this process only
    tail_ended: bool = False                 # the tail stopped more than TAIL_ENDED_AFTER_DAYS before the day it was fetched: the company ended

    @property
    def ok(self) -> bool:
        return self.status == "stitched"

    def describe(self) -> dict[str, Any]:
        """What the manifest records. No ticker: an instrument carries none."""
        d: dict[str, Any] = {"status": self.status, "reason": self.reason}
        if self.status in ("stitched", "rejected_seam"):
            d.update(factor=float(self.factor), overlap_day=str(self.overlap_day.date()) if self.overlap_day is not None else None,
                     used_last_common_day=self.used_last_common_day, overlap_days=self.overlap_days, seam_median_abs_return_diff=float(self.seam_diff))
        if self.status == "stitched":
            d["tail_rows"] = int(len(self.tail)) if self.tail is not None else 0
        return d


_MEMO: dict[tuple[str, str], tuple[float, Any]] = {}


def _load(key: str) -> Any:
    """`crsp_cache.load`, asked at most once a second per data directory: it stats the files each time, and a panel of 1200
    instruments asks several thousand times."""
    stamp = (os.environ.get("MQLAB_DATA_DIR", ""), key)
    now = time.monotonic()
    hit = _MEMO.get(stamp)
    if hit and now - hit[0] < 1.0:
        return hit[1]
    loaded = crsp_cache.load(key)
    _MEMO[stamp] = (now, loaded)
    return loaded


_STATE: dict[str, Any] = {"key": None, "data": {}}
TAIL_ENDED_AFTER_DAYS = 10               # a tail whose last bar is this much older than the day it was fetched is a company that stopped trading


def _state_path() -> Any:
    from mqlab import paths
    return paths.data_dir() / "crsp" / "stitch_state.json"


def _state() -> dict[str, dict[str, Any]]:
    """data/crsp/stitch_state.json: {instrument id: the last stitch outcome}, read again only when the file changes. Ids and outcomes only."""
    path = _state_path()
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _STATE["key"] != key:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            _STATE.update(key=key, data=data if isinstance(data, dict) else {})
        except (OSError, ValueError):
            _STATE.update(key=key, data={})
    return _STATE["data"]


def _record_state(instrument_id: int, outcome: dict[str, Any]) -> None:
    path = _state_path()
    data = dict(_state())
    data[str(instrument_id)] = outcome
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    _STATE["key"] = None


def _alpaca() -> Any:
    """The lab's alpaca adapter (replaced in tests)."""
    from mqlab.adapters import base
    return base.get("alpaca")


def _utc(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@register
class Crsp(MarketAdapter):
    id = "crsp"
    name = "CRSP daily US stocks (S&P 500 members on 1995-12-31 and the index point in time, delisted companies included; licensed, local cache only)"
    market_types = (MarketType.EQUITY,)
    source_url = "https://wrds-www.wharton.upenn.edu/"
    access = "paid"
    env_keys = ()
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    fidelity = "bars"
    backtest_only = False       # a forward test needs only some quotable instruments: the end-2025 members of sp500_pit are; sp500_1995's are not
    limitations = {MarketType.EQUITY: _LIMITS}
    verify_spec = ()
    research_universes = _Lazy(_research_universes)       # sp500_pit, once its cache is built
    replication_universes = _Lazy(_replication_universes)

    def __init__(self) -> None:
        self._stitches: dict[int, dict[pd.Timestamp, Stitch]] = {}        # permno -> {tail end key: result}, this process only
        self._latest: dict[int, Stitch] = {}
        self._stitched_for = ""                                             # sha256 of the point-in-time bars file those were made against

    # ---- availability -------------------------------------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        if crsp_cache.available(SNAPSHOT_KEY) or crsp_cache.available(PIT_KEY):
            return True, ""
        return False, ("no CRSP bars cache (data/crsp/): needs the licensed raw WRDS files in data/cache/wrds/, then run  python -m mqlab crsp build")

    # ---- instruments --------------------------------------------------------------------------------------
    @staticmethod
    def _ref(symbol: str) -> tuple[int, str]:
        """(id, cache key) of a symbol: `10001` is a permno of the fixed snapshot, `1010001` (permno + 1000000 x spell number) the id of a
        membership spell of the point-in-time universe (the frames and metadata of that universe are keyed by this id)."""
        try:
            n = int(str(symbol))
        except ValueError:
            raise ValueError(f"crsp: a symbol is a permno such as '10001' (or permno + 1000000 for the point-in-time universe), not {symbol!r}") from None
        if n < 0:
            raise ValueError(f"crsp: a symbol is a permno such as '10001', not {symbol!r}")
        return (n, PIT_KEY) if n >= PIT_OFFSET else (n, SNAPSHOT_KEY)

    @classmethod
    def _permno(cls, symbol: str) -> int:
        return cls._ref(symbol)[0]

    def instrument(self, symbol: str) -> Instrument:
        ident, key = self._ref(symbol)
        symbol = str(int(str(symbol)))
        meta = {"permno": ident % PIT_OFFSET if key == PIT_KEY else ident, "adjusted": "total return index scaled to the last raw price", "licensed": True}
        if key == PIT_KEY:
            meta.update(universe=PIT_KEY, spell=ident // PIT_OFFSET)
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.EQUITY, name=symbol, base=symbol, quote="USD",
                          tick_size=0.01, lot_size=1.0, settlement="physical", meta=meta)

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """Every permno of the 1995-12-31 snapshot (empty without the cache). The point-in-time universe is listed by `research_universes`."""
        if not crsp_cache.available(SNAPSHOT_KEY):
            return []
        return [self.instrument(str(p)) for p in _load(SNAPSHOT_KEY).permnos]

    # ---- the stitch ---------------------------------------------------------------------------------------
    def _seam(self, loaded: Any) -> pd.Timestamp:
        return _utc(loaded.meta["last_member_day"])

    def _info(self, permno: int) -> dict[str, Any]:
        return _load(PIT_KEY).meta["instruments"][str(permno)]

    def _stitchable(self, permno: int) -> bool:
        return self._info(permno).get("ended") == "member_at_end"

    def _tail_end(self, end: pd.Timestamp | None) -> pd.Timestamp:
        """The end Alpaca is asked for (it is part of Alpaca's disk-cache key): the caller's own end when given, else the start of
        tomorrow (UTC), so a call with an open end fetches the tail again at most once a day and then reads Alpaca's disk cache."""
        return end if end is not None else pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)

    def _sync(self, loaded: Any) -> None:
        if self._stitched_for != loaded.sha256:                 # the bars file was rebuilt: nothing remembered about it still holds
            self._stitches.clear()
            self._latest.clear()
            self._stitched_for = loaded.sha256

    def _stitch(self, permno: int, end: pd.Timestamp | None = None, refresh: bool = False) -> Stitch:
        """The stitch of one end-of-2025 member, fetched once per (permno, end) per process (`refresh` fetches again)."""
        loaded = _load(PIT_KEY)
        self._sync(loaded)
        info = self._info(permno)
        if info.get("ended") != "member_at_end":
            return Stitch("not_applicable", "not a member of the index at the end of 2025: the series ends with its window")
        key = self._tail_end(end)
        slot = self._stitches.setdefault(permno, {})
        if not refresh and key in slot:
            self._latest[permno] = slot[key]
            return slot[key]
        result = self._build_stitch(permno, loaded, info, key, refresh)
        if not result.transient:                              # a passing failure is not written down: it must not make a company non-quotable for good
            tail_last = result.tail.index[-1] if result.tail is not None and len(result.tail) else None
            _record_state(permno, {"status": result.status, "reason": result.reason, "date": str(pd.Timestamp.now(tz="UTC").date()),
                                   "tail_last": str(tail_last.date()) if tail_last is not None else None, "tail_ended": bool(result.tail_ended)})
        slot[key] = result
        while len(slot) > 4:                                   # keep the few most recent ends
            slot.pop(next(iter(slot)))
        self._latest[permno] = result
        return result

    def _latest_stitch(self, permno: int) -> Stitch:
        """The newest stitch result of this process for the permno, resolving it (a fetch, normally from Alpaca's disk cache) if there is none."""
        self._sync(_load(PIT_KEY))
        return self._latest.get(permno) or self._stitch(permno)

    def _build_stitch(self, permno: int, loaded: Any, info: dict[str, Any], end: pd.Timestamp, refresh: bool) -> Stitch:
        ticker = info.get("ticker_end")
        if not ticker:
            return Stitch("unresolved", "no ticker on the last member day in the names table")
        symbol = f"{ticker}@{self._seam(loaded).year}"
        try:
            alpaca = _alpaca()
            ok, why = alpaca.available()
            if not ok:
                return Stitch("unresolved", f"alpaca unavailable: {why}"[:200], symbol, transient=True)
            seam = self._seam(loaded)
            bars = alpaca.history(symbol, "bars", seam - pd.Timedelta(days=SEAM_LOOKBACK_DAYS), end, "1d", refresh)
        except Exception as exc:                                # never raise for a missing tail: serve CRSP only and say why
            text = f"alpaca fetch failed: {type(exc).__name__}: {exc}".replace(symbol, "<symbol>")
            text = re.sub(r"\b" + re.escape(ticker) + r"\b", "<ticker>", text)[:200]
            # Only "Alpaca answered and the series is unusable" is written down: the lab's own bar check refusing what came back
            # (its message starts "bars:") or an HTTP 400/404/422 for the symbol. A connection error, a blocked network, a rate limit, a
            # server error, a missing key, or a non-JSON reply may pass: remembered in this process only.
            status = getattr(exc, "status", None)
            answered = (isinstance(exc, ValueError) and str(exc).startswith("bars:")) or (status in (400, 404, 422))
            return Stitch("unresolved", text, symbol, transient=not answered)
        if bars is None or bars.empty:
            return Stitch("unresolved", "alpaca returned no bars for the symbol", symbol)
        bars = bars[~bars.index.duplicated()].sort_index()
        crsp = loaded.frame(permno)
        lo = seam - pd.Timedelta(days=SEAM_LOOKBACK_DAYS)
        common = crsp.loc[lo:seam].index.intersection(bars.loc[lo:seam].index)
        if len(common) == 0:
            return Stitch("unresolved", "no day up to the seam on which both vendors have a bar", symbol)
        overlap = seam if seam in common else common.max()
        a_close, c_close = bars["close"], crsp["close"]
        factor = float(c_close[overlap] / a_close[overlap])
        if not (np.isfinite(factor) and factor > 0):
            return Stitch("unresolved", "the seam price ratio is not a positive number", symbol)
        diff = float((a_close[common].pct_change() - c_close[common].pct_change()).abs().iloc[1:].median()) if len(common) >= 2 else float("nan")
        base = dict(alpaca_symbol=symbol, factor=factor, overlap_day=overlap, used_last_common_day=bool(overlap != seam), overlap_days=int(len(common)), seam_diff=diff)
        if not np.isfinite(diff):
            return Stitch("unresolved", "fewer than two common days: the seam cannot be checked", **base)
        if diff > SEAM_MAX_MEDIAN_DIFF:
            return Stitch("rejected_seam", f"median absolute return difference {diff:.4f} over {len(common)} common days exceeds {SEAM_MAX_MEDIAN_DIFF}", **base)
        tail = bars[bars.index > seam]
        out = pd.DataFrame(index=tail.index.rename("ts"))
        for c in ("open", "high", "low", "close"):
            out[c] = tail[c].to_numpy(dtype=float) * factor
        out["volume"] = tail["volume"].to_numpy(dtype=float) / factor            # volume * close stays Alpaca's dollar volume
        out["close_raw"] = tail["close_raw"].to_numpy(dtype=float) if "close_raw" in tail.columns else np.nan
        out["volume_raw"] = tail["volume"].to_numpy(dtype=float)
        today = pd.Timestamp.now(tz="UTC").normalize()
        ended = (tail.index[-1] < today - pd.Timedelta(days=TAIL_ENDED_AFTER_DAYS)) if len(tail) else (seam < today - pd.Timedelta(days=TAIL_ENDED_AFTER_DAYS))
        return Stitch("stitched", "", tail=out[list(crsp_cache.BAR_COLUMNS)], tail_ended=bool(ended), **base)

    def stitch_report(self, symbols: list[str] | None = None, refresh: bool = False) -> dict[str, Any]:
        """Resolve the stitch of every end-of-2025 member (or the given symbols) and summarise it, no tickers: counts by outcome, the
        seam-difference distribution, how many used the last common day, the last bar of the stitched tails."""
        loaded = _load(PIT_KEY)
        permnos = [self._permno(s) for s in symbols] if symbols is not None else [p for p in loaded.permnos if self._info(p).get("ended") == "member_at_end"]
        results = [self._stitch(p, None, refresh) for p in permnos if self._stitchable(p)]
        diffs = np.array([r.seam_diff for r in results if r.status in ("stitched", "rejected_seam") and np.isfinite(r.seam_diff)])
        lasts = [r.tail.index[-1] for r in results if r.ok and r.tail is not None and len(r.tail)]
        reasons: dict[str, int] = {}
        for r in results:
            if r.status == "unresolved":
                reasons[r.reason.split(":")[0][:60]] = reasons.get(r.reason.split(":")[0][:60], 0) + 1
        return {"members": len(results), "stitched": sum(r.ok for r in results), "rejected_seam": sum(r.status == "rejected_seam" for r in results),
                "unresolved": sum(r.status == "unresolved" for r in results), "unresolved_reasons": reasons,
                "used_last_common_day": sum(r.used_last_common_day for r in results),
                "seam_diff_median": float(np.median(diffs)) if len(diffs) else None, "seam_diff_max": float(diffs.max()) if len(diffs) else None,
                "seam_diff_p95": float(np.percentile(diffs, 95)) if len(diffs) else None,
                "tail_last_bar_max": str(max(lasts).date()) if lasts else None, "tail_last_bar_min": str(min(lasts).date()) if lasts else None}

    # ---- quotes -------------------------------------------------------------------------------------------
    def _known(self, ident: int) -> dict[str, Any] | None:
        """What is already known about an instrument's stitch without any request: this process's own result (unless it was a passing
        failure), else the last outcome written to stitch_state.json, else None."""
        self._sync(_load(PIT_KEY))
        mem = self._latest.get(ident)
        if mem is not None and not mem.transient:
            last = mem.tail.index[-1] if mem.tail is not None and len(mem.tail) else None
            return {"status": mem.status, "tail_last": str(last.date()) if last is not None else None, "tail_ended": mem.tail_ended}
        return _state().get(str(ident))

    def _open_ticker(self, ident: int) -> str | None:
        """The ticker of an instrument whose spell is open at the end of 2025 (metadata only), else None."""
        info = self._info(ident)
        return info.get("ticker_end") if info.get("ended") == "member_at_end" else None

    def quotable(self, symbol: str) -> bool:
        """Decided from metadata and recorded outcomes ONLY, never by fetching (the research probe, the quote sample and every forward step
        ask for every instrument). True for a spell open at the end of 2025 with a 2025-12-31 ticker, while Alpaca is available and does not
        list the dated symbol as ended, unless the last recorded stitch of it failed or its tail ended (stitch_state.json). Before any
        record exists such a member is quotable."""
        ident, key = self._ref(symbol)
        if key != PIT_KEY or not crsp_cache.available(PIT_KEY):
            return False
        try:
            ticker = self._open_ticker(ident)
            if not ticker:
                return False
            alpaca = _alpaca()
            if not alpaca.available()[0]:
                return False
            known = self._known(ident)
            if known is not None and (known.get("status") != "stitched" or known.get("tail_ended")):
                return False
            return bool(alpaca.quotable(f"{ticker}@{self._seam(_load(PIT_KEY)).year}"))       # a lookup in alpaca's list of ended companies, no request
        except Exception:
            return False

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """Alpaca's quote for the dated symbol, multiplied by the stitch factor so it is on the stitched price level."""
        permno, key = self._ref(symbol)
        st = self._latest_stitch(permno) if key == PIT_KEY and self._stitchable(permno) else None
        if st is None or not st.ok:
            raise AdapterUnavailable(f"crsp: {symbol} has no live quote (only stitched members of the index at the end of 2025 do)")
        q = dict(_alpaca().live_quote(st.alpaca_symbol))
        return {**q, "bid": float(q["bid"]) * st.factor, "ask": float(q["ask"]) * st.factor, "stitch_factor": st.factor}

    def history_end(self, symbol: str) -> pd.Timestamp | None:
        """The last bar of a series that stops before the data does (bought, merged, bankrupt, delisted, or in `sp500_pit` out of the
        index), else None. A position held on that bar is paid out in cash at its close. Never fetches: for a spell open at the end of
        2025 it uses Alpaca's own list of cut companies, then this process's or the recorded stitch (no tail: the series ends with
        CRSP; a tail that ended long before it was fetched ends on its last bar)."""
        ident, key = self._ref(symbol)
        loaded = _load(key)
        last = loaded.frame(ident).index[-1]
        if key == SNAPSHOT_KEY:
            return last if last < loaded.data_last else None
        ticker = self._open_ticker(ident)
        if not ticker:
            return last
        known = self._known(ident)
        if known is not None and known.get("status") != "stitched":
            return last
        try:
            ended = _alpaca().history_end(f"{ticker}@{self._seam(loaded).year}")
        except Exception:
            ended = None
        if ended is None and known is not None and known.get("tail_ended") and known.get("tail_last"):
            ended = _utc(known["tail_last"])
        return ended

    # ---- data ---------------------------------------------------------------------------------------------
    def _serve(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None, refresh: bool) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        permno, key = self._ref(symbol)
        loaded = _load(key)
        frame = loaded.frame(permno)
        index = frame.index
        lo = 0 if start is None else int(index.searchsorted(start.normalize(), side="left"))
        hi = len(index) if end is None else int(index.searchsorted(end, side="left"))
        out = frame.iloc[lo:hi].copy()
        if key != PIT_KEY or not self._stitchable(permno):
            return out, None
        seam = self._seam(loaded)
        if end is not None and end <= seam + pd.Timedelta(days=1):
            return out, None                                   # the request stays inside the CRSP years: no tail, no Alpaca call
        st = self._stitch(permno, end, refresh)
        if st.ok and st.tail is not None and len(st.tail):
            tail = st.tail
            a = 0 if start is None else int(tail.index.searchsorted(start.normalize(), side="left"))
            b = len(tail) if end is None else int(tail.index.searchsorted(end, side="left"))
            if b > a:
                tail = tail.iloc[a:b]
                stamps = np.concatenate([out.index.as_unit("ns").asi8, tail.index.as_unit("ns").asi8])        # cheaper than pd.concat over 500 series
                out = pd.DataFrame(np.concatenate([out.to_numpy(dtype="float64"), tail.to_numpy(dtype="float64")]), columns=list(out.columns),
                                   index=pd.DatetimeIndex(pd.to_datetime(stamps, unit="ns", utc=True), name="ts"))
        return out, st.describe()

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval != "1d":
            raise ValueError("crsp adapter serves daily bars")
        self.require()
        return self._serve(symbol, None if start is None else _utc(start), None if end is None else _utc(end), False)[0]

    def history(self, symbol: str, kind: DataKind | str = DataKind.BARS, start: Any = None, end: Any = None,
                interval: str = "1d", refresh: bool = False) -> pd.DataFrame:
        """Bars from memory. No per-symbol file is written or hashed: the manifest's sha256 binds the symbol and range to the
        hash of the whole bars file (recorded when it was built) and, for a stitched series, of its Alpaca tail."""
        kind = DataKind(kind)
        if kind not in self.kinds:
            raise ValueError(f"{self.id} does not provide {kind.value}; it provides {[k.value for k in self.kinds]}")
        if interval != "1d":
            raise ValueError("crsp adapter serves daily bars")
        self.require()
        start_ts = None if start is None else _utc(start)
        end_ts = None if end is None else _utc(end)
        permno, key = self._ref(symbol)
        df, stitch = self._serve(symbol, start_ts, end_ts, refresh)
        loaded = _load(key)
        stamp = f"{loaded.sha256}:{permno}:{start_ts}:{end_ts}:{len(df)}" if key == SNAPSHOT_KEY else f"{loaded.sha256}:{key}:{permno}:{start_ts}:{end_ts}:{len(df)}"
        source = "local CRSP cache (licensed)"
        if stitch and stitch["status"] == "stitched" and stitch.get("tail_rows"):
            stamp += ":" + hashlib.sha256(df["close"].to_numpy(dtype="float64").tobytes()).hexdigest()
            source += " + Alpaca bars from 2026-01-01, chained by return"
        df.attrs["manifest"] = {
            "adapter": self.id, "symbol": str(symbol), "kind": kind.value, "interval": interval, "start": str(start_ts), "end": str(end_ts),
            "source": source, "rows": int(len(df)), "columns": [str(c) for c in df.columns],
            "first_ts": df.index[0].isoformat() if len(df) else None, "last_ts": df.index[-1].isoformat() if len(df) else None,
            "sha256": hashlib.sha256(stamp.encode()).hexdigest(), "bars_file_sha256": loaded.sha256, "cache": "memory"}
        if key == PIT_KEY:
            df.attrs["manifest"]["universe"] = PIT_KEY
            df.attrs["manifest"]["ended"] = self._info(permno).get("ended")
            if stitch is not None:
                df.attrs["manifest"]["stitch"] = stitch
        return df

    def half_spreads(self, symbols: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
        """Each bar's half-spread in basis points (backward-looking, from closing quotes) on `index`, one column per symbol as
        given; NaN where the instrument has no bar and after 2025 (a stitched tail has no quotes: the engine then uses the static
        figure of the cost model). A finite value replaces the cost model's static half-spread for that bar."""
        out = np.full((len(index), len(symbols)), np.nan)
        for j, symbol in enumerate(symbols):
            permno, key = self._ref(symbol)
            loaded = _load(key)
            own = loaded.frame(permno).index
            where = index.get_indexer(own)
            ok = where >= 0
            out[where[ok], j] = loaded.spreads[permno][ok]
        return pd.DataFrame(out, index=index, columns=list(symbols))

    # ---- costs --------------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument | str) -> CostModel:
        symbol = instrument if isinstance(instrument, str) else instrument.symbol
        permno, key = self._ref(symbol)
        model = us_stock_cost_model(False)
        loaded = _load(key)
        own = loaded.median_half_spread(permno)
        static = own if np.isfinite(own) else loaded.overall_median_half_spread()
        notes = ("Half-spread: on each bar the engine uses that day's closing quoted half-spread (a backward 21-observation median, see "
                 "`half_spreads`); this static value, the median over the company's whole history, applies only where that is missing. "
                 "Closing quotes overstate what is paid at other times of day and CRSP has no closing quotes for some early NYSE days. "
                 "Slippage of 0.5 bp beyond the quote is an assumption. Borrow and financing rates are today's assumptions applied to every "
                 "year; the fees are today's schedule. ")
        slippage = 0.5
        ticker = self._open_ticker(permno) if key == PIT_KEY else None
        if ticker:                                      # a spell open at the end of 2025 that is (as far as recorded) stitched; asking alpaca's model is a lookup
            known = self._known(permno)
            if known is None or known.get("status") == "stitched":
                try:
                    a = _alpaca()
                    am = a.cost_model(a.instrument(f"{ticker}@{self._seam(loaded).year}"))
                    static, slippage = float(am.half_spread_bps), float(am.slippage_bps)
                    notes = ("Half-spread: through 2025 each bar uses that day's closing quoted half-spread (see `half_spreads`); from 2026-01-01 and "
                             "wherever that is missing, the static figure is the alpaca adapter's cost model for the company's dated symbol, so live trading "
                             "costs match the other stock universe. The rest is the broker's model. ")
                except Exception:
                    pass
        return model.with_(half_spread_bps=float(static), slippage_bps=slippage, notes=notes + model.notes)
