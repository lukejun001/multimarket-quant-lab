"""CRSP stock universe, held fixed: the S&P 500 members on one date (default 1995-12-31), daily bars, dead companies included.

LICENSED DATA. The raw files live in `data/cache/wrds/` and everything this module derives lives in `data/crsp/`; `data/`
is git-ignored and nothing from CRSP (permno lists, names, tickers, prices) may be written anywhere else. This module
never connects to WRDS except through `pull()`, which the CLI refuses to run without `--yes-connect` (a connection can
send a two-factor prompt to the account owner's phone).

Files
  data/cache/wrds/sp500_{members,names,delists,daily}.parquet, ff_factors_daily.parquet   raw, from `pull()`
  data/crsp/bars_sp500_<year>.parquet     one row group per permno, sorted by permno then date
  data/crsp/members_sp500_<year>.json     the permno list, each one's first/last bar, whether it has a delisting row, the build summary
  data/crsp/bars_sp500_pit.parquet        the point-in-time universe (`build_pit`): every permno with bars ONLY while it was in the index
  data/crsp/members_sp500_pit.json        its permnos with first/last bar, how the window ended (member_at_end, left_index, delisted), tickers at the end
  data/crsp/aliases.json                  {permno: ticker} for permnos that are the same company as an `alpaca:<TICKER>@2015` symbol
                                          (extended by the point-in-time build: else the ticker on 2025-12-31, and the same under permno + PIT_OFFSET)

How a bar is made (see `build`)
  close   a total-return index: cumprod(1 + dlyret), scaled so that the bar of the LAST VALID RAW PRICE closes at that price.
          (When the last row has a price, that is the last bar. A delisted company's last row usually has no price, so the
          anchor is its last traded bar; the delisting-day return is then compounded on top of it.) A row with no return
          has no bar; the next return spans the gap, as CRSP computes it. Returns are clipped at -0.9999.
  open/high/low   raw values times close / |dlyprc|, the close where missing, then clamped around open and close.
  close_raw, volume_raw   |dlyprc| (NaN when absent) and share volume with the Gao-Ritter (2010) NASDAQ correction.
  volume  volume_raw * close_raw / close, so that volume * close is the real dollar volume the engine's liquidity cap uses.
  half_spread_bps   the closing quote's half-spread, a backward-looking 21-observation median, forward-filled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mqlab import paths

START = "1990-01-01"
MEMBERS = "select distinct permno from crsp.dsp500list_v2 where mbrenddt >= '1990-01-01'"
#: The exact queries behind the raw files (one WRDS connection serves all five). name -> sql; the file is `<name>.parquet`.
PULL_JOBS: dict[str, str] = {
    "sp500_members": "select permno, indno, mbrstartdt, mbrenddt, mbrflg, indfam from crsp.dsp500list_v2 order by permno, mbrstartdt",
    "sp500_names": ("select permno, permco, namedt, nameenddt, securitybegdt, securityenddt, cusip, ticker, issuernm, primaryexch, sharetype, "
                    f"securitytype, securitysubtype, siccd from crsp.stocknames_v2 where permno in ({MEMBERS}) order by permno, namedt"),
    "sp500_delists": ("select permno, delistingdt, deldtprc, delactiontype, delstatustype, delreasontype, delpaymenttype, delpermno, delret, "
                      f"delretmisstype from crsp.stkdelists where permno in ({MEMBERS}) order by permno, delistingdt"),
    "ff_factors_daily": "select date, mktrf, smb, hml, rf, umd from ff.factors_daily order by date",
    "sp500_daily": ("select permno, dlycaldt, dlyprc, dlyprcflg, dlyopen, dlyhigh, dlylow, dlyclose, dlyvol, dlyret, dlyretx, dlybid, dlyask, "
                    "dlycap, shrout, dlycumfacpr, dlycumfacshr, dlydelflg, ticker, primaryexch from crsp.dsf_v2 "
                    f"where dlycaldt >= '{START}' and permno in ({MEMBERS}) order by permno, dlycaldt"),
}

DEFAULT_SNAPSHOT = "1995-12-31"
DEFAULT_FIRST_BAR = "1994-01-01"
ALIAS_DATE = "2015-12-31"
PIT_KEY = "sp500_pit"
PIT_FIRST_MEMBER_DAY = "1996-01-01"
PIT_LAST_MEMBER_DAY = "2025-12-31"
#: A point-in-time instrument is `crsp:<permno + PIT_OFFSET x spell number>`: a membership spell is its own series (it stops when
#: the company leaves the index, and a company that comes back is a new instrument), so it needs its own id; adding to the number
#: keeps the id all digits, which the ledger's redaction of licensed ids (`crsp:\d+`) relies on.
PIT_OFFSET = 1_000_000
DELIST_FOR_CAUSE_RETURN = -0.30        # Shumway (1997): the average return of a performance-related delisting with no reported return
RET_FLOOR = -0.9999                    # a price never reaches zero
SPREAD_WINDOW = 21
SPREAD_CLIP = (0.5, 500.0)
#: Delisting codes (counts over the 668 delistings of the first real build, 6 of which lacked a return):
#:   delactiontype MER 574 (merger) · GDR 82 (dropped by the exchange) · GEX 11 (exchange of shares) · GLI 1 (liquidation)
#:   delstatustype FPAY 585 (fully paid) · VCL 82 (voluntary/for cause, always with GDR) · NFP 1 (no final payment)
#:   the 6 without a return: 5 GDR/VCL (3 bankruptcy BKPY, 2 failure to meet financial requirements FING) and 1 GLI/NFP
#: A delisting is "for cause" (dropped, liquidated, bankrupt) when the action is GDR or GLI, or the status is VCL or NFP.
#: A merger or share exchange paid in full (MER, GEX with FPAY) is not.
FOR_CAUSE_ACTIONS = frozenset({"GDR", "GLI"})
FOR_CAUSE_STATUSES = frozenset({"VCL", "NFP"})

BAR_COLUMNS = ("open", "high", "low", "close", "volume", "close_raw", "volume_raw")


# ---------------------------------------------------------------- paths

def key_for(snapshot: str) -> str:
    return f"sp500_{pd.Timestamp(snapshot).year}"


def raw_dir() -> Path:
    return paths.cache_dir() / "wrds"


def crsp_dir() -> Path:
    p = paths.data_dir() / "crsp"
    p.mkdir(parents=True, exist_ok=True)
    return p


def bars_path(key: str = "sp500_1995") -> Path:
    return paths.data_dir() / "crsp" / f"bars_{key}.parquet"


def members_path(key: str = "sp500_1995") -> Path:
    return paths.data_dir() / "crsp" / f"members_{key}.json"


def aliases_path() -> Path:
    return paths.data_dir() / "crsp" / "aliases.json"


def _raw(name: str, columns: list[str] | None = None, filters: Any = None) -> pd.DataFrame:
    p = raw_dir() / f"{name}.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"raw CRSP file {p.name} is missing from data/cache/wrds/ (python -m mqlab crsp pull --yes-connect fetches it)")
    return pd.read_parquet(p, columns=columns, filters=filters)


def _day(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series)


# ---------------------------------------------------------------- pulling (the only code here that may touch WRDS)

def pull(conn: Any = None) -> dict[str, dict]:
    """Run PULL_JOBS on ONE WRDS connection into data/cache/wrds/. NOT run by anything automatic: it connects, and a
    connection can prompt the account owner's phone."""
    from mqlab.sources import wrds

    own = conn is None
    if own:
        conn = wrds.connect()
    out: dict[str, dict] = {}
    try:
        for name, sql in PULL_JOBS.items():
            out[name] = wrds.fetch_to_parquet(sql, None, raw_dir() / f"{name}.parquet", conn=conn)
    finally:
        if own:
            try:
                conn.close()
            except Exception:
                pass
    return out


# ---------------------------------------------------------------- membership

def members_on(day: Any) -> list[int]:
    """Permnos that were S&P 500 members on `day` (mbrstartdt <= day <= mbrenddt), sorted."""
    m = _raw("sp500_members", ["permno", "mbrstartdt", "mbrenddt"])
    d = pd.Timestamp(day)
    sel = m[(_day(m["mbrstartdt"]) <= d) & (_day(m["mbrenddt"]) >= d)]
    return sorted(int(p) for p in sel["permno"].unique())


# ---------------------------------------------------------------- building

def gao_ritter_divisor(dates: np.ndarray, exchange: np.ndarray) -> np.ndarray:
    """Divisor that undoes NASDAQ's double counting of dealer volume (Gao and Ritter 2010): 2.0 before 2001-02-01,
    1.8 until the end of 2001, 1.6 in 2002 and 2003, 1.0 from 2004. NASDAQ is primary exchange 'Q'; other venues are untouched."""
    d = np.asarray(dates, dtype="datetime64[ns]")
    div = np.select([d < np.datetime64("2001-02-01"), d < np.datetime64("2002-01-01"), d < np.datetime64("2004-01-01")], [2.0, 1.8, 1.6], 1.0)
    nasdaq = pd.Series(np.asarray(exchange, dtype=object)).eq("Q").fillna(False).to_numpy(dtype=bool)
    return np.where(nasdaq, div, 1.0)


def _delist_info(delists: pd.DataFrame) -> pd.DataFrame:
    d = delists.drop_duplicates("permno", keep="last").set_index("permno")
    for c in ("delret", "delactiontype", "delstatustype", "delreasontype"):
        if c not in d.columns:
            d[c] = np.nan
    d["for_cause"] = d["delactiontype"].isin(FOR_CAUSE_ACTIONS) | d["delstatustype"].isin(FOR_CAUSE_STATUSES)
    return d


def _rolling_backward(values: pd.Series, window: int = SPREAD_WINDOW) -> pd.Series:
    """Median of the last `window` observations (the present one included; no later data), forward-filled over the gaps."""
    seen = values.dropna()
    return seen.rolling(window, min_periods=1).median().reindex(values.index).ffill()


def _bounds(permno: np.ndarray) -> np.ndarray:
    """Start offsets of each permno's run in a frame sorted by permno, and the length at the end."""
    return np.r_[0, np.flatnonzero(permno[1:] != permno[:-1]) + 1, len(permno)]


def _construct(df: pd.DataFrame, info: pd.DataFrame, in_window: np.ndarray | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """The bars of every permno in `df` (raw daily rows sorted by permno then date, with a `date` column): total-return close,
    OHLC, Gao-Ritter volume, half-spread, the missing-delisting-return rule. The ONE construction behind every universe.

    `in_window` (bool per row, None = all True) marks the rows a permno is visible on. Returns, quotes and the rolling spread
    are computed on every row (so a window starting late still has history behind its first return and spread), but the close
    is anchored on the last valid raw price INSIDE the window, the cross-section's median spread uses window rows only, rows
    outside the window get no bar, and `delisted` means a delisting row inside the window. Returns (bars, counters)."""
    permno = df["permno"].to_numpy()
    win = np.ones(len(df), dtype=bool) if in_window is None else np.asarray(in_window, dtype=bool)
    ret = df["dlyret"].to_numpy(dtype=float)
    delflag = df["dlydelflg"].eq("Y").fillna(False).to_numpy(dtype=bool)
    null = np.isnan(ret)

    # missing delisting returns, from the delisting table
    fixable = null & delflag
    company = df["raw_permno"] if "raw_permno" in df.columns else df["permno"]      # a point-in-time spell id still looks up its permno's delisting
    table_ret = company.map(info["delret"]).to_numpy(dtype=float)
    cause = company.map(info["for_cause"]).fillna(False).to_numpy(dtype=bool)
    from_table = fixable & ~np.isnan(table_ret)
    for_cause = fixable & np.isnan(table_ret) & cause
    nothing = fixable & np.isnan(table_ret) & ~cause
    ret = np.where(from_table, table_ret, np.where(for_cause, DELIST_FOR_CAUSE_RETURN, np.where(nothing, 0.0, ret)))
    has_bar = ~np.isnan(ret)
    gap_rows = int(((~has_bar) & win).sum())              # no return, not a delisting: no bar that day
    ret0 = np.where(has_bar, ret, 0.0)
    clipped = int(((ret0 < RET_FLOOR) & win).sum())
    ret0 = np.maximum(ret0, RET_FLOOR)
    index = pd.Series(1.0 + ret0).groupby(permno).cumprod().to_numpy()

    prc = np.abs(df["dlyprc"].to_numpy(dtype=float))
    prc = np.where(np.isfinite(prc) & (prc > 0), prc, np.nan)
    # scale each permno so the bar of its last valid raw price (inside its window) closes at that price
    anchor = has_bar & ~np.isnan(prc) & win
    scale = pd.Series(np.where(anchor, prc / index, np.nan)).groupby(permno).transform("last")      # "last" skips NaN
    scale = scale.fillna(1.0).to_numpy()
    close = index * scale

    ratio = close / prc                                                         # NaN where there is no raw price
    def raw_side(name: str) -> np.ndarray:
        v = df[name].to_numpy(dtype=float) * ratio
        return np.where(np.isfinite(v) & (v > 0), v, close)
    o, h, lo = raw_side("dlyopen"), raw_side("dlyhigh"), raw_side("dlylow")
    high, low = np.maximum.reduce([h, o, close]), np.minimum.reduce([lo, o, close])

    vol = np.nan_to_num(df["dlyvol"].to_numpy(dtype=float), nan=0.0)
    vol = np.where(vol > 0, vol, 0.0)
    volume_raw = vol / gao_ritter_divisor(df["date"].to_numpy(), df["primaryexch"].astype(object).to_numpy())
    with np.errstate(invalid="ignore"):
        volume = np.where(np.isfinite(prc), volume_raw * prc / close, 0.0)

    bid, ask = df["dlybid"].to_numpy(dtype=float), df["dlyask"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.where((ask > bid) & (bid > 0), (ask - bid) / (ask + bid) * 1e4, np.nan)

    out = pd.DataFrame({"permno": permno.astype("int32"), "date": df["date"].to_numpy(), "open": o, "high": high, "low": low, "close": close, "volume": volume,
                        "close_raw": prc, "volume_raw": volume_raw, "spread": spread, "delflag": delflag, "inwin": win})
    out = out[has_bar].reset_index(drop=True)

    # half-spread: own backward median, else the cross-section's, clipped
    out["half_spread_bps"] = np.nan
    bounds = _bounds(out["permno"].to_numpy())
    day_cs = out[out["inwin"]].groupby("date")["spread"].median()
    cross = _rolling_backward(day_cs)
    own = np.full(len(out), np.nan)
    raw_spread = out["spread"].to_numpy()
    for lo_i, hi_i in zip(bounds[:-1], bounds[1:]):
        own[lo_i:hi_i] = _rolling_backward(pd.Series(raw_spread[lo_i:hi_i])).to_numpy()
    fallback = out["date"].map(cross).to_numpy(dtype=float)
    out["half_spread_bps"] = np.clip(np.where(np.isnan(own), fallback, own), *SPREAD_CLIP)

    out = out[out["inwin"]].reset_index(drop=True)
    bounds = _bounds(out["permno"].to_numpy())
    # delisted: the final bar of a permno that has a delisting row (inside its window)
    out["delisted"] = False
    has_delist = out.groupby("permno")["delflag"].transform("any").to_numpy(dtype=bool)
    is_last = np.r_[out["permno"].to_numpy()[1:] != out["permno"].to_numpy()[:-1], True]
    out["delisted"] = has_delist & is_last
    out = out.drop(columns=["spread", "delflag", "inwin"])
    counters = {"gap_rows": gap_rows, "clipped": clipped, "from_table": int((from_table & win).sum()), "for_cause": int((for_cause & win).sum()),
                "nothing": int((nothing & win).sum()),
                "anchored_elsewhere": int(np.isnan(out["close_raw"].to_numpy()[bounds[1:] - 1]).sum()) if len(out) else 0}   # permnos whose last bar carries no raw price
    return out, counters


def _write_bars(out: pd.DataFrame, dest: Path) -> tuple[np.ndarray, str]:
    """Write `out` (sorted by permno then date) as parquet, one row group per permno. Returns (run offsets, sha256 of the file)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    crsp_dir()
    bounds = _bounds(out["permno"].to_numpy())
    tmp = dest.with_name(dest.name + ".part")
    first_table = pa.Table.from_pandas(out.iloc[:1], preserve_index=False)
    with pq.ParquetWriter(str(tmp), first_table.schema, compression="zstd") as writer:
        for lo_i, hi_i in zip(bounds[:-1], bounds[1:]):
            writer.write_table(pa.Table.from_pandas(out.iloc[lo_i:hi_i], preserve_index=False, schema=first_table.schema))
    tmp.replace(dest)
    return bounds, hashlib.sha256(dest.read_bytes()).hexdigest()


def _read_daily(members: list[int], first_bar: str) -> pd.DataFrame:
    cols = ["permno", "dlycaldt", "dlyprc", "dlyopen", "dlyhigh", "dlylow", "dlyvol", "dlyret", "dlybid", "dlyask", "dlydelflg", "primaryexch"]
    df = _raw("sp500_daily", cols, [("permno", "in", members)])
    df["date"] = _day(df.pop("dlycaldt"))
    return df[df["date"] >= pd.Timestamp(first_bar)].sort_values(["permno", "date"], kind="stable").reset_index(drop=True)


def _per_permno(out: pd.DataFrame, bounds: np.ndarray) -> dict[str, dict]:
    per = {}
    for lo_i, hi_i in zip(bounds[:-1], bounds[1:]):
        per[str(int(out["permno"].iat[lo_i]))] = {"first": out["date"].iat[lo_i].strftime("%Y-%m-%d"), "last": out["date"].iat[hi_i - 1].strftime("%Y-%m-%d"),
                                                  "delisted": bool(out["delisted"].iat[hi_i - 1])}
    return per


def build(snapshot: str = DEFAULT_SNAPSHOT, first_bar: str = DEFAULT_FIRST_BAR) -> dict[str, Any]:
    """Turn the raw files into bars for the members on `snapshot`. Local only. Returns an aggregates-only summary."""
    t0 = time.time()
    key = key_for(snapshot)
    members = members_on(snapshot)
    if not members:
        raise ValueError(f"no S&P 500 members on {snapshot}")
    df = _read_daily(members, first_bar)
    info = _delist_info(_raw("sp500_delists"))
    out, counts = _construct(df, info)
    dest = bars_path(key)
    bounds, sha = _write_bars(out, dest)

    per = _per_permno(out, bounds)
    data_last = out["date"].max()
    medians = out.groupby(out["date"].dt.year)["half_spread_bps"].median()
    years = sorted(medians.index)
    summary = {
        "snapshot": snapshot, "permnos": len(per), "members_without_bars": len(members) - len(per), "rows": int(len(out)),
        "first_date": out["date"].min().strftime("%Y-%m-%d"), "last_date": data_last.strftime("%Y-%m-%d"),
        "permnos_ending_before_last_date": sum(1 for v in per.values() if v["last"] < data_last.strftime("%Y-%m-%d")),
        "permnos_with_delisting_row": sum(1 for v in per.values() if v["delisted"]),
        "rows_dropped_no_return": counts["gap_rows"], "rows_returns_clipped": counts["clipped"],
        "delisting_return_from_delisting_table": counts["from_table"], "delisting_return_for_cause_minus_30pct": counts["for_cause"],
        "delisting_return_zero_merged_or_unknown": counts["nothing"], "permnos_anchored_before_last_bar": counts["anchored_elsewhere"],
        "half_spread_bars_without_value": int(out["half_spread_bps"].isna().sum()),
        "median_half_spread_bps_by_year": {str(y): round(float(medians[y]), 2) for y in years[::5]},
        "bytes": dest.stat().st_size,
    }
    summary["build_seconds"] = round(time.time() - t0, 1)
    members_path(key).write_text(json.dumps({"snapshot": snapshot, "first_bar": first_bar, "data_last_date": summary["last_date"], "bars_sha256": sha,
                                             "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "permnos": [int(p) for p in per],
                                             "instruments": per, "summary": summary}), encoding="utf-8")
    summary["aliases"] = build_aliases(per)
    return summary


# ---------------------------------------------------------------- the point-in-time universe

def membership_spells(first_day: Any, last_day: Any) -> pd.DataFrame:
    """The membership spells (permno, start, end as Timestamps) that overlap [first_day, last_day], sorted."""
    m = _raw("sp500_members", ["permno", "mbrstartdt", "mbrenddt"])
    m = m.assign(start=_day(m["mbrstartdt"]), end=_day(m["mbrenddt"])).drop(columns=["mbrstartdt", "mbrenddt"])
    m = m[(m["start"] <= pd.Timestamp(last_day)) & (m["end"] >= pd.Timestamp(first_day))]
    return m.sort_values(["permno", "start"]).reset_index(drop=True)


def _tickers_on(day: Any, permnos: Any) -> dict[int, str]:
    """{permno: ticker} as of `day` from the names table (the latest name in force that day; permnos with no ticker are left out)."""
    d = pd.Timestamp(day)
    names = _raw("sp500_names", ["permno", "namedt", "nameenddt", "ticker"])
    names = names[names["permno"].isin(set(int(p) for p in permnos))]
    names = names[(_day(names["namedt"]) <= d) & (_day(names["nameenddt"]) >= d) & names["ticker"].notna()]
    names = names.assign(_dt=_day(names["namedt"])).sort_values("_dt").drop_duplicates("permno", keep="last")
    return {int(p): str(t) for p, t in zip(names["permno"], names["ticker"])}


def pit_symbol(permno: int | str, spell: int = 1) -> str:
    """The instrument symbol of a membership spell in the point-in-time universe: permno + PIT_OFFSET x spell number (1 = the
    permno's first spell overlapping the period). Still all digits, and above every permno."""
    return str(int(permno) + PIT_OFFSET * int(spell))


def build_pit(first_member_day: str = PIT_FIRST_MEMBER_DAY, last_member_day: str = PIT_LAST_MEMBER_DAY, first_bar: str = DEFAULT_FIRST_BAR) -> dict[str, Any]:
    """Bars of the S&P 500 AS IT WAS: every membership spell overlapping [first_member_day, last_member_day] is its own
    instrument (id = permno + PIT_OFFSET x spell number), visible only inside its window. Local only. Returns an aggregates-only
    summary.

    Window of a spell: from max(its start, first_bar) (so only the spell holding first_member_day gets warm-up bars from
    first_bar) to its end. A company that left and came back is two instruments with no bars in between, each total-return level
    anchored on its own last raw price. There are NO bars outside a window: that is what makes a stock untradable when it is not
    in the index. Grace: when the row right after a spell's last member day is the permno's delisting row, that row is the spell's
    last bar (a holder earns the final-day return); the instrument is then "delisted". Otherwise a spell that ends while the
    company still trades is "left_index" (not a delisting), and one open on last_member_day is "member_at_end"."""
    t0 = time.time()
    first_day, last_day = pd.Timestamp(first_member_day), pd.Timestamp(last_member_day)
    spells = membership_spells(first_day, last_day)
    if spells.empty:
        raise ValueError(f"no S&P 500 members between {first_member_day} and {last_member_day}")
    spells["spell"] = spells.groupby("permno").cumcount() + 1
    if int(spells["permno"].max()) >= PIT_OFFSET:
        raise ValueError("a permno is not below PIT_OFFSET: point-in-time ids would collide with permnos")
    spells["id"] = spells["permno"].astype("int64") + PIT_OFFSET * spells["spell"].astype("int64")
    if spells["id"].duplicated().any() or (spells["id"] < PIT_OFFSET).any():
        raise ValueError("point-in-time instrument ids collide")
    members = sorted(int(p) for p in spells["permno"].unique())
    df = _read_daily(members, first_bar)
    info = _delist_info(_raw("sp500_delists"))
    permno_col = df["permno"].to_numpy()
    runs = _bounds(permno_col)
    span = {int(permno_col[lo]): (int(lo), int(hi)) for lo, hi in zip(runs[:-1], runs[1:])}
    dates = df["date"].to_numpy(dtype="datetime64[ns]")
    delflag = df["dlydelflg"].eq("Y").fillna(False).to_numpy(dtype=bool)
    pieces: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    meta_rows: dict[int, dict[str, Any]] = {}
    grace_gap_days: list[int] = []
    for s in spells.itertuples(index=False):
        if int(s.permno) not in span:
            continue
        lo, hi = span[int(s.permno)]
        d = dates[lo:hi]
        a = int(np.searchsorted(d, max(s.start, pd.Timestamp(first_bar)).to_datetime64(), side="left"))
        b = int(np.searchsorted(d, s.end.to_datetime64(), side="right"))
        grace = bool(b < len(d) and delflag[lo + b])
        if grace:
            grace_gap_days.append(int((d[b] - s.end.to_datetime64()) / np.timedelta64(1, "D")))
            b += 1
        if b <= a:
            continue
        pieces.append(np.arange(lo + a, lo + b))
        ids.append(np.full(b - a, int(s.id), dtype="int64"))
        meta_rows[int(s.id)] = {"permno": int(s.permno), "spell": int(s.spell), "member_first": s.start.strftime("%Y-%m-%d"), "member_last": s.end.strftime("%Y-%m-%d"),
                                "grace_row": grace}
    if not pieces:
        raise ValueError("no bars inside any membership window")
    sel = np.concatenate(pieces)
    frame = df.iloc[sel].copy()
    frame["raw_permno"] = frame["permno"].to_numpy()
    frame["permno"] = np.concatenate(ids)
    frame = frame.sort_values(["permno", "date"], kind="stable").reset_index(drop=True)
    out, counts = _construct(frame, info)
    dest = bars_path(PIT_KEY)
    bounds, sha = _write_bars(out, dest)
    per = _per_permno(out, bounds)

    open_permnos = [meta_rows[int(i)]["permno"] for i in per if meta_rows[int(i)]["member_last"] >= last_member_day]
    tickers_end = _tickers_on(last_day, open_permnos)
    graced_returns = []
    for k, i in enumerate(per):
        v, m = per[i], meta_rows[int(i)]
        v.update(permno=m["permno"], spell=m["spell"], member_first=m["member_first"], member_last=m["member_last"], grace_row=bool(m["grace_row"] and v["delisted"]))
        v["ended"] = "delisted" if v["delisted"] else ("member_at_end" if m["member_last"] >= last_member_day else "left_index")
        if v["ended"] == "member_at_end" and m["permno"] in tickers_end:
            v["ticker_end"] = tickers_end[m["permno"]]
        if v["grace_row"]:
            c = out["close"].to_numpy()[bounds[k]:bounds[k + 1]]
            graced_returns.append(float(c[-1] / c[-2] - 1.0) if len(c) > 1 else float("nan"))
    n_spells = spells.groupby("permno").size()
    data_last = out["date"].max()
    ends = pd.Series([v["ended"] for v in per.values()]).value_counts()
    on_day = {d: int((out["date"] == pd.Timestamp(d)).sum()) for d in ("1996-01-02", "2005-12-30", "2015-12-31", "2025-12-31")}
    last_rows = out.iloc[bounds[1:] - 1]
    last_raw = dict(zip(last_rows["permno"].astype(int), last_rows["close_raw"]))
    medians = out.groupby(out["date"].dt.year)["half_spread_bps"].median()
    years = sorted(medians.index)
    gr = np.array([g for g in graced_returns if np.isfinite(g)])
    summary = {
        "universe": PIT_KEY, "first_member_day": first_member_day, "last_member_day": last_member_day, "instruments": len(per),
        "permnos": len({v["permno"] for v in per.values()}), "spells_in_period": int(len(spells)), "instruments_without_bars": int(len(spells)) - len(per),
        "permnos_with_more_than_one_spell": int((n_spells > 1).sum()), "instruments_that_are_later_spells": sum(1 for v in per.values() if v["spell"] > 1),
        "rows": int(len(out)), "first_date": out["date"].min().strftime("%Y-%m-%d"), "last_date": data_last.strftime("%Y-%m-%d"),
        "ended_member_at_end": int(ends.get("member_at_end", 0)), "ended_left_index": int(ends.get("left_index", 0)), "ended_delisted": int(ends.get("delisted", 0)),
        "delisted_through_the_last_day_grace": int(len(gr)), "grace_row_max_calendar_days_after_last_member_day": max(grace_gap_days) if grace_gap_days else 0,
        "grace_row_return_mean": round(float(gr.mean()), 4) if len(gr) else None, "grace_row_return_min": round(float(gr.min()), 4) if len(gr) else None,
        "grace_row_return_max": round(float(gr.max()), 4) if len(gr) else None,
        "members_at_end_without_ticker": sum(1 for v in per.values() if v["ended"] == "member_at_end" and "ticker_end" not in v),
        "members_at_end_with_last_bar_before_last_member_day": sum(1 for v in per.values() if v["ended"] == "member_at_end" and v["last"] < last_member_day),
        "members_at_end_with_no_raw_price_on_last_bar": sum(1 for i, v in per.items() if v["ended"] == "member_at_end" and np.isnan(last_raw[int(i)])),
        "instruments_with_bars_on_date": on_day,
        "rows_dropped_no_return": counts["gap_rows"], "rows_returns_clipped": counts["clipped"],
        "delisting_return_from_delisting_table": counts["from_table"], "delisting_return_for_cause_minus_30pct": counts["for_cause"],
        "delisting_return_zero_merged_or_unknown": counts["nothing"], "permnos_anchored_before_last_bar": counts["anchored_elsewhere"],
        "half_spread_bars_without_value": int(out["half_spread_bps"].isna().sum()),
        "median_half_spread_bps_by_year": {str(y): round(float(medians[y]), 2) for y in years[::5]},
        "bytes": dest.stat().st_size,
    }
    summary["build_seconds"] = round(time.time() - t0, 1)
    members_path(PIT_KEY).write_text(json.dumps({
        "universe": PIT_KEY, "first_member_day": first_member_day, "last_member_day": last_member_day, "first_bar": first_bar,
        "data_last_date": summary["last_date"], "bars_sha256": sha, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "permnos": [int(p) for p in per], "instruments": per, "summary": summary}), encoding="utf-8")
    summary["aliases"] = build_aliases(None, per)
    return summary


def build_aliases(per: dict[str, dict] | None = None, pit: dict[str, dict] | None = None) -> int:
    """Write aliases.json: {permno: TICKER} for snapshot permnos still trading on 2015-12-31 whose ticker that day is exactly
    the ticker part of a `UNIVERSE_2015` symbol. A ticker claimed by two permnos is skipped. Returns how many were written.

    With a point-in-time build present (`pit`, else read from disk) the file is extended, never rewritten: every entry above
    stays as it is, then each permno of the point-in-time universe without one gets, by the same rule, its 2015-12-31 ticker
    (when that is a UNIVERSE_2015 ticker), else, for a company with a spell open at the end, its ticker on the last member day.
    A ticker already taken by another permno is skipped. Every point-in-time instrument (every spell id) carries its permno's ticker."""
    from mqlab.adapters import _index_members

    if per is None:
        per = json.loads(members_path().read_text(encoding="utf-8"))["instruments"] if members_path().is_file() else {}
    if pit is None and members_path(PIT_KEY).is_file():
        pit = json.loads(members_path(PIT_KEY).read_text(encoding="utf-8"))["instruments"]
    tickers = {s.partition("@")[0] for s in _index_members.UNIVERSE_2015}

    def by_2015_rule(alive: set[int], blocked: dict[int, str]) -> dict[int, str]:
        if not alive:
            return {}
        day = pd.Timestamp(ALIAS_DATE)
        names = _raw("sp500_names", ["permno", "namedt", "nameenddt", "ticker"])
        names = names[names["permno"].isin(alive)]
        names = names[(_day(names["namedt"]) <= day) & (_day(names["nameenddt"]) >= day) & names["ticker"].notna()]
        names = names.assign(_dt=_day(names["namedt"])).sort_values("_dt").drop_duplicates("permno", keep="last")
        names = names[names["ticker"].isin(tickers)]
        claimed = names["ticker"].value_counts()
        names = names[names["ticker"].map(claimed) == 1]
        taken = set(blocked.values())
        return {int(p): str(t) for p, t in zip(names["permno"], names["ticker"]) if int(p) not in blocked and str(t) not in taken}

    base = by_2015_rule({int(p) for p, v in per.items() if v["last"] >= ALIAS_DATE}, {})
    aliases = {str(p): t for p, t in base.items()}
    if pit:
        permno_of = {int(i): int(v.get("permno", i)) for i, v in pit.items()}
        known = {int(p): t for p, t in aliases.items()}
        alive = {permno_of[int(i)] for i, v in pit.items() if v["last"] >= ALIAS_DATE} - set(known)
        known.update(by_2015_rule(alive, known))
        later: dict[str, list[int]] = {}
        for i, v in pit.items():                                          # a spell open at the end, no 2015 universe ticker: the ticker on the last day
            t = v.get("ticker_end")
            if v.get("ended") == "member_at_end" and t and permno_of[int(i)] not in known:
                later.setdefault(t, []).append(permno_of[int(i)])
        taken = set(known.values())
        known.update({ps[0]: t for t, ps in later.items() if len(ps) == 1 and t not in taken})
        aliases = {str(p): t for p, t in known.items()}
        aliases.update({str(int(i)): known[permno_of[int(i)]] for i in pit if permno_of[int(i)] in known})
    aliases_path().write_text(json.dumps(aliases, sort_keys=True), encoding="utf-8")
    return len(aliases)


# ---------------------------------------------------------------- loading

class Loaded:
    """The built bars in memory: one frame per permno (UTC 'ts' index) plus the half-spread series, ready to slice."""

    def __init__(self, key: str, meta: dict[str, Any], frames: dict[int, pd.DataFrame], spreads: dict[int, np.ndarray]) -> None:
        self.key, self.meta, self.frames, self.spreads = key, meta, frames, spreads
        self.data_last = pd.Timestamp(meta["data_last_date"], tz="UTC")
        self.sha256 = meta.get("bars_sha256", "")
        self._median: dict[int, float] = {}

    @property
    def permnos(self) -> list[int]:
        return [int(p) for p in self.meta["permnos"]]

    def frame(self, permno: int) -> pd.DataFrame:
        try:
            return self.frames[int(permno)]
        except KeyError:
            raise KeyError(f"permno {permno} is not in {self.key}") from None

    def median_half_spread(self, permno: int) -> float:
        permno = int(permno)
        if permno not in self._median:
            v = self.spreads[permno]
            v = v[np.isfinite(v)]
            self._median[permno] = float(np.median(v)) if len(v) else float("nan")
        return self._median[permno]

    def overall_median_half_spread(self) -> float:
        if "_all" not in self._median:
            allv = np.concatenate([s[np.isfinite(s)] for s in self.spreads.values()]) if self.spreads else np.array([])
            self._median["_all"] = float(np.median(allv)) if len(allv) else float("nan")
        return self._median["_all"]


_LOADED: dict[str, tuple[tuple[int, int], Loaded]] = {}


def available(snapshot_key: str = "sp500_1995") -> bool:
    return bars_path(snapshot_key).is_file() and members_path(snapshot_key).is_file()


def load(snapshot_key: str = "sp500_1995") -> Loaded:
    """The bars of one snapshot, read once per process and re-read only when the file changes."""
    bp, mp = bars_path(snapshot_key), members_path(snapshot_key)
    if not (bp.is_file() and mp.is_file()):
        raise FileNotFoundError(f"no CRSP bars for {snapshot_key}: run  python -m mqlab crsp build")
    st, sm = bp.stat(), mp.stat()
    stamp = (st.st_mtime_ns, st.st_size, sm.st_mtime_ns)       # type: ignore[assignment]
    cached = _LOADED.get(str(bp))
    if cached and cached[0] == stamp:
        return cached[1]
    import pyarrow.parquet as pq

    meta = json.loads(mp.read_text(encoding="utf-8"))
    table = pq.read_table(str(bp))
    permno = table.column("permno").to_numpy()
    ts = pd.DatetimeIndex(pd.to_datetime(table.column("date").to_numpy())).tz_localize("UTC").rename("ts")
    arrays = {c: table.column(c).to_numpy() for c in (*BAR_COLUMNS, "half_spread_bps")}
    bounds = np.r_[0, np.flatnonzero(permno[1:] != permno[:-1]) + 1, len(permno)]
    frames, spreads = {}, {}
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        p = int(permno[lo])
        frames[p] = pd.DataFrame({c: arrays[c][lo:hi] for c in BAR_COLUMNS}, index=ts[lo:hi])
        spreads[p] = arrays["half_spread_bps"][lo:hi]
    loaded = Loaded(snapshot_key, meta, frames, spreads)
    _LOADED[str(bp)] = (stamp, loaded)     # type: ignore[assignment]
    return loaded


# ---------------------------------------------------------------- command line

def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def status() -> dict[str, Any]:
    """Which files exist, their sizes and dates, and the summary numbers of each build. No data rows."""
    folder = paths.data_dir() / "crsp"
    listed = [(f"raw/{n}.parquet", raw_dir() / f"{n}.parquet") for n in PULL_JOBS]
    listed += [(f"crsp/{p.name}", p) for p in sorted(folder.glob("*"))] if folder.is_dir() else []
    files = {}
    for label, p in listed:
        files[label] = {"exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else 0,
                        "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)) if p.is_file() else None}
    builds = {}
    for mp in sorted(folder.glob("members_*.json")) if folder.is_dir() else []:
        try:
            builds[mp.stem.removeprefix("members_")] = json.loads(mp.read_text(encoding="utf-8")).get("summary", {})
        except (OSError, ValueError):
            builds[mp.stem] = {"error": "unreadable"}
    return {"files": files, "builds": builds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mqlab crsp", description="The CRSP stock universe (licensed data, kept in data/ only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build bars from the raw files already in data/cache/wrds/ (local, no network)")
    b.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help="membership date, YYYY-MM-DD (default %(default)s)")
    b.add_argument("--universe", choices=("sp500_1995", PIT_KEY), default="sp500_1995",
                   help="sp500_1995: the fixed snapshot; sp500_pit: the index as it was at each date (default %(default)s)")
    b.add_argument("--all", action="store_true", help="build both universes")
    sub.add_parser("status", help="files and summary numbers (no data rows)")
    p = sub.add_parser("pull", help="download the raw files from WRDS (ONE connection; may send a two-factor prompt to the account owner's phone)")
    p.add_argument("--yes-connect", action="store_true", help="confirm that connecting to WRDS is intended")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        try:
            if args.all:
                print(json.dumps({"sp500_1995": build(args.snapshot), PIT_KEY: build_pit()}, indent=1))
            elif args.universe == PIT_KEY:
                print(json.dumps(build_pit(), indent=1))
            else:
                print(json.dumps(build(args.snapshot), indent=1))
        except FileNotFoundError as exc:
            print(exc)
            return 1
        return 0
    if args.cmd == "status":
        s = status()
        for label, f in s["files"].items():
            print(f"  {label:<44} {'present' if f['exists'] else 'missing':<8} {_mb(f['bytes']):>10}  {f['modified'] or ''}")
        for name, summary in s["builds"].items():
            print(f"build {name}: {json.dumps(summary, indent=1)}")
        return 0
    if not args.yes_connect:
        print("pull connects to WRDS (one connection, five queries) and can send a two-factor prompt to the account owner's phone. "
              "Nothing was done. Run it again with --yes-connect if that is intended.")
        return 2
    from mqlab.sources import wrds
    try:
        for name, r in pull().items():
            print(f"{name}: {r['rows']} rows, {_mb(r['bytes'])}, {r['seconds']} s")
    except wrds.WrdsError as exc:
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
