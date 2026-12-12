"""Point-in-time SEC EDGAR data for the 2015 S&P 500 universe: earnings-release days and fundamentals.

`data.sec.gov` (submissions and companyfacts) is used with the generic `User-Agent: research-client` and nothing that
identifies anyone, at most about 3 requests a second. Files on `www.sec.gov` (see `sec_insiders`) need an identified
User-Agent: see `identified_user_agent`. Fetched JSON is distilled and cached as parquet
under `data/cache/sec_edgar/` through `mqlab.cache` (a second call reads only those files).

Earnings releases. An 8-K whose `items` include 2.02 ("Results of Operations") is an earnings release. The filing's
`acceptanceDateTime` (UTC in the submissions JSON) is converted to New York time. Accepted BEFORE 09:30 the market can
react that day (the first bar on or after that date); accepted at or after 09:30 the reaction day is the first bar
strictly after that date (conservative: a release at 09:31 may already have moved the open, a release after the
close certainly reacts the next day). 8-K/A are not counted. The flag is 1.0 on that bar.

Fundamentals. Each field is a list of XBRL tags (see FIELD_TAGS, first tag = preferred). For every (period start,
period end) the value comes from the EARLIEST `filed` date among all of the field's tags (ties: tag order), never from a
later filing that restated it. A value is usable from the first bar AFTER its `filed` date (a value filed on D is
usable from D+1, like the lab's other daily features). At each bar the value is the one for the most recent period end
among those public (ties: the shortest period), so a 10-Q's quarter replaces last year's annual figure. Flow items
(revenue, net income, gross profit, operating cash flow) can be a quarter (about 90 days), a year-to-date figure
(the cash-flow statement in a 10-Q is only year to date) or a year: `<field>__period_days` says which.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from mqlab import cache, paths
from mqlab.http import Http

USER_AGENT = "research-client"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
NEW_YORK = "America/New_York"
OPEN_MINUTE = 9 * 60 + 30
ADAPTER = "sec_edgar"
FACTS_FROM = "2014-06-01"                       # periods ending earlier are not kept: bars start in 2016

#: field -> ((taxonomy, tag), ...) in order of preference. Tags vary by company and year; the earliest-filed fact
#: among all of them wins for a period, so a company that changes tag (SalesRevenueNet -> RevenueFromContract...)
#: stays continuous. A field with no fact under any tag is NaN (banks have no GrossProfit; some companies never tag
#: Liabilities: it is then derived, see `_derive_liabilities`).
FIELD_TAGS: dict[str, tuple[tuple[str, str], ...]] = {
    "revenue": (("us-gaap", "Revenues"), ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"), ("us-gaap", "SalesRevenueNet"),
                ("us-gaap", "RevenuesNetOfInterestExpense"), ("us-gaap", "SalesRevenueGoodsNet"), ("us-gaap", "SalesRevenueServicesNet")),
    "net_income": (("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss"), ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic")),
    "total_assets": (("us-gaap", "Assets"),),
    "total_liabilities": (("us-gaap", "Liabilities"),),
    "equity": (("us-gaap", "StockholdersEquity"), ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")),
    "operating_cash_flow": (("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
                            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")),
    "gross_profit": (("us-gaap", "GrossProfit"),),
    "shares_outstanding": (("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")),
}
FIELDS = tuple(FIELD_TAGS)
FLOW_FIELDS = {"revenue", "net_income", "operating_cash_flow", "gross_profit"}
SHARE_FIELDS = {"shares_outstanding"}
_AUX = {"_liab_and_equity": (("us-gaap", "LiabilitiesAndStockholdersEquity"),),
        "_equity_incl_nci": (("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),)}
FACT_COLUMNS = ["field", "tag", "prio", "start", "end", "filed", "val"]
FILING_COLUMNS = ["accession", "filing_date", "acceptance", "form", "items"]

_client: Http | None = None
STATS = {"requests": 0, "seconds": 0.0}


def _http() -> Http:
    global _client
    if _client is None:
        _client = Http(min_interval_s=0.3)      # about 3 requests a second to data.sec.gov (the limit is 10, the brief says under 4)
        _client.session.headers["User-Agent"] = USER_AGENT
    return _client


def get_json(url: str) -> Any:
    """The one network call. Tests replace it."""
    t0 = time.monotonic()
    try:
        return _http().get_json(url)
    finally:
        STATS["requests"] += 1
        STATS["seconds"] += time.monotonic() - t0


# ---- identified requests to www.sec.gov ------------------------------------------------------------------------
# www.sec.gov refuses automated requests whose User-Agent does not say who sends them. The owner approved sending
# their contact address to SEC for this: it is read from the environment variable SEC_CONTACT_EMAIL (repo `.env`),
# goes ONLY into the User-Agent header of requests to hosts ending in sec.gov, and is never logged, cached, written
# to a file or put in an error message. data.sec.gov keeps the generic USER_AGENT above.

CONTACT_ENV = "SEC_CONTACT_EMAIL"
_www_client: Http | None = None


def is_sec_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == "sec.gov" or host.endswith(".sec.gov")


def identified_user_agent(url: str) -> str:
    """`mqlab-research <address>` for a sec.gov URL, read from SEC_CONTACT_EMAIL. Raises (never showing the value) when
    the URL is not on sec.gov, or the variable is unset or does not look like an address."""
    if not is_sec_host(url):
        raise ValueError("the contact address is only sent to sec.gov hosts")
    value = os.environ.get(CONTACT_ENV, "").strip()
    if not value:
        raise RuntimeError(f"www.sec.gov needs an identifying User-Agent: set {CONTACT_ENV} (your contact email, in the repo's .env) "
                           "and it is sent to sec.gov only, in the User-Agent header")
    if "@" not in value or any(c.isspace() or ord(c) < 32 for c in value):
        raise RuntimeError(f"{CONTACT_ENV} is set but does not look like one email address")
    return f"mqlab-research {value}"


def www_get_bytes(url: str) -> bytes:
    """The one identified network call (www.sec.gov files). About 3 requests a second; redirects are not followed so the
    header cannot leave sec.gov. Tests replace it."""
    global _www_client
    paths.load_env()
    ua = identified_user_agent(url)
    if _www_client is None:
        _www_client = Http(min_interval_s=0.3, timeout_s=180.0)
    t0 = time.monotonic()
    try:
        resp = _www_client.request("GET", url, headers={"User-Agent": ua}, allow_redirects=False)
        if resp.status_code >= 300:
            raise RuntimeError(f"unexpected redirect (HTTP {resp.status_code}) from {url}")
        return resp.content
    finally:
        STATS["requests"] += 1
        STATS["seconds"] += time.monotonic() - t0


# ---- symbols ------------------------------------------------------------------------------------------------

def _cik_map() -> dict[str, str]:
    from mqlab.sources._sec_cik_2015 import CIK_2015
    return CIK_2015


def _successors() -> dict[str, tuple[str, ...]]:
    from mqlab.sources._sec_cik_2015 import CIK_SUCCESSORS
    return CIK_SUCCESSORS


def _resolve(symbol: str, ciks: Mapping[str, str]) -> list[str]:
    """The company's CIK followed by the CIKs of its holding-company successors (Disney, Cigna, BlackRock...): the
    registrant changed, the stock did not. Empty when the symbol is unmapped."""
    key = symbol.split(":", 1)[-1]
    primary = ciks.get(key)
    return [primary, *_successors().get(key, ())] if primary else []


def _load(loader: Callable[..., pd.DataFrame | None], ciks: Sequence[str], refresh: bool, offline: bool) -> pd.DataFrame | None:
    frames = [f for f in (loader(c, refresh, offline) for c in ciks) if f is not None]
    if not frames:
        return None
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)


# ---- cache --------------------------------------------------------------------------------------------------

def _cached(kind: str, cik: str, fetch: Callable[[], tuple[pd.DataFrame, dict[str, Any]]], refresh: bool = False,
            offline: bool = False) -> pd.DataFrame | None:
    path: Path = cache.cache_path(ADAPTER, kind, cik, kind, None, None)
    if not refresh:
        hit, record = cache.read(path), cache.manifest(path)
        if hit is not None and record is not None:
            return hit
    if offline:
        return None
    df, provenance = fetch()
    cache.write(path, df, {"adapter": ADAPTER, "kind": kind, "cik": cik, **provenance})
    return df


def cache_manifest(kind: str, cik: str) -> dict[str, Any] | None:
    return cache.manifest(cache.cache_path(ADAPTER, kind, cik, kind, None, None))


# ---- filings (earnings releases) -----------------------------------------------------------------------------

def _filing_block(block: Mapping[str, Sequence[Any]]) -> pd.DataFrame:
    df = pd.DataFrame({"accession": block.get("accessionNumber", []), "filing_date": block.get("filingDate", []),
                       "acceptance": block.get("acceptanceDateTime", []), "form": block.get("form", []), "items": block.get("items", [])})
    return df[df["form"].astype(str).str.startswith("8-K")]


def distill_submissions(main: Mapping[str, Any], extra: Sequence[Mapping[str, Any]] = ()) -> pd.DataFrame:
    """Every 8-K (and 8-K/A) as one row: accession, filing_date, acceptance (UTC), form, items (raw, e.g. "2.02,9.01")."""
    frames = [_filing_block(main.get("filings", {}).get("recent", {}))] + [_filing_block(b) for b in extra]
    df = pd.concat([f for f in frames if len(f)] or [pd.DataFrame(columns=FILING_COLUMNS)], ignore_index=True)
    df["acceptance"] = pd.to_datetime(df["acceptance"].replace("", None), utc=True, errors="coerce")
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["items"] = df["items"].fillna("").astype(str)
    return df.drop_duplicates("accession").sort_values("acceptance", na_position="first").reset_index(drop=True)[FILING_COLUMNS]


def _fetch_filings(cik: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    main = get_json(SUBMISSIONS_URL.format(name=f"CIK{cik}.json"))
    extra = []
    for ref in main.get("filings", {}).get("files", []):
        if str(ref.get("filingTo", "9999"))[:10] >= "2015-12-01":     # older pages hold nothing the 2016 sample needs
            extra.append(get_json(SUBMISSIONS_URL.format(name=ref["name"])))
    df = distill_submissions(main, extra)
    return df, {"entity_name": main.get("name"), "tickers": main.get("tickers"), "former_names": [f.get("name") for f in main.get("formerNames", [])],
                "source": "data.sec.gov submissions", "n_8k": int(len(df)), "n_8k_without_items": int((df["items"] == "").sum()),
                "first_8k": str(df["filing_date"].min())[:10] if len(df) else None, "last_8k": str(df["filing_date"].max())[:10] if len(df) else None}


def filings(cik: str, refresh: bool = False, offline: bool = False) -> pd.DataFrame | None:
    return _cached("filings", cik, lambda: _fetch_filings(cik), refresh, offline)


def _day_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def reaction_days(df: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Positions in `index` of the first tradable reaction day of each 8-K with item 2.02 (see the module docstring)."""
    days = _day_index(index)
    is_earnings = (df["form"] == "8-K") & df["items"].map(lambda s: "2.02" in [x.strip() for x in s.split(",")])
    f = df[is_earnings]
    if f.empty or len(days) == 0:
        return np.array([], dtype=int)
    ny = f["acceptance"].dt.tz_convert(NEW_YORK)
    missing = ny.isna()
    if missing.any():                                       # old filings without a time stamp: treated as after the close
        fallback = f["filing_date"].dt.tz_localize(NEW_YORK) + pd.Timedelta(hours=23)
        ny = ny.where(~missing, fallback)
    date = ny.dt.tz_localize(None).dt.normalize()
    early = (ny.dt.hour * 60 + ny.dt.minute) < OPEN_MINUTE
    left = days.searchsorted(date.values, side="left")
    right = days.searchsorted(date.values, side="right")
    pos = np.where(early.values, left, right)
    ok = pos < len(days)
    gap = np.full(len(pos), np.inf)
    gap[ok] = (days.values[pos[ok]] - date.values[ok]) / np.timedelta64(1, "D")
    return np.unique(pos[gap <= 5])                          # a gap over 5 days means the index has a hole or starts later


def earnings_days(symbols: Sequence[str], index: pd.DatetimeIndex, refresh: bool = False, offline: bool = False) -> pd.DataFrame:
    """1.0 on the first trading day the market could react to an earnings release (8-K item 2.02), else 0.0; NaN for a
    symbol with no CIK (or, with `offline`, no cached filings)."""
    ciks = _cik_map()
    out: dict[str, np.ndarray] = {}
    for symbol in symbols:
        df = _load(filings, _resolve(symbol, ciks), refresh, offline)
        if df is None:
            out[symbol] = np.full(len(index), np.nan)
            continue
        col = np.zeros(len(index))
        col[reaction_days(df, index)] = 1.0
        out[symbol] = col
    return pd.DataFrame(out, index=index, columns=list(symbols))


# ---- fundamentals --------------------------------------------------------------------------------------------

def distill_facts(doc: Mapping[str, Any]) -> pd.DataFrame:
    """The companyfacts JSON reduced to the tags of FIELD_TAGS: one row per (tag, start, end) with its earliest `filed`
    value. Multi-class share counts filed together are summed. Columns: FACT_COLUMNS."""
    rows = []
    tags = {**{f: t for f, t in FIELD_TAGS.items()}, **_AUX}
    for field, options in tags.items():
        for prio, (taxonomy, tag) in enumerate(options):
            node = doc.get("facts", {}).get(taxonomy, {}).get(tag)
            for unit, items in (node or {}).get("units", {}).items():
                if unit not in ("USD", "shares"):
                    continue
                for it in items:
                    if it.get("end", "") >= FACTS_FROM and it.get("val") is not None:
                        rows.append((field, tag, prio, it.get("start"), it["end"], it["filed"], float(it["val"]), it.get("accn", "")))
    raw = pd.DataFrame(rows, columns=FACT_COLUMNS + ["accn"])
    if raw.empty:
        return pd.DataFrame(columns=FACT_COLUMNS).astype({"val": float})
    for c in ("start", "end", "filed"):
        raw[c] = pd.to_datetime(raw[c])
    key = ["field", "tag", "start", "end"]
    raw["_start"] = raw["start"].fillna(pd.Timestamp(0))
    key_ = ["field", "tag", "_start", "end"]
    first = raw[raw["filed"] == raw.groupby(key_)["filed"].transform("min")].drop_duplicates(key_ + ["accn", "val"])
    agg = first.groupby(key_, as_index=False).agg(prio=("prio", "first"), filed=("filed", "first"), val=("val", "first"),
                                                  start=("start", "first"), total=("val", "sum"), n=("val", "size"))
    share = agg["field"].isin(SHARE_FIELDS)
    agg["val"] = np.where(share, agg["total"], agg["val"])
    out = agg[FACT_COLUMNS].copy()
    out["start"] = pd.to_datetime(out["start"])
    return _derive_liabilities(out).sort_values(["field", "end", "start"]).reset_index(drop=True)


def _derive_liabilities(facts: pd.DataFrame) -> pd.DataFrame:
    """Where Liabilities is never tagged for a period end, liabilities = LiabilitiesAndStockholdersEquity minus equity
    including non-controlling interests (else minus StockholdersEquity). Mezzanine (temporary) equity is then counted as
    a liability. Tag name: derived_L&E_minus_equity."""
    have = set(facts.loc[facts["field"] == "total_liabilities", "end"])
    le = facts[facts["field"] == "_liab_and_equity"].drop_duplicates("end").set_index("end")
    eq = facts[facts["field"] == "_equity_incl_nci"].drop_duplicates("end").set_index("end")
    eq2 = facts[(facts["field"] == "equity") & (facts["tag"] == "StockholdersEquity")].drop_duplicates("end").set_index("end")
    rows = []
    for end in le.index:
        if end in have:
            continue
        for src in (eq, eq2):
            if end in src.index:
                rows.append(("total_liabilities", "derived_L&E_minus_equity", 99, pd.NaT, end, max(le.loc[end, "filed"], src.loc[end, "filed"]),
                             le.loc[end, "val"] - src.loc[end, "val"]))
                break
    facts = facts[~facts["field"].str.startswith("_")]
    return pd.concat([facts, pd.DataFrame(rows, columns=FACT_COLUMNS)], ignore_index=True) if rows else facts


def _fetch_facts(cik: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    doc = get_json(FACTS_URL.format(cik=cik))
    return distill_facts(doc), {"entity_name": doc.get("entityName"), "source": "data.sec.gov companyfacts (distilled)"}


def facts(cik: str, refresh: bool = False, offline: bool = False) -> pd.DataFrame | None:
    return _cached("facts", cik, lambda: _fetch_facts(cik), refresh, offline)


def pick_facts(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """One row per (start, end) for `field`: the earliest filed across its tags (ties: tag order). Flow periods are kept
    when 60 to 380 days long (quarter, year-to-date, year); a balance-sheet or share count has no start."""
    f = df[df["field"] == field]
    if f.empty:
        return f
    dur = (f["end"] - f["start"]).dt.days
    f = f[dur.between(60, 380)] if field in FLOW_FIELDS else f[f["start"].isna()]
    f = f.assign(_start=f["start"].fillna(pd.Timestamp(0))).sort_values(["filed", "prio"])
    return f.drop_duplicates(["_start", "end"]).drop(columns="_start")


def as_of(picked: pd.DataFrame, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(value, days since filing, period days) at each bar: the most recent period end among the values public by then
    (usable from the bar after `filed`); NaN where none is yet."""
    days = _day_index(index)
    n = len(days)
    nan = lambda: np.full(n, np.nan)  # noqa: E731
    if picked.empty or n == 0:
        return nan(), nan(), nan()
    period = ((picked["end"] - picked["start"]).dt.days if "start" in picked else 0).fillna(0).to_numpy(float)
    pos = days.searchsorted(picked["filed"].dt.normalize().values, side="right")
    rank = (picked["end"] - pd.Timestamp(0)).dt.days.to_numpy(float) * 1000.0 - period
    order = np.argsort(pos, kind="stable")
    ev_pos, ev_idx, best = [], [], -np.inf
    for i in order:
        if pos[i] < n and rank[i] > best:
            best = rank[i]
            ev_pos.append(pos[i])
            ev_idx.append(i)
    if not ev_pos:
        return nan(), nan(), nan()
    k = np.searchsorted(np.array(ev_pos), np.arange(n), side="right") - 1
    ok = k >= 0
    sel = np.array(ev_idx)[np.where(ok, k, 0)]
    value, filed, per = nan(), nan(), nan()
    value[ok] = picked["val"].to_numpy(float)[sel[ok]]
    per[ok] = period[sel[ok]]
    filed_days = picked["filed"].dt.normalize().values.astype("datetime64[D]")[sel[ok]]
    filed[ok] = (days.values.astype("datetime64[D]")[ok] - filed_days).astype(float)
    return value, filed, per


def fundamentals(symbols: Sequence[str], index: pd.DatetimeIndex, fields: Sequence[str] = FIELDS, refresh: bool = False,
                 offline: bool = False) -> dict[str, pd.DataFrame]:
    """{field: frame on `index`, one column per symbol} of the latest quarterly/annual value public at each bar,
    plus `days_since_filing` (calendar days since the freshest filing behind any requested field), and per field
    `<field>__days_since_filing` and `<field>__period_days`. NaN for an unmapped symbol or before the first filing."""
    unknown = [f for f in fields if f not in FIELD_TAGS]
    if unknown:
        raise ValueError(f"unknown fields {unknown}; choose from {list(FIELD_TAGS)}")
    ciks = _cik_map()
    n = len(index)
    parts: dict[str, dict[str, np.ndarray]] = {f"{f}{s}": {} for f in fields for s in ("", "__days_since_filing", "__period_days")}
    for symbol in symbols:
        df = _load(facts, _resolve(symbol, ciks), refresh, offline)
        for field in fields:
            if df is None:
                v = d = p = np.full(n, np.nan)
            else:
                v, d, p = as_of(pick_facts(df, field), index)
            parts[field][symbol], parts[f"{field}__days_since_filing"][symbol], parts[f"{field}__period_days"][symbol] = v, d, p
    out = {k: pd.DataFrame(v, index=index, columns=list(symbols)) for k, v in parts.items()}
    ages = [out[f"{f}__days_since_filing"] for f in fields]
    fresh = np.fmin.reduce([a.to_numpy() for a in ages]) if ages else np.full((n, len(symbols)), np.nan)
    out["days_since_filing"] = pd.DataFrame(fresh, index=index, columns=list(symbols))
    return out
