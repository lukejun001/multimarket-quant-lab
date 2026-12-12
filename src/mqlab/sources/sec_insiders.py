"""Point-in-time insider transactions (SEC Form 4) for the 2015 S&P 500 universe.

Source: SEC's "Insider Transactions Data Sets", one zip per filing quarter of tab-separated tables extracted from Forms 3,
4 and 5 (https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets, files `<year>q<n>_form345.zip`,
first quarter 2006q1; the folder in the URL differs by year, so the links are read from that page). They sit on
www.sec.gov, which needs an identified User-Agent: see `sec_edgar.identified_user_agent` (SEC_CONTACT_EMAIL). Tables used:

* SUBMISSION: ACCESSION_NUMBER, FILING_DATE (DD-MON-YYYY), DOCUMENT_TYPE (4 or 4/A kept), ISSUERCIK.
* REPORTINGOWNER: ACCESSION_NUMBER, RPTOWNERCIK, RPTOWNER_RELATIONSHIP (Director, Officer, TenPercentOwner, Other, joined).
* NONDERIV_TRANS: ACCESSION_NUMBER, TRANS_DATE, TRANS_CODE, TRANS_SHARES, TRANS_PRICEPERSHARE (derivative tables are left out).

Rules, exactly as implemented.
* Companies are matched by issuer CIK (the CIK map of `sec_edgar`, successors included), never by ticker.
* Only Form 4 and Form 4/A filings; Form 3 (holdings) and Form 5 (annual, late) are ignored.
* Only non-derivative rows with code P (open-market or private purchase) or S (open-market sale); M, G, A, F, J, D and
  all other codes, and every derivative row, are ignored. A row needs shares > 0 and a price > 0 (dollar value =
  shares x price); rows without a price are dropped.
* Insiders are officers and directors. A filing counts when at least one of its reporting owners has "Director" or
  "Officer" in the relationship; a person who is also a ten-percent owner (or "Other") counts as an insider; a filer
  that is only a ten-percent owner or "Other" does not. In a filing with several qualifying owners the first one
  listed is the insider (the data set does not link a transaction row to one owner). Titles are not used.
* Point in time: a filing is usable from the first bar STRICTLY AFTER its FILING date (never the transaction date).
  At bar t the trailing window holds the filings with t - window <= filing date < t (calendar days, 90 or 30).
* Amendments (4/A). Rows are grouped by (issuer, insider, transaction date, code) and the filings of a group are
  replayed by (filing date, accession). A 4/A row identical (shares, price) to a row already counted is dropped, so a
  re-filed transaction counts once, from its first filing. A 4/A with rows that are not already counted and as many
  counted rows that the amendment does not repeat is a correction: those older rows stop counting from the
  amendment's filing date and the new ones count from it. Otherwise the new rows are simply added (so an amendment
  that restates only one of several same-day rows can double count it).
* Coverage: the files used start with 2015q4 and end with the last published quarter; bars after the last covered
  filing date (plus one day) and bars whose window reaches before 2015-10-01 are NaN, not zero.
* Distilled rows are cached per company CIK (`data/cache/sec_insiders/transactions/`): a second call makes no request.

Output frames (index = the given UTC days, one column per symbol; NaN when the symbol is unmapped, never fetched with
`offline`, or outside the coverage): insider_buy_value_90d, insider_sell_value_90d (dollars), insider_buyers_90d,
insider_sellers_90d (distinct insiders), insider_net_buy_ratio_90d ((buy - sell) / (buy + sell), NaN when both are
zero), insider_buy_value_30d, insider_buyers_30d.
"""
from __future__ import annotations

import io
import re
import zipfile
from typing import Any, Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from mqlab import cache
from mqlab.sources import sec_edgar as se

ADAPTER = "sec_insiders"
KIND = "transactions"
INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
SITE = "https://www.sec.gov"
FIRST_QUARTER = (2015, 4)                       # the first quarter whose filings the 2016 bars need (windows reach back 90 days)
COVERED_FROM = pd.Timestamp("2015-10-01")
CODES = ("P", "S")
FORMS = ("4", "4/A")
COLUMNS = ["issuer_cik", "owner_cik", "accession", "doc_type", "filing_date", "trans_date", "code", "shares", "price", "value", "retired"]
_LINK = re.compile(r'href="(/files/[^"]+/insider-transactions-data-sets/(\d{4})q([1-4])_form345\.zip)"')
FRAMES = ("insider_buy_value_90d", "insider_sell_value_90d", "insider_buyers_90d", "insider_sellers_90d", "insider_net_buy_ratio_90d",
          "insider_buy_value_30d", "insider_buyers_30d")


def _get_bytes(url: str) -> bytes:
    """The one network call of this module. Tests replace it."""
    return se.www_get_bytes(url)


# ---- the quarterly files --------------------------------------------------------------------------------------

def quarter_links(index_html: str) -> dict[tuple[int, int], str]:
    """{(year, quarter): zip URL} from the data set's index page."""
    return {(int(y), int(q)): SITE + path for path, y, q in _LINK.findall(index_html)}


def quarter_end(year: int, quarter: int) -> pd.Timestamp:
    return pd.Timestamp(year, quarter * 3, 1) + pd.offsets.MonthEnd(0)


def _table(z: zipfile.ZipFile, name: str, columns: Sequence[str]) -> pd.DataFrame:
    with z.open(name) as f:
        return pd.read_csv(f, sep="\t", dtype=str, usecols=list(columns), quoting=3, encoding="utf-8", encoding_errors="replace")


def distill_quarter(data: bytes, ciks: Collection[str]) -> pd.DataFrame:
    """The Form 4 and 4/A purchases (P) and sales (S) of officers and directors of the companies `ciks` in one quarterly
    zip, one row per transaction (COLUMNS; `retired` is filled by `resolve_amendments`)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        sub = _table(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        sub["issuer_cik"] = sub["ISSUERCIK"].str.strip().str.zfill(10)
        sub = sub[sub["DOCUMENT_TYPE"].isin(FORMS) & sub["issuer_cik"].isin(set(ciks))]
        if sub.empty:
            return pd.DataFrame(columns=COLUMNS)
        wanted = set(sub["ACCESSION_NUMBER"])
        own = _table(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        own = own[own["ACCESSION_NUMBER"].isin(wanted) & own["RPTOWNER_RELATIONSHIP"].fillna("").str.contains("Director|Officer")]
        own = own.drop_duplicates("ACCESSION_NUMBER").assign(owner_cik=lambda d: d["RPTOWNERCIK"].str.strip().str.zfill(10))
        tr = _table(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    tr = tr[tr["TRANS_CODE"].isin(CODES) & tr["ACCESSION_NUMBER"].isin(set(own["ACCESSION_NUMBER"]))]
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own[["ACCESSION_NUMBER", "owner_cik"]], on="ACCESSION_NUMBER")
    out = pd.DataFrame({
        "issuer_cik": df["issuer_cik"], "owner_cik": df["owner_cik"], "accession": df["ACCESSION_NUMBER"], "doc_type": df["DOCUMENT_TYPE"],
        "filing_date": pd.to_datetime(df["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "trans_date": pd.to_datetime(df["TRANS_DATE"], format="%d-%b-%Y", errors="coerce"),
        "code": df["TRANS_CODE"], "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce")})
    out = out[(out["shares"] > 0) & (out["price"] > 0) & out["filing_date"].notna()].copy()
    out["value"] = out["shares"] * out["price"]
    out["retired"] = pd.NaT
    return out.reset_index(drop=True)[COLUMNS]


def resolve_amendments(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the 4/A rules of the module docstring: drops amendment rows that repeat a counted row and sets `retired`
    (the filing date of the correcting amendment) on rows a correction replaces."""
    out = df.copy()
    out["retired"] = pd.NaT
    if out.empty or not (out["doc_type"] == "4/A").any():
        return out.reset_index(drop=True)
    key = ["issuer_cik", "owner_cik", "trans_date", "code"]
    amended = out[out["doc_type"] == "4/A"][key].drop_duplicates()
    todo = out.reset_index().merge(amended, on=key)               # only the groups with an amendment need replaying
    drop: set[int] = set()
    for _, group in todo.groupby(key, sort=False):
        group = group.sort_values(["filing_date", "accession"], kind="stable")
        active: list[tuple[int, tuple[float, float]]] = []
        for _, filing in group.groupby("accession", sort=False):
            rows = [(int(r["index"]), (round(float(r["shares"]), 4), round(float(r["price"]), 4))) for _, r in filing.iterrows()]
            if filing["doc_type"].iloc[0] != "4/A":
                active += rows
                continue
            pool = list(active)
            fresh = []
            for idx, tup in rows:
                hit = next((a for a in pool if a[1] == tup), None)
                if hit is None:
                    fresh.append((idx, tup))
                else:
                    pool.remove(hit)
                    drop.add(idx)
            if fresh and pool and len(pool) == len(fresh):          # a correction: the rows it does not repeat are replaced
                for idx, _ in pool:
                    out.loc[idx, "retired"] = filing["filing_date"].iloc[0]
                active = [a for a in active if a not in pool]
            active += fresh
    return out.drop(index=sorted(drop)).reset_index(drop=True)


# ---- cache --------------------------------------------------------------------------------------------------

def _path(cik: str):
    return cache.cache_path(ADAPTER, KIND, cik, KIND, None, None)


def cache_manifest(cik: str) -> dict[str, Any] | None:
    return cache.manifest(_path(cik))


def transactions(cik: str) -> pd.DataFrame | None:
    """The cached distilled table of one issuer CIK, or None when it was never built (`ensure` builds it)."""
    path = _path(cik)
    hit, record = cache.read(path), cache.manifest(path)
    return hit if hit is not None and record is not None else None


def ensure(ciks: Collection[str], refresh: bool = False) -> int:
    """Build the per-company tables that are missing (or all with `refresh`) with one pass over the quarterly zips:
    one request for the index page and one per quarter, nothing else. Returns the number of tables written."""
    todo = sorted({c for c in ciks if refresh or transactions(c) is None})
    if not todo:
        return 0
    links = quarter_links(_get_bytes(INDEX_URL).decode("utf-8", "replace"))
    quarters = sorted(q for q in links if q >= FIRST_QUARTER)
    if not quarters or quarters[0] != FIRST_QUARTER:
        raise RuntimeError(f"the insider data set index does not list {FIRST_QUARTER[0]}q{FIRST_QUARTER[1]} onwards: layout changed?")
    parts = [distill_quarter(_get_bytes(links[q]), todo) for q in quarters]
    allrows = resolve_amendments(pd.concat([p for p in parts if len(p)] or [pd.DataFrame(columns=COLUMNS)], ignore_index=True))
    last = quarter_end(*quarters[-1])
    for cik in todo:
        rows = allrows[allrows["issuer_cik"] == cik].reset_index(drop=True)
        cache.write(_path(cik), rows, {"adapter": ADAPTER, "kind": KIND, "cik": cik, "source": INDEX_URL, "quarters": [f"{y}q{q}" for y, q in quarters],
                                       "covered_from": str(COVERED_FROM.date()), "covered_through": str(last.date()),
                                       "n_filings": int(rows["accession"].nunique()), "n_rows": int(len(rows))})
    return len(todo)


# ---- frames ---------------------------------------------------------------------------------------------------

def _window(rows: pd.DataFrame, days: pd.DatetimeIndex, window: int) -> tuple[np.ndarray, np.ndarray]:
    """(dollar value, distinct insiders) of `rows` over the trailing `window` days at each bar. A row counts from the first
    bar after its filing date through the last bar on or before filing date + window, and not after it is retired."""
    n = len(days)
    if rows.empty:
        return np.zeros(n), np.zeros(n)
    fd = rows["filing_date"].to_numpy("datetime64[ns]")
    start = days.searchsorted(fd, side="right")
    stop = days.searchsorted(fd + np.timedelta64(window, "D"), side="right")
    retired = rows["retired"].to_numpy("datetime64[ns]")
    gone = ~np.isnat(retired)
    stop[gone] = np.minimum(stop[gone], days.searchsorted(retired[gone], side="right"))
    ok = start < stop
    start, stop, value = start[ok], stop[ok], rows["value"].to_numpy(float)[ok]
    owner = pd.factorize(rows["owner_cik"].to_numpy()[ok])[0]
    diff = np.zeros(n + 1)
    np.add.at(diff, start, value)
    np.add.at(diff, stop, -value)
    per_owner = np.zeros((int(owner.max()) + 1 if len(owner) else 0, n + 1))
    np.add.at(per_owner, (owner, start), 1)
    np.add.at(per_owner, (owner, stop), -1)
    return np.maximum(np.cumsum(diff)[:n], 0.0), (np.cumsum(per_owner, axis=1)[:, :n] > 0).sum(axis=0).astype(float)


def _columns(table: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    buys, sells = table[table["code"] == "P"], table[table["code"] == "S"]
    buy90, buyers90 = _window(buys, days, 90)
    sell90, sellers90 = _window(sells, days, 90)
    buy30, buyers30 = _window(buys, days, 30)
    total = buy90 + sell90
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(total > 0, (buy90 - sell90) / np.where(total > 0, total, 1.0), np.nan)
    return {"insider_buy_value_90d": buy90, "insider_sell_value_90d": sell90, "insider_buyers_90d": buyers90, "insider_sellers_90d": sellers90,
            "insider_net_buy_ratio_90d": ratio, "insider_buy_value_30d": buy30, "insider_buyers_30d": buyers30}


def insider_activity(symbols: Sequence[str], index: pd.DatetimeIndex, offline: bool = False, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """The insider frames of the module docstring on `index`, one column per symbol, from filings already public at each
    bar (usable from the bar after the filing date). NaN for an unmapped symbol, for a symbol never cached when `offline`,
    and outside the data's coverage. With `offline` nothing is requested; otherwise missing companies are fetched once
    (all of them in one pass over the quarterly files) and cached."""
    ciks = se._cik_map()
    resolved = {s: se._resolve(s, ciks) for s in symbols}
    if not offline:
        ensure({c for cs in resolved.values() for c in cs}, refresh)
    days = se._day_index(index)
    n = len(days)
    out = {name: np.full((n, len(symbols)), np.nan) for name in FRAMES}
    for j, symbol in enumerate(symbols):
        table = se._load(lambda c, refresh_, offline_: transactions(c), resolved[symbol], False, True)
        if table is None:
            continue
        marks = [m for m in (cache_manifest(c) for c in resolved[symbol]) if m]
        through = min(pd.Timestamp(m["covered_through"]) for m in marks)
        cols = _columns(table, days)
        for name, values in cols.items():
            window = 30 if name.endswith("_30d") else 90
            valid = (days >= COVERED_FROM + pd.Timedelta(days=window)) & (days <= through + pd.Timedelta(days=1))
            out[name][:, j] = np.where(valid, values, np.nan)
    return {name: pd.DataFrame(v, index=index, columns=list(symbols)) for name, v in out.items()}
