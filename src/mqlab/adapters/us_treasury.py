"""US Treasury securities by CUSIP (official end-of-day prices) and the official par / real yield curves. No key.

Sources (all US Treasury, all anonymous)
  * FedInvest "Historical Prices" (`treasurydirect.gov/GA-FI/FedInvest`): for one DATE, a table of every outstanding
    marketable bill, note, bond, TIPS and FRN with BUY, SELL and END OF DAY prices per 100 face. It is an anonymous
    web form: one GET for a session cookie and a hidden CSRF token, then one small CSV POST per date.
    Measured from this machine: rows carry type/coupon/maturity from at least 2009-06-15 (2008 rows have prices but
    blank metadata; 2004 is empty), weekends and holidays return an empty file, and a security first appears on its
    issue date (not while it is when-issued).
  * Fiscal Data `auctions_query`: issue / auction / dated dates and the original term of each CUSIP.
  * home.treasury.gov daily par yield curve (from 1990) and real (TIPS) yield curve (from 2003), one CSV per year.

Symbols
  `912828Z94`              one security, by CUSIP (`DataKind.BARS`)
  `PAR_CURVE`, `REAL_CURVE` the whole curve, one column per tenor, in percent (`DataKind.CURVE`)
  `PAR_10Y`, `REAL_10Y`...  one tenor (CURVE with one column, or BARS with open=high=low=close). Reference series, not tradable.

What a bar is - read this before trusting a backtest
  * `open` = `high` = `low` = `close` = FedInvest's END OF DAY price: a CLEAN price per 100 face. `eod_only` is True on
    every such row: no intraday range is claimed, `volume` is 0.0 (none is published).
  * `buy` and `sell` are the prices at which the Federal Investments Program transacted with federal agency accounts
    that day. They are fixed earlier in the day than END OF DAY, so the close can lie outside [sell, buy] (it does
    on 2020-03-09 for the 10-year note) and they are not a high/low. All three are Treasury's EVALUATED prices for
    government accounts - not executable dealer quotes, and they carry no size.
  * Total return: `accrued` is accrued interest per 100 on the price date (actual/actual, semi-annual, regular
    coupon schedule counted back from maturity; same-day rather than T+1 settlement, a one-day difference),
    `coupon_paid` the coupon received since the previous row, and
    `total_return` = (close + accrued + coupon_paid) / (previous close + previous accrued) - 1.
    `close_tr` chains those returns from the first close of the frame (so its level depends on the window start;
    its returns do not). Pass a `close_tr` panel to the engine to earn coupons; `close` alone is price return only.
    For TIPS and FRNs these four columns are NaN: inflation accretion and floating coupons are not modelled.
  * If the window reaches maturity, one last row is added on the redemption payment date with close = 100.0 and
    `redemption` = True (a contractual fact, not a FedInvest price; `eod_only` is False there).

Caching and politeness: day tables are kept in this adapter's own cache (`<cache>/us_treasury/fedinvest_days`, about
20 kB per date, capped at 140 MB), requests are throttled to one per 1.2 s, and one `fetch` refuses to make more than
`max_new_dates` (260) new date requests. `history(refresh=True)` (which `verify()` uses) bypasses the day cache.
"""
from __future__ import annotations

import io
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.paths import cache_dir
from mqlab.types import DataKind, Instrument, MarketType

FORM_URL = "https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate"
DETAIL_URL = "https://www.treasurydirect.gov/GA-FI/FedInvest/securityPriceDetail"
AUCTIONS_URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
RATES_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
             "?type={kind}&field_tdr_date_value={year}&page=&_format=csv")
IBKR_FEES_URL = "https://www.interactivebrokers.com/en/pricing/commissions-bonds.php"
FIRST_PRICE_DATE = "2009-06-15"        # earliest date verified to carry type / coupon / maturity for every row
CACHE_BUDGET_BYTES = 140_000_000
REFERENCE_MAX_AGE_S = 7 * 86400.0
OFF_THE_RUN_SPREAD_MULTIPLE = 3.0      # assumption
_CUSIP = re.compile(r"^[0-9A-Z]{9}$")
_CURVES = {"PAR_CURVE": "daily_treasury_yield_curve", "REAL_CURVE": "daily_treasury_real_yield_curve"}
_CURVE_START = {"PAR": 1990, "REAL": 2003}
STANDARD_TERMS = ("2-Year", "3-Year", "5-Year", "7-Year", "10-Year", "20-Year", "30-Year")
PAR_TENORS = ("1M", "1.5M", "2M", "3M", "4M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y")
REAL_TENORS = ("5Y", "7Y", "10Y", "20Y", "30Y")
_DAY_COLUMNS = ["cusip", "security_type", "rate", "maturity", "call_date", "buy", "sell", "eod"]
_BAR_COLUMNS = ["open", "high", "low", "close", "volume", "buy", "sell", "accrued", "coupon_paid", "total_return", "close_tr", "eod_only", "redemption"]
_REF_FIELDS = ("cusip,security_type,security_term,original_security_term,auction_date,issue_date,maturity_date,int_rate,reopening,dated_date,"
               "first_int_payment_date,inflation_index_security,floating_rate")


# ---- dates and bond arithmetic (pure functions) -----------------------------------------------------------------
def _day(value: Any) -> pd.Timestamp:
    """A naive calendar day."""
    ts = pd.Timestamp(value)
    return (ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts).normalize()


def _utc(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize("UTC") if pd.Timestamp(day).tzinfo is None else pd.Timestamp(day).tz_convert("UTC")


def _tenor_months(tenor: str) -> float:
    return float(tenor[:-1]) * (12.0 if tenor.endswith("Y") else 1.0)


def _coupon_date(maturity: pd.Timestamp, periods_back: int) -> pd.Timestamp:
    """The coupon date `periods_back` half-years before maturity. Month-end maturities pay on month ends (31 Aug <-> 28/29 Feb)."""
    date = maturity - pd.DateOffset(months=6 * periods_back)
    return date + pd.offsets.MonthEnd(0) if (maturity + pd.Timedelta(days=1)).month != maturity.month else date


def coupon_period(maturity: Any, settle: Any) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    """(previous coupon date <= settle, next coupon date > settle, coupons still to be paid) on the regular semi-annual schedule."""
    maturity, settle = _day(maturity), _day(settle)
    if settle >= maturity:
        raise ValueError("settlement is on or after maturity")
    k = max(((maturity.year - settle.year) * 12 + maturity.month - settle.month) // 6, 0)
    while k > 0 and _coupon_date(maturity, k) <= settle:
        k -= 1
    while _coupon_date(maturity, k + 1) > settle:
        k += 1
    return _coupon_date(maturity, k + 1), _coupon_date(maturity, k), k + 1


def accrued_interest(coupon: float, maturity: Any, settle: Any) -> float:
    """Accrued interest per 100 face on `settle`: actual/actual (ICMA), semi-annual. `coupon` is the annual rate in percent."""
    previous, following, _ = coupon_period(maturity, settle)
    return coupon / 2.0 * (_day(settle) - previous).days / (following - previous).days


def price_from_yield(yield_pct: float, coupon: float, maturity: Any, settle: Any) -> float:
    """Clean price per 100 for a semi-annual bond-equivalent yield in percent (street convention, compounding in the odd first period)."""
    previous, following, n = coupon_period(maturity, settle)
    w = (following - _day(settle)).days / (following - previous).days
    v = 1.0 / (1.0 + yield_pct / 200.0)
    dirty = v ** w * (coupon / 2.0 * float(np.sum(v ** np.arange(n))) + 100.0 * v ** (n - 1))
    return dirty - coupon / 2.0 * (1.0 - w)


def yield_from_price(clean: float, coupon: float, maturity: Any, settle: Any) -> float:
    """Semi-annual bond-equivalent yield in percent implied by a clean price (bisection; price falls as yield rises)."""
    low, high = -20.0, 200.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if price_from_yield(mid, coupon, maturity, settle) > clean:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def modified_duration(clean: float, coupon: float, maturity: Any, settle: Any) -> float:
    """-dP/dy / dirty price, in years, at the yield implied by `clean` (central difference of 1 bp)."""
    y = yield_from_price(clean, coupon, maturity, settle)
    slope = (price_from_yield(y + 0.01, coupon, maturity, settle) - price_from_yield(y - 0.01, coupon, maturity, settle)) / 0.0002
    return -slope / (clean + accrued_interest(coupon, maturity, settle))


def total_return_frame(close: pd.Series, coupon: float, maturity: Any) -> pd.DataFrame:
    """Coupon bookkeeping for a clean-price series of one fixed-coupon security (see the module docstring for the definitions).
    Assumes consecutive rows are less than six months apart. A row on or after maturity is the redemption: no accrued, final coupon paid."""
    maturity = _day(maturity)
    days = [_day(t) for t in close.index]
    accrued, last_coupon = [], []
    for d in days:
        if d >= maturity:
            accrued.append(0.0)
            last_coupon.append(maturity)
        else:
            previous, following, _ = coupon_period(maturity, d)
            accrued.append(coupon / 2.0 * (d - previous).days / (following - previous).days)
            last_coupon.append(previous)
    paid = [0.0] + [coupon / 2.0 if last_coupon[i] > days[i - 1] else 0.0 for i in range(1, len(days))]
    out = pd.DataFrame({"accrued": accrued, "coupon_paid": paid}, index=close.index, dtype=float)
    dirty = close.astype(float) + out["accrued"]
    out["total_return"] = (dirty + out["coupon_paid"]) / dirty.shift(1) - 1.0
    out["close_tr"] = float(close.iloc[0]) * (1.0 + out["total_return"].fillna(0.0)).cumprod() if len(close) else np.nan
    return out


def redemption_payment_date(maturity: Any) -> pd.Timestamp:
    """Maturity, moved to the next business day if it falls on a weekend or a US federal holiday (no extra interest is paid)."""
    maturity = _day(maturity)
    holidays = set(USFederalHolidayCalendar().holidays(maturity, maturity + pd.Timedelta(days=10)))
    while maturity.weekday() >= 5 or maturity in holidays:
        maturity += pd.Timedelta(days=1)
    return maturity


def _ibkr_treasury_fee(price: float, quantity: float) -> float:
    """IBKR's published schedule: 0.002 % of face on the first USD 1,000,000 of an order, 0.0001 % above. One unit is 100 face."""
    face = abs(quantity) * 100.0
    return round(0.00002 * min(face, 1_000_000.0) + 0.000001 * max(face - 1_000_000.0, 0.0), 6)


def _parse_day(text: str) -> pd.DataFrame:
    if "<html" in text[:2000].lower():
        raise ValueError("FedInvest answered with a web page instead of the CSV file")
    raw = pd.read_csv(io.StringIO(text), header=None, names=_DAY_COLUMNS, dtype=str, keep_default_na=False) if text.strip() else pd.DataFrame(columns=_DAY_COLUMNS, dtype=str)

    def price(column: str) -> pd.Series:
        values = pd.to_numeric(raw[column], errors="coerce").astype(float)
        return values.where(values > 0)                     # the form prints 0.000000 for "no price"

    return pd.DataFrame({
        "cusip": raw["cusip"].str.strip().astype(str), "security_type": raw["security_type"].str.replace("MARKET BASED ", "").str.strip().astype(str),
        "rate": pd.to_numeric(raw["rate"], errors="coerce").astype(float) * 100.0,
        "maturity": pd.to_datetime(raw["maturity"], format="%m/%d/%Y", errors="coerce"), "call_date": pd.to_datetime(raw["call_date"], format="%m/%d/%Y", errors="coerce"),
        "buy": price("buy"), "sell": price("sell"), "eod": price("eod")})


@register
class USTreasury(MarketAdapter):
    id = "us_treasury"
    name = "US Treasury securities by CUSIP (FedInvest end-of-day prices) and the official par / real yield curves"
    market_types = (MarketType.BOND, MarketType.RATE)
    source_url = "https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate"
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.CURVE)
    intervals = ("1d",)
    trading_days = 250.0
    session_hours = 24.0
    fidelity = "settlement"
    price_field = "close_tr"     # Lab backtests mark bonds on the total-return series, so coupons are earned
    limitations = {
        MarketType.BOND: "US Treasury securities only (no corporate, municipal, agency or foreign bonds). Prices are FedInvest's official "
                         "EVALUATED end-of-day prices for government accounts, not executable quotes: no size, no volume, no intraday data, so no "
                         "liquidity constraint can be applied and open/high/low equal the close. Per-CUSIP history with metadata starts 2009-06; the "
                         "source serves one date per request, so long windows are slow by design. Total return covers fixed-coupon bills, notes and "
                         "bonds only (TIPS inflation accretion and FRN coupons are not modelled). Short selling, repo financing and specialness are not modelled.",
        MarketType.RATE: "Treasury's par (constant-maturity) and real yield curves only: fitted, non-tradable reference yields at fixed tenors. "
                         "No SOFR, fed funds, swap or bill-discount rates, and no intraday data.",
    }
    verify_spec = (
        {"symbol": "912828Z94", "kind": "bars", "interval": "1d", "start": "2020-02-18", "end": "2020-03-14", "min_rows": 19},
        {"symbol": "PAR_CURVE", "kind": "curve", "interval": "1d", "start": "2020-01-01", "end": "2021-01-01", "min_rows": 251},
        {"symbol": "REAL_CURVE", "kind": "curve", "interval": "1d", "start": "2022-01-01", "end": "2023-01-01", "min_rows": 249},
    )
    research_universes = {
        "ust_2s10s_2022": {"symbols": ["91282CEA5", "91282CDY4"], "interval": "1d", "start": "2022-03-01", "end": "2022-11-01", "market_type": "bond",
                           "note": "the 2-year and 10-year notes that were on the run on 2022-03-01; kept to one 8-month window because every "
                                   "date is a separate request to a government web form. `close` is the clean price (no coupons): use `close_tr`."},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.2, timeout_s=60.0)
        self.max_new_dates = 260
        self._csrf: str | None = None
        self._days: dict[str, pd.DataFrame] = {}
        self._reference: pd.DataFrame | None = None
        self._reference_downloaded = 0.0
        self._refresh = False
        self._cache_bytes: int | None = None
        self.requests_made = 0                      # FedInvest date requests made by this instance (examples report it)

    # ---- FedInvest day tables ---------------------------------------------------------------------------------
    def _token(self, renew: bool = False) -> str:
        if self._csrf is None or renew:
            match = re.search(r'name="_csrf"\s+value="([^"]+)"', self.http.get_text(FORM_URL))
            if not match:
                raise RuntimeError("the FedInvest price form did not contain a CSRF token; its layout may have changed")
            self._csrf = match.group(1)
        return self._csrf

    def _download_day(self, day: pd.Timestamp) -> pd.DataFrame:
        for attempt in (0, 1):                      # the session can expire: take a new cookie and token once
            form = {"priceDateDay": str(day.day), "priceDateMonth": str(day.month), "priceDateYear": str(day.year), "fileType": "csv",
                    "csv": "CSV FORMAT", "_csrf": self._token(renew=attempt == 1)}
            try:
                response = self.http.request("POST", DETAIL_URL, data=form)
            except HttpError as exc:
                if exc.status == 403 and attempt == 0:
                    continue
                raise
            self.requests_made += 1
            if "csv" in response.headers.get("Content-Type", "").lower():
                return _parse_day(response.text)
        raise RuntimeError(f"FedInvest did not return a CSV file for {day.date()}")

    def _day_path(self, day: pd.Timestamp):
        return cache_dir() / self.id / "fedinvest_days" / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"

    def _store_day(self, day: pd.Timestamp, frame: pd.DataFrame) -> None:
        if self._cache_bytes is None:
            self._cache_bytes = sum(p.stat().st_size for p in (cache_dir() / self.id).rglob("*") if p.is_file())
        if self._cache_bytes > CACHE_BUDGET_BYTES:
            return                                  # over budget: keep working from the network, write nothing more
        path = self._day_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
        self._cache_bytes += path.stat().st_size

    def prices(self, date: Any, refresh: bool = False) -> pd.DataFrame:
        """Every security FedInvest priced on one date: cusip, security_type (BILL/NOTE/BOND/TIPS/FRN), rate (percent), maturity,
        call_date, buy, sell, eod (clean, per 100 face; NaN where the form shows no price). Empty on weekends and holidays.
        Only days whose END OF DAY prices have been published are cached."""
        day = _day(date)
        key = f"{day:%Y%m%d}"
        if day.weekday() >= 5:
            return _parse_day("")
        if not refresh:
            if key in self._days:
                return self._days[key]
            if self._day_path(day).is_file():
                self._days[key] = pd.read_parquet(self._day_path(day))
                return self._days[key]
        frame = self._download_day(day)
        age_days = (_day(pd.Timestamp.now(tz="UTC")) - day).days
        if frame["eod"].notna().any() or (frame.empty and age_days >= 4):     # final: closing prices are out, or a long-past holiday
            self._store_day(day, frame)
            if len(self._days) >= 800:
                self._days.pop(next(iter(self._days)))
            self._days[key] = frame
        return frame

    def _is_cached(self, day: pd.Timestamp) -> bool:
        return day.weekday() >= 5 or f"{day:%Y%m%d}" in self._days or self._day_path(day).is_file()

    # ---- reference data -----------------------------------------------------------------------------------------
    def securities(self, refresh: bool = False) -> pd.DataFrame:
        """Fiscal Data auction records (one row per auction, reopenings included) for everything maturing from 2008 on:
        cusip, security_type, original_security_term, auction_date, issue_date, maturity_date, int_rate, reopening, dated_date,
        first_int_payment_date, tips, frn. Cached for a week."""
        path = cache_dir() / self.id / "reference" / "auctions.parquet"
        if refresh and time.monotonic() - self._reference_downloaded < 600 and self._reference is not None:
            refresh = False                         # already taken from the network in the last ten minutes
        if self._reference is None and not refresh and path.is_file() and time.time() - path.stat().st_mtime < REFERENCE_MAX_AGE_S:
            self._reference = pd.read_parquet(path)
        if self._reference is None or refresh:
            rows, page, pages = [], 1, 1
            while page <= pages:
                answer = self.http.get_json(AUCTIONS_URL, params={"fields": _REF_FIELDS, "filter": "maturity_date:gte:2008-01-01", "sort": "auction_date",
                                                                  "page[size]": 10000, "page[number]": page})
                rows.extend(answer["data"])
                pages, page = int(answer["meta"]["total-pages"]), page + 1
            raw = pd.DataFrame(rows).replace("null", None)
            frame = pd.DataFrame({c: raw[c].astype(str) for c in ("cusip", "security_type", "security_term", "original_security_term")})
            for column in ("auction_date", "issue_date", "maturity_date", "dated_date", "first_int_payment_date"):
                frame[column] = pd.to_datetime(raw[column], errors="coerce")
            frame["int_rate"] = pd.to_numeric(raw["int_rate"], errors="coerce").astype(float)
            frame["reopening"] = (raw["reopening"] == "Yes").to_numpy()
            frame["tips"] = (raw["inflation_index_security"] == "Yes").to_numpy()
            frame["frn"] = (raw["floating_rate"] == "Yes").to_numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            self._reference, self._reference_downloaded = frame, time.monotonic()
        return self._reference

    def security(self, cusip: str) -> dict[str, Any]:
        """Reference facts for one CUSIP from its auction records (the first issue; reopenings counted)."""
        if not _CUSIP.match(cusip):
            raise KeyError(f"unknown us_treasury symbol {cusip!r}; use a 9-character CUSIP, PAR_CURVE, REAL_CURVE, PAR_<tenor> or REAL_<tenor>")
        rows = self.securities()
        rows = rows[rows["cusip"] == cusip].sort_values("issue_date")
        if rows.empty:
            raise KeyError(f"Fiscal Data lists no Treasury auction for CUSIP {cusip} (securities maturing before 2008 are not covered)")
        first = rows.iloc[0]
        kind = "TIPS" if first["tips"] else "FRN" if first["frn"] else str(first["security_type"]).upper()
        coupon = rows["int_rate"].dropna()
        return {"cusip": cusip, "security_type": kind, "coupon": float(coupon.iloc[0]) if len(coupon) else (0.0 if kind == "BILL" else None),
                "maturity": first["maturity_date"], "issue_date": first["issue_date"], "auction_date": rows["auction_date"].min(),
                "dated_date": first["dated_date"], "first_coupon_date": first["first_int_payment_date"],
                "original_term": str(first["original_security_term"]), "reopenings": int(rows["reopening"].sum())}

    # ---- instruments ----------------------------------------------------------------------------------------------
    def _bond(self, cusip: str, kind: str, coupon: float | None, maturity: pd.Timestamp, facts: dict[str, Any] | None) -> Instrument:
        iso = lambda d: None if d is None or pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"   # noqa: E731
        title = {"BILL": "Bill", "NOTE": "Note", "BOND": "Bond", "TIPS": "TIPS", "FRN": "Floating Rate Note"}.get(kind, kind)
        rate = "" if kind == "BILL" or coupon is None else f" {coupon:.3f}%"
        facts = facts or {}
        return Instrument(self.id, cusip, MarketType.BOND, name=f"US Treasury {title}{rate} due {iso(maturity)}", base=cusip, quote="USD", multiplier=1.0,
                          tick_size=1.0 / 256.0, lot_size=1.0, min_notional=100.0, expiry=iso(maturity), settlement="physical", tradable=True,
                          meta={"security_type": kind, "coupon_rate": coupon, "maturity_date": iso(maturity), "issue_date": iso(facts.get("issue_date")),
                                "first_auction_date": iso(facts.get("auction_date")), "dated_date": iso(facts.get("dated_date")),
                                "first_coupon_date": iso(facts.get("first_coupon_date")), "original_term": facts.get("original_term"),
                                "reopenings": facts.get("reopenings"), "coupon_frequency": 0 if kind == "BILL" else 2, "day_count": "actual/actual",
                                "quote": "clean price per 100 face; one unit = 100 face, the minimum denomination (tick: 1/256 is the finest usual increment)",
                                "regular_settlement": "T+1", "adjusted": False,
                                "total_return": "columns accrued / coupon_paid / total_return / close_tr" if kind in ("BILL", "NOTE", "BOND")
                                                else "not modelled (inflation accretion / floating coupon)"})

    def instrument(self, symbol: str) -> Instrument:
        if symbol in _CURVES:
            real = symbol == "REAL_CURVE"
            return Instrument(self.id, symbol, MarketType.RATE, name=f"Treasury {'real (TIPS)' if real else 'par'} yield curve", quote="percent",
                              settlement="none", tradable=False, meta={"tenors": list(REAL_TENORS if real else PAR_TENORS), "kind": "curve", "unit": "percent per year"})
        family, _, tenor = symbol.partition("_")
        if family in ("PAR", "REAL") and tenor in (PAR_TENORS if family == "PAR" else REAL_TENORS):
            return Instrument(self.id, symbol, MarketType.RATE, name=f"Treasury {'real' if family == 'REAL' else 'par'} yield, {tenor} constant maturity",
                              quote="percent", settlement="none", tradable=False,
                              meta={"tenor": tenor, "unit": "percent per year, semi-annual bond-equivalent",
                                    "note": "a fitted curve point, not a security: trade it through a note of that maturity"})
        facts = self.security(symbol)
        return self._bond(symbol, facts["security_type"], facts["coupon"], facts["maturity"], facts)

    def list_instruments(self, date: Any = None, **_: Any) -> list[Instrument]:
        """With `date`: every security FedInvest priced on that date (all outstanding bills, notes, bonds, TIPS and FRNs; one
        request), plus the curve series. Without it: a curated set - the curves, their tenors and the notes and bonds that are
        on the run today according to the auction records."""
        curves = [self.instrument(s) for s in (*_CURVES, *(f"PAR_{t}" for t in PAR_TENORS), *(f"REAL_{t}" for t in REAL_TENORS))]
        reference = self.securities()
        if date is None:
            today = _day(pd.Timestamp.now(tz="UTC"))
            live = reference[~reference["reopening"] & ~reference["tips"] & ~reference["frn"] & reference["security_type"].isin(["Note", "Bond"])
                             & reference["original_security_term"].isin(STANDARD_TERMS) & (reference["issue_date"] <= today)].sort_values("issue_date")
            return curves + [self.instrument(c) for c in live.groupby("original_security_term")["cusip"].last() if _CUSIP.match(c)]
        known = set(reference["cusip"])
        table = self.prices(date).dropna(subset=["eod"])
        return curves + [self._bond(r.cusip, r.security_type, None if pd.isna(r.rate) else float(r.rate), r.maturity,
                                    self.security(r.cusip) if r.cusip in known else None) for r in table.itertuples()]

    # ---- point-in-time selection ------------------------------------------------------------------------------
    def on_the_run(self, date: Any, term: str = "10-Year") -> str:
        """CUSIP of the most recently ISSUED nominal note/bond of an original term ("2-Year" ... "30-Year") that FedInvest priced on
        `date`. Uses only auctions held and securities issued on or before `date`."""
        day = _day(date)
        reference = self.securities()
        priced = set(self.prices(day).dropna(subset=["eod"])["cusip"])
        rows = reference[(reference["original_security_term"] == term) & ~reference["reopening"] & ~reference["tips"] & ~reference["frn"]
                         & reference["security_type"].isin(["Note", "Bond"]) & (reference["auction_date"] <= day) & (reference["issue_date"] <= day)
                         & reference["cusip"].isin(priced)].sort_values("issue_date")
        if rows.empty:
            raise LookupError(f"no {term} Treasury priced by FedInvest on {day.date()} (a holiday, or before the data starts?)")
        return str(rows["cusip"].iloc[-1])

    def nearest_to_tenor(self, date: Any, years: float, security_types: tuple[str, ...] = ("NOTE", "BOND")) -> str:
        """CUSIP of the security priced on `date` whose maturity is closest to `date` + `years` (nominal notes and bonds by default).
        Needs only that date's price table."""
        day = _day(date)
        table = self.prices(day).dropna(subset=["eod", "maturity"])
        table = table[table["security_type"].isin(security_types)]
        if table.empty:
            raise LookupError(f"FedInvest priced no {'/'.join(security_types)} on {day.date()}")
        gap = (table["maturity"] - (day + pd.Timedelta(days=round(365.25 * years)))).abs()
        return str(table.loc[gap.idxmin(), "cusip"])

    # ---- data -----------------------------------------------------------------------------------------------------
    def history(self, symbol: str, kind: DataKind | str = DataKind.BARS, start: Any = None, end: Any = None, interval: str = "1d",
                refresh: bool = False) -> pd.DataFrame:
        """As the base class; `refresh=True` also bypasses this adapter's own per-date cache, so `verify()` really hits the source."""
        self._refresh = bool(refresh)
        try:
            return super().history(symbol, kind, start, end, interval, refresh)
        finally:
            self._refresh = False

    def _curve(self, family: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        today = pd.Timestamp.now(tz="UTC").normalize()
        end = today if end is None else min(end, today)
        first_year = max(_CURVE_START[family], start.year) if start is not None else _CURVE_START[family]
        frames = []
        for year in range(first_year, (end - pd.Timedelta(seconds=1)).year + 1):
            raw = pd.read_csv(io.StringIO(self.http.get_text(RATES_URL.format(year=year, kind=_CURVES[f"{family}_CURVE"]))), dtype=str)
            if raw.empty or "Date" not in raw.columns:
                continue
            columns = {}
            for name in raw.columns[1:]:
                match = re.match(r"^\s*([\d.]+)\s*(mo|month|yr|year)", name, flags=re.I)
                if match:
                    columns[f"{match.group(1)}{'M' if match.group(2).lower().startswith('mo') else 'Y'}"] = pd.to_numeric(raw[name], errors="coerce").astype(float).to_numpy()
            frames.append(pd.DataFrame(columns, index=pd.DatetimeIndex(pd.to_datetime(raw["Date"], format="%m/%d/%Y")).tz_localize("UTC").rename("ts")))
        if not frames:
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="ts"))
        curve = pd.concat(frames).sort_index()
        curve = curve[sorted(curve.columns, key=_tenor_months)]
        lower = start if start is not None else curve.index[0]
        return curve[(curve.index >= lower) & (curve.index < end)]

    def _security_bars(self, cusip: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        facts = self.security(cusip)
        today = _day(pd.Timestamp.now(tz="UTC"))
        maturity, payment = _day(facts["maturity"]), redemption_payment_date(facts["maturity"])
        first = max(_day(FIRST_PRICE_DATE), _day(facts["issue_date"]), _day(start) if start is not None else _day(FIRST_PRICE_DATE))
        stop = min(today, _day(end) if end is not None else today)                    # exclusive
        days = [d for d in pd.bdate_range(first, stop - pd.Timedelta(days=1)) if d < payment] if stop > first else []
        new = [d for d in days if self._refresh or not self._is_cached(d)]
        if len(new) > self.max_new_dates:
            raise ValueError(f"{cusip}: this window needs {len(new)} new FedInvest requests (one per date); the adapter makes at most {self.max_new_dates} "
                             "per fetch to stay polite. Ask for a shorter window, or build the cache up in steps.")
        rows = []
        for d in days:
            table = self.prices(d, refresh=self._refresh)
            hit = table[(table["cusip"] == cusip) & table["eod"].notna()]
            if len(hit):
                rows.append((_utc(d), float(hit["eod"].iloc[0]), float(hit["buy"].iloc[0]), float(hit["sell"].iloc[0]), True, False))
        if facts["security_type"] != "TIPS" and first <= payment < stop:          # TIPS redeem at 100 x an index ratio this adapter does not have
            rows.append((_utc(payment), 100.0, np.nan, np.nan, False, True))
        frame = pd.DataFrame(rows, columns=["ts", "close", "buy", "sell", "eod_only", "redemption"]).set_index("ts")
        frame.index = pd.DatetimeIndex(frame.index, tz="UTC", name="ts") if len(frame) else pd.DatetimeIndex([], tz="UTC", name="ts")
        frame["open"] = frame["high"] = frame["low"] = frame["close"]
        frame["volume"] = 0.0
        if facts["security_type"] in ("BILL", "NOTE", "BOND") and facts["coupon"] is not None and len(frame):
            frame = frame.join(total_return_frame(frame["close"], facts["coupon"], maturity))
        else:
            for column in ("accrued", "coupon_paid", "total_return", "close_tr"):
                frame[column] = np.nan
        return frame[_BAR_COLUMNS]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("us_treasury serves daily data only")
        family, _, tenor = symbol.partition("_")
        if symbol in _CURVES or (family in ("PAR", "REAL") and tenor in (PAR_TENORS if family == "PAR" else REAL_TENORS)):
            curve = self._curve(family, start, end)
            if symbol in _CURVES:
                if kind is not DataKind.CURVE:
                    raise ValueError(f"{symbol} is a whole curve: ask for kind='curve' (or for one tenor such as PAR_10Y as bars)")
                frame = curve
            else:
                series = curve[tenor].dropna() if tenor in curve.columns else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC", name="ts"))
                frame = series.to_frame(tenor) if kind is DataKind.CURVE else pd.DataFrame({"open": series, "high": series, "low": series, "close": series, "volume": 0.0})
            frame.attrs["allow_nonpositive"] = True       # yields: real yields are often negative and short par yields have printed 0.00
            return frame
        if kind is not DataKind.BARS:
            raise ValueError(f"{symbol}: securities are served as bars; curves are PAR_CURVE / REAL_CURVE")
        return self._security_bars(symbol, start, end)

    # ---- frictions ------------------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument, on_the_run: bool = False, as_of: Any = None) -> CostModel:
        """Retail-size trade through a broker. The spread depends on the time to maturity, measured from `as_of` if given and from
        the issue date otherwise (the longest, so the widest, it can be). `on_the_run=False` (the default) is the conservative case."""
        if not instrument.tradable:
            return CostModel(notes="Reference series (a fitted yield): not tradable, so no costs apply.")
        kind = instrument.meta.get("security_type", "NOTE")
        origin = as_of if as_of is not None else instrument.meta.get("issue_date")
        years = (pd.Timestamp(instrument.expiry) - _day(origin)).days / 365.25 if origin else 30.0
        if kind == "BILL":
            spread = max(0.01 * years, 0.001)             # about 1 bp of yield
        elif kind == "TIPS":
            spread = 2.0 / 32.0
        else:
            spread = 1.0 / 128.0 if years <= 3.5 else 1.0 / 64.0 if years <= 10.5 else 1.0 / 32.0
        if not on_the_run:
            spread *= OFF_THE_RUN_SPREAD_MULTIPLE
        return CostModel(
            fee_fn=_ibkr_treasury_fee, min_fee=5.0, half_spread_abs=spread / 2.0, settlement="T+1",
            notes="PUBLISHED: Interactive Brokers charges 0.002 % of face value on the first USD 1,000,000 of a Treasury order and 0.0001 % above, minimum "
                  "USD 5.00 (schedule read 2026-11-20). ASSUMPTIONS: the quoted spread, in price points per 100 face - on-the-run notes 1/128 up to "
                  "about 3 years and 1/64 up to 10 years (the range dealers and the NY Fed study report), 1/32 for longer bonds, about 1 bp of yield for "
                  f"bills, 2/32 for TIPS; off-the-run securities (the default) {OFF_THE_RUN_SPREAD_MULTIPLE:g}x wider. FedInvest's own buy/sell prices "
                  "differ by 1/64 on the on-the-run 10-year, which is consistent but is not a dealer quote. No market impact or liquidity cap can be "
                  "applied (the source has no volume): fine for retail size, wrong for size. Short borrow / repo financing is NOT modelled.",
            sources=(IBKR_FEES_URL, "https://www.newyorkfed.org/research/epr/03v09n3/0309flem.html", "https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate"))
