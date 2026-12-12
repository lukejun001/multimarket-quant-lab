"""ForecastEx (Interactive Brokers' CFTC-regulated event-contract exchange) — public daily CSV files, no key.

Source: the exchange's public S3 bucket, `https://forecastex-public-data.s3.amazonaws.com/prices/daily_prices_YYYYMMDD.csv`
(the same bytes `https://forecastex.com/api/download?type=prices&date=YYYYMMDD` serves). Verified from the US on
2026-11-20. One file per calendar day from 2024-08-01; each has ONE ROW PER CONTRACT SIDE (YES and NO are separate
instruments on this exchange) with:

    event_contract, subtype (YES|NO), expiration_date, date, start_price, high_price, low_price, end_price,
    settlement_price, pair_quantity, open_interest, vwap

What those fields are (checked against the exchange's separate matched-pair tape, `pairs/pairs_YYYYMMDD.csv`):
  * A "trading day" D runs from 16:15 US Central on D-1 to 16:15 Central on D. `start/high/low/end` are the first,
    highest, lowest and last matched price of that side during the day; `pair_quantity` is the number of YES/NO pairs
    matched (identical on both sides); `vwap` the quantity-weighted price; `open_interest` the pairs outstanding.
  * On a day with no match, the exchange carries the previous `end_price` forward (`pair_quantity` 0, and
    `high/low` 0.00 in 2024 files). Contracts that have never traded show 0.00 everywhere (about 73 % of 2024 rows).
  * On the day the contract resolves, `settlement_price` is 1.00 or 0.00 (YES + NO = 1.00) and `open_interest` 0.
    That row is in the file dated the expiration day, or the next day for evening expirations; the contract then
    disappears from the files.

How this adapter turns that into the canonical shapes:
  * `DataKind.BARS` (daily, one side of one contract; symbol `FF_091924_4.875` = YES side, `FF_091924_4.875-NO` = NO):
    open/high/low/close = start/high/low/end of the day's matched pairs, volume = `pair_quantity`. ONLY DAYS WITH A
    REAL MATCH are returned — the exchange's carried-forward rows are dropped, so an untraded day is a gap. The final
    bar is the resolution day: its close is the published settlement value (1.0, or 0.0001 standing for 0.00 because a
    canonical bar must be positive; the true value is in the `settlement_price` column and `settled` is True). If
    nothing traded on the resolution day, that bar is open = high = low = close = settlement value with volume 0.
  * `DataKind.EVENTS` (symbol = product code, e.g. `FF`; `FF@3` changes the horizon): one row per settled contract
    SIDE whose settlement row is dated in [start, end). `price` is that side's `end_price` in the file dated
    `ENTRY_DAYS_BEFORE` (7) calendar days before the settlement file — the exchange's closing price that day, which is
    a carried-forward last match when `entry_volume` is 0 (filter on it for a price that really printed). `payoff` is
    the side's settlement value. Both sides are listed because nothing can be sold short here: to oppose YES you buy NO.

Pricing regimes (measured in the pair files, not assumed): through the 2026-04-30 trading day every matched pair
cost YES + NO = $1.01 (the exchange's cent was inside the prices); from 2026-05-01 pairs sum to $1.00 and the fee
schedule charges an explicit $0.01 per contract to each side.

Limits: no order book or quote history exists (prices are matched pairs only), files are whole-market (a contract's
history costs one file per day; files grow from ~20 KB in 2024 to ~2.5 MB in 2026), so windows are capped at 370 days.
"""
from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, Verification, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BUCKET = "https://forecastex-public-data.s3.amazonaws.com"
FIRST_DAY = pd.Timestamp("2024-08-01")
EXPLICIT_FEE_FROM = pd.Timestamp("2026-05-01")      # first trading day on which matched pairs sum to $1.00
ENTRY_DAYS_BEFORE = 7
SETTLED_ZERO = 1e-4                                 # a bar's stand-in for a $0.00 settlement (bars must be positive)
MAX_WINDOW_DAYS = 370
_CLOSE = pd.Timedelta(hours=16, minutes=15)         # the trading day ends 16:15 America/Chicago
_COLUMNS = ("event_contract", "subtype", "expiration_date", "date", "start_price", "high_price", "low_price", "end_price",
            "settlement_price", "pair_quantity", "open_interest", "vwap")


def _split(symbol: str) -> tuple[str, str]:
    """('FF_091924_4.875', 'YES') from 'FF_091924_4.875', '...-YES' or '...-NO'."""
    for side in ("YES", "NO"):
        if symbol.upper().endswith("-" + side):
            return symbol[: -len(side) - 1], side
    return symbol, "YES"


def _parts(contract: str) -> tuple[str, str, str]:
    product, _, rest = contract.partition("_")
    code, _, threshold = rest.partition("_")
    return product, code, threshold


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _guess_days(code: str) -> list[pd.Timestamp]:
    """Days on which a contract with this expiry code was probably listed (to find its metadata in few requests)."""
    try:
        if re.fullmatch(r"\d{6}(\d{2})?", code):                       # MMDDYY[HH]
            day = pd.Timestamp(year=2000 + int(code[4:6]), month=int(code[:2]), day=int(code[2:4]))
            return [day - pd.Timedelta(days=d) for d in (2, 1, 10)]
        if re.fullmatch(r"\d{4}", code):                               # MMYY: data for that month, released the next
            day = pd.Timestamp(year=2000 + int(code[2:]), month=int(code[:2]), day=1)
            return [day + pd.Timedelta(days=d) for d in (14, -5, 40)]
        if re.fullmatch(r"Q[1-4]\d{2}", code):                         # QnYY
            day = pd.Timestamp(year=2000 + int(code[2:]), month=3 * int(code[1]), day=1)
            return [day + pd.Timedelta(days=d) for d in (20, -10, 50)]
    except ValueError:
        pass
    return []


@register
class ForecastEx(MarketAdapter):
    id = "forecastex"
    name = "ForecastEx event contracts (IBKR) — public daily files"
    market_types = (MarketType.PREDICTION,)
    source_url = f"{BUCKET}/prices/"
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.EVENTS)
    intervals = ("1d",)
    trading_days = 365.0            # a file is published for every calendar day
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.PREDICTION: (
        "daily matched-pair prices only (first/high/low/last, pair count, open interest, settlement); no order book or quote "
        "history, so spreads are an assumption; most contracts trade on few days (untraded days are gaps); data starts 2024-08-01; "
        "a contract's history needs one whole-market file per day, so windows are capped at 370 days; incentive coupons are not modelled")}
    verify_spec = (
        {"symbol": "FF_091924_4.875", "kind": "bars", "interval": "1d", "start": "2024-08-19", "end": "2024-09-20", "min_rows": 15},
        {"symbol": "FF", "kind": "events", "interval": "1d", "start": "2024-09-01", "end": "2024-11-10", "min_rows": 10},
    )
    research_universes = {
        "fomc_sep_2024": {"symbols": ["FF_091924_4.875", "FF_091924_4.875-NO", "FF_091924_5.125-NO"], "interval": "1d",
                          "start": "2024-08-05", "end": "2024-09-20"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.15)
        self._days: dict[str, pd.DataFrame | None] = {}      # in-process memo of parsed day files (never written to disk)
        self._products: dict[str, dict[str, str]] | None = None

    # ---- day files ----------------------------------------------------------------------------------------
    @staticmethod
    def _today() -> pd.Timestamp:
        return pd.Timestamp.now(tz="America/Chicago").tz_localize(None).normalize()

    def _day(self, day: pd.Timestamp) -> pd.DataFrame | None:
        """The parsed price file for one trading day, or None if the exchange published none (a gap stays a gap)."""
        day = pd.Timestamp(day).normalize()
        key = day.strftime("%Y%m%d")
        if key in self._days:
            return self._days[key]
        if day < FIRST_DAY or day > self._today():
            return None
        try:
            raw = self.http.get_bytes(f"{BUCKET}/prices/daily_prices_{key}.csv")
        except HttpError as exc:
            if exc.status in (403, 404):
                self._days[key] = None
                return None
            raise
        frame = pd.read_csv(io.BytesIO(raw), dtype={"event_contract": str, "subtype": str, "expiration_date": str, "date": str})
        missing = [c for c in _COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"forecastex: {key} file lacks columns {missing}")
        frame = frame[(frame["date"] == day.strftime("%Y-%m-%d")) & frame["subtype"].isin(["YES", "NO"])]
        frame = frame.drop_duplicates(["event_contract", "subtype"], keep="last").set_index(["event_contract", "subtype"]).sort_index()
        if len(self._days) >= 400:
            self._days.pop(next(iter(self._days)))
        self._days[key] = frame
        return frame

    @staticmethod
    def _settlement(day_frame: pd.DataFrame, contract: str, day: pd.Timestamp) -> float | None:
        """The YES settlement value (1.0 / 0.0) if this day's file carries the contract's resolution, else None."""
        try:
            yes, no = day_frame.loc[(contract, "YES")], day_frame.loc[(contract, "NO")]
        except KeyError:
            return None
        if day.strftime("%Y-%m-%d") < str(yes["expiration_date"])[:10]:
            return None
        y, n = yes["settlement_price"], no["settlement_price"]
        if y in (0.0, 1.0) and n in (0.0, 1.0) and y + n == 1.0:
            return float(y)
        return None

    def _product_names(self) -> dict[str, dict[str, str]]:
        """Product names and categories from the exchange's daily summary (one small file)."""
        if self._products is None:
            self._products = {}
            for back in (1, 2, 3):
                key = (self._today() - pd.Timedelta(days=back)).strftime("%Y%m%d")
                try:
                    table = pd.read_csv(io.BytesIO(self.http.get_bytes(f"{BUCKET}/daily_summary/summary_{key}.csv")), dtype=str)
                except HttpError:
                    continue
                self._products = {r.product_id: {"name": r.product_name, "category": r.product_category} for r in table.itertuples()}
                break
        return self._products

    # ---- instruments --------------------------------------------------------------------------------------
    def _build(self, contract: str, side: str, row: pd.Series, outcome: float | None, names: bool = True) -> Instrument:
        product, code, threshold = _parts(contract)
        info = self._product_names().get(product, {}) if names else {}
        expiry = pd.Timestamp(row["expiration_date"])
        regime = "explicit_fee" if expiry.tz_localize(None) >= EXPLICIT_FEE_FROM else "fee_inside_price"
        payoff = None if outcome is None else (outcome if side == "YES" else 1.0 - outcome)
        return Instrument(
            adapter=self.id, symbol=contract if side == "YES" else f"{contract}-NO", market_type=MarketType.PREDICTION,
            name=f"{info.get('name', product)} {code} {threshold} ({side})", base=f"{contract}-{side}", quote="USD", multiplier=1.0,
            tick_size=0.01, lot_size=1.0, expiry=expiry.isoformat(), strike=_number(threshold), underlying=product, settlement="binary",
            meta={"product": product, "product_name": info.get("name"), "category": info.get("category"), "expiry_code": code,
                  "threshold": threshold, "side": side, "fee_regime": regime, "settled": outcome is not None,
                  "yes_outcome": outcome, "payoff": payoff, "open_interest": int(row["open_interest"]),
                  "last_price": float(row["end_price"]) or None, "as_of": str(row["date"])})

    def instrument(self, symbol: str) -> Instrument:
        """Metadata read from the exchange's files: expiration, strike/threshold, side, and the settlement outcome once
        published. The contract is located from days already in memory, else by probing a few days implied by its
        expiry code, else the latest file."""
        contract, side = _split(symbol)
        found: tuple[pd.Timestamp, pd.Series] | None = None
        for key in sorted((k for k, f in self._days.items() if f is not None and (contract, side) in f.index), reverse=True)[:1]:
            found = (pd.Timestamp(key), self._days[key].loc[(contract, side)])
        if found is None:
            today = self._today()
            probes = [d for d in _guess_days(_parts(contract)[1]) if FIRST_DAY <= d < today] + [today - pd.Timedelta(days=1), today - pd.Timedelta(days=2)]
            for day in probes:
                frame = self._day(day)
                if frame is not None and (contract, side) in frame.index:
                    found = (day, frame.loc[(contract, side)])
                    break
        if found is None:
            raise KeyError(f"forecastex: contract {contract!r} not found in the day files probed")
        day, row = found
        outcome = None
        expiry_day = pd.Timestamp(str(row["expiration_date"])[:10])
        if expiry_day <= self._today():
            for candidate in (expiry_day, expiry_day + pd.Timedelta(days=1)):
                frame = self._day(candidate)
                outcome = None if frame is None else self._settlement(frame, contract, candidate)
                if outcome is not None:
                    break
        return self._build(contract, side, row, outcome)

    def list_instruments(self, all: bool = False, date: Any = None, product: str | None = None, **_: Any) -> list[Instrument]:
        """A curated liquid set by default: the 25 contracts (YES side) with the most pairs matched on the latest
        published day (or on `date`). `all=True` lists both sides of every priced contract that day; `product`
        filters by product code. Settlement outcomes are not looked up here (use `instrument`)."""
        day = pd.Timestamp(date).normalize() if date is not None else None
        frame = self._day(day) if day is not None else None
        if day is None:
            for back in (1, 2, 3):
                day = self._today() - pd.Timedelta(days=back)
                frame = self._day(day)
                if frame is not None:
                    break
        if frame is None:
            return []
        rows = frame[frame["end_price"] > 0].reset_index()
        if product:
            rows = rows[rows["event_contract"].str.split("_").str[0] == product]
        if not all:
            rows = rows[(rows["subtype"] == "YES") & (rows["pair_quantity"] > 0)].sort_values("pair_quantity", ascending=False).head(25)
        return [self._build(r["event_contract"], r["subtype"], r, self._settlement(frame, r["event_contract"], day)) for _, r in rows.iterrows()]

    # ---- data ---------------------------------------------------------------------------------------------
    def _window(self, start: pd.Timestamp | None, end: pd.Timestamp | None, default_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        last = self._today() + pd.Timedelta(days=1)
        stop = min(end.tz_localize(None).normalize() if end is not None else last, last)
        first = max(start.tz_localize(None).normalize() if start is not None else stop - pd.Timedelta(days=default_days), FIRST_DAY)
        if (stop - first).days > MAX_WINDOW_DAYS:
            raise ValueError(f"forecastex: window of {(stop - first).days} days exceeds {MAX_WINDOW_DAYS} (one whole-market file is downloaded per day)")
        return first, stop

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if DataKind(kind) is DataKind.EVENTS:
            return self._events(symbol, start, end)
        if interval != "1d":
            raise ValueError("forecastex publishes daily files only: interval must be '1d'")
        return self._bars(symbol, start, end)

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        """Daily bars for one contract side over file dates in [start, end) (default: the 90 days before `end`)."""
        contract, side = _split(symbol)
        first, stop = self._window(start, end, 90)
        rows: list[dict[str, Any]] = []
        stamps: list[pd.Timestamp] = []
        for day in pd.date_range(first, stop - pd.Timedelta(days=1), freq="D"):
            frame = self._day(day)
            if frame is None or (contract, side) not in frame.index:
                continue
            row = frame.loc[(contract, side)]
            outcome = self._settlement(frame, contract, day)
            traded = int(row["pair_quantity"]) > 0 and float(row["end_price"]) > 0
            if outcome is None and not traded:
                continue                                           # carried-forward or never-priced row: not a bar
            record = {"open": float(row["start_price"]), "high": float(row["high_price"]), "low": float(row["low_price"]),
                      "close": float(row["end_price"]), "volume": float(row["pair_quantity"]), "vwap": float(row["vwap"]),
                      "open_interest": float(row["open_interest"]), "settlement_price": float(row["settlement_price"]), "settled": False}
            if outcome is not None:
                payoff = outcome if side == "YES" else 1.0 - outcome
                close = payoff if payoff > 0 else SETTLED_ZERO
                if traded:
                    record.update(close=close, high=max(record["high"], close), low=min(record["low"], close))
                else:
                    record.update(open=close, high=close, low=close, close=close, volume=0.0, vwap=0.0)
                record.update(settlement_price=payoff, settled=True)
            rows.append(record)
            stamps.append(day)
            if outcome is not None:
                break                                              # the contract leaves the files after it resolves
        columns = ["open", "high", "low", "close", "volume", "vwap", "open_interest", "settlement_price", "settled"]
        return pd.DataFrame(rows, columns=columns, index=to_utc_index([d.strftime("%Y-%m-%d") for d in stamps]))

    def _events(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        """Settled contract sides of one product (`FF`, or `FF@3` for a 3-day horizon) whose settlement file is dated in [start, end)."""
        product, _, horizon_text = symbol.partition("@")
        horizon = int(horizon_text) if horizon_text else ENTRY_DAYS_BEFORE
        if horizon < 1:
            raise ValueError("the entry horizon must be at least 1 day before settlement")
        first, stop = self._window(start, end, 90)
        # 1. Which contracts of this product expire in the window: sample files often enough that any contract already
        #    listed `horizon` days before it settles is seen at least once.
        expiring: dict[str, pd.Timestamp] = {}
        day, step = first - pd.Timedelta(days=1), pd.Timedelta(days=min(horizon, 7))
        while day < stop:
            frame = self._day(day)
            if frame is not None:
                yes = frame.xs("YES", level="subtype")
                yes = yes[yes.index.str.split("_").str[0] == product]
                for contract, expiration in yes["expiration_date"].items():
                    expiry_day = pd.Timestamp(str(expiration)[:10])
                    if first - pd.Timedelta(days=1) <= expiry_day < stop:
                        expiring[contract] = expiry_day
            day += step
        # 2. Settlement (file of the expiration day, else the next) and 3. the entry price `horizon` days earlier.
        rows: list[dict[str, Any]] = []
        for contract, expiry_day in sorted(expiring.items(), key=lambda kv: (kv[1], kv[0])):
            settled_on, outcome = None, None
            for candidate in (expiry_day, expiry_day + pd.Timedelta(days=1)):
                frame = self._day(candidate)
                outcome = None if frame is None else self._settlement(frame, contract, candidate)
                if outcome is not None:
                    settled_on = candidate
                    break
            if settled_on is None or not first <= settled_on < stop:
                continue
            entry_day = settled_on - pd.Timedelta(days=horizon)
            entry = self._day(entry_day)
            if entry is None or (contract, "YES") not in entry.index or (contract, "NO") not in entry.index:
                continue                                           # not listed yet at the horizon
            _, code, threshold = _parts(contract)
            for side in ("YES", "NO"):
                row, other = entry.loc[(contract, side)], entry.loc[(contract, "NO" if side == "YES" else "YES")]
                price = float(row["end_price"])
                if not 0.0 < price < 1.0:
                    continue                                       # never priced
                rows.append({
                    "event_id": f"{contract}-{side}", "contract": contract, "product": product, "side_name": side, "expiry_code": code,
                    "threshold": threshold,
                    "entry_ts": (entry_day + _CLOSE).tz_localize("America/Chicago").tz_convert("UTC"),
                    "settle_ts": pd.Timestamp(row["expiration_date"]).tz_convert("UTC"),
                    "price": price, "payoff": outcome if side == "YES" else 1.0 - outcome,
                    "price_other_side": float(other["end_price"]), "entry_volume": float(row["pair_quantity"]),
                    "open_interest": float(row["open_interest"]), "horizon_days": horizon,
                    "entry_file": entry_day.strftime("%Y-%m-%d"), "settle_file": settled_on.strftime("%Y-%m-%d")})
        columns = ["event_id", "contract", "product", "side_name", "expiry_code", "threshold", "entry_ts", "settle_ts", "price", "payoff",
                   "price_other_side", "entry_volume", "open_interest", "horizon_days", "entry_file", "settle_file"]
        frame = pd.DataFrame(rows, columns=columns)
        if len(frame):
            frame = frame[frame["settle_ts"] > frame["entry_ts"]].sort_values(["settle_ts", "event_id"]).reset_index(drop=True)
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """No order book is published. This is the latest daily closing price widened by the assumed half-spread."""
        contract, side = _split(symbol)
        for back in (0, 1, 2, 3):
            day = self._today() - pd.Timedelta(days=back)
            frame = self._day(day)
            if frame is not None and (contract, side) in frame.index and float(frame.loc[(contract, side), "end_price"]) > 0:
                close = float(frame.loc[(contract, side), "end_price"])
                return {"bid": max(close - 0.01, 0.01), "ask": min(close + 0.01, 0.99), "ts": day.strftime("%Y-%m-%d"), "source": "last_bar"}
        raise KeyError(f"forecastex: no recent price for {symbol!r}")

    def verify(self) -> Verification:
        self._days.clear()                                         # verification must download the files again
        return super().verify()

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        explicit = instrument.meta.get("fee_regime", "explicit_fee") == "explicit_fee"
        return CostModel(
            fee_per_unit=0.01 if explicit else 0.0,     # published: $0.01 per contract to each side at execution (from 2026-05-01)
            half_spread_bps=200.0,                      # ASSUMPTION: no quotes are published; one $0.01 tick at a 50-cent contract
            max_participation=0.10,                     # ASSUMPTION: at most 10 % of a day's matched pairs
            settlement="cash, no later than the day after expiration",
            notes=("Published facts: ForecastEx fee schedule = $0.01 per contract charged to both the Yes and No side at execution; "
                   "IBKR adds no commission on event contracts; prices move in $0.01 steps between $0.01 and $0.99; there is no selling "
                   "- a position is closed or opposed by buying the other side (use the '-NO' symbol; a negative weight on a YES series "
                   "is not executable here). Measured in the exchange's pair files: until the 2026-04-30 trading day every matched pair "
                   "cost YES + NO = $1.01, i.e. the exchange's cent was inside the published prices, so contracts expiring before "
                   "2026-05-01 carry no separate fee here; from 2026-05-01 pairs sum to $1.00 and the explicit fee applies. "
                   "Assumptions: half-spread and the participation cap (no book data exists). Not modelled: the monthly incentive "
                   "coupon paid on the closing value of positions (IBKR quotes 3.38 % APY in 2026-11), which is income, not a cost; "
                   "the 250,000-contract position accountability level."),
            sources=(f"{BUCKET}/regulatory/ForecastEx_Fee_Schedule.pdf", "https://forecastex.com/about/how-forecast-contracts-work",
                     "https://forecastex.com/faq", "https://forecasttrader.interactivebrokers.com/en/home.php", f"{BUCKET}/pairs/"))
