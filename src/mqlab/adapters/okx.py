"""OKX spot, perpetual swaps and dated futures — public REST API plus OKX's historical-data files, no key.

Sources (verified reachable from the US on 2026-11-21; data only — OKX does not offer derivatives to US persons):
  * `GET /api/v5/market/history-candles` — bars. 300 rows per request (the docs say 100), paged backwards with `after`.
    Depth is the listing itself at every interval tried: BTC-USDT spot 1d/1h/1m from 2018-01-11, BTC-USDT-SWAP 1h/1m
    from 2019-12-16 (UTC daily bars from 2020-01-01), SOL-USDT-SWAP from 2021-01-23. Daily and weekly bars are
    requested as `1Dutc`/`1Wutc`: OKX's plain `1D` bar starts at 16:00 UTC (midnight in Hong Kong).
  * `GET /api/v5/public/funding-rate-history` — only the last ~3 months of funding. Older funding comes from the
    monthly files `static.okx.com/cdn/okex/traderecords/swaprates/monthly/...`. Those are continuous from the
    2022-01-16 16:00 UTC settlement (an isolated 2021-09 file exists; 2021-10 to 2022-01-16 is missing). The two
    sources agree to the last digit where they overlap. Files from 2022 stamp settlements up to ~2 minutes late; such
    stamps are put on the scheduled hour. The settlement due 2022-12-18 16:00 UTC really happened at 18:54 (an
    outage) and is kept there, and the 2022-02-25 08:00 settlement is absent from the files (it stays a gap).
    BTC-USDT-SWAP: every 8 hours, 2023-01 to 2026-10 without a single gap.
  * `GET /api/v5/rubik/stat/contracts/open-interest-history` — open interest: about 1,000 daily points, 60 days hourly.
  * `GET /api/v5/public/instruments` — tick, lot, contract value and type, expiry. LIVE instruments only.

Contract value. A derivative's candle volume is in contracts. For a LINEAR contract one contract is `ctVal x ctMult`
of the base coin (0.01 BTC for BTC-USDT-SWAP): `Instrument.multiplier` is that number and `volume` stays in contracts,
so `volume x close x multiplier` is the traded value in quote currency (the API's own figure is kept as
`quote_volume`). For an INVERSE (coin-margined) contract one contract is a fixed 100 or 10 USD, so there is no constant
multiplier: `volume` is served in base coins (the API's `volCcy`), `multiplier` is 1, and the contract count is kept
in the `contracts` column.

Dated futures. Candles for a settled contract stay on the API for roughly two months, then it answers code 50047.
Older contracts are rebuilt from OKX's 1-minute "futureschain" candle files (one zip per contract family and
month, about 3.5 MB for BTC-USD), aggregated here to the requested interval; for a contract still on the API the
rebuilt daily bars equal the API's (checked on BTC-USD-260925). Bars with no trades are dropped. A future settles at
08:00 UTC on the index averaged over its final hour, so its last trade converges to that average, not to spot at 08:00.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

API = "https://www.okx.com/api/v5"
CDN = "https://static.okx.com/cdn/okex/traderecords"
_BAR = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1Dutc", "1w": "1Wutc"}
_STEP_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000}
_FREQ = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}
_OI_PERIOD = {"1d": "1Dutc", "1h": "1H"}
_SPOT = ("BTC-USDT", "ETH-USDT", "SOL-USDT", "XRP-USDT", "DOGE-USDT", "LTC-USDT")
_SWAPS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "XRP-USDT-SWAP", "DOGE-USDT-SWAP", "BTC-USD-SWAP")
_FUTURE_FAMILIES = ("BTC-USD", "ETH-USD")
_TIGHT = {"BTC", "ETH"}
_TYPES = {"SPOT": MarketType.CRYPTO_SPOT, "SWAP": MarketType.CRYPTO_PERP, "FUTURES": MarketType.CRYPTO_FUTURE}
_HK = pd.Timedelta(hours=8)                                    # OKX's files are cut on UTC+8 month boundaries
FUNDING_FILES_START = pd.Timestamp("2022-01-16T16:00", tz="UTC")   # first funding event in the 2022-01 file; continuous from here
_MAX_MEMBER_BYTES = 400_000_000
_US = "Data research only: OKX does not offer derivatives trading to US persons. Margin, liquidation and auto-deleveraging are not modelled. "


class OkxError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"okx error {code}: {message[:300]}")
        self.code = code


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _snap_to_hour(ms: int) -> int:
    """Funding files from 2022 stamp the settlement up to ~2 minutes late; put those on the scheduled hour. A stamp further
    off (the 2022-12-18 outage settled at 18:54 UTC) is a real delay and is kept as recorded."""
    hour = round(ms / 3_600_000) * 3_600_000
    return hour if abs(ms - hour) <= 300_000 else ms


def _inst_type(symbol: str) -> str:
    tail = symbol.rsplit("-", 1)[-1]
    return "SWAP" if tail == "SWAP" else "FUTURES" if re.fullmatch(r"\d{6}", tail) else "SPOT"


def _zip_table(raw: bytes) -> pd.DataFrame:
    """The single csv inside one of OKX's zips, read in memory."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members) != 1 or not members[0].filename.endswith(".csv") or members[0].file_size > _MAX_MEMBER_BYTES:
            raise ValueError(f"unexpected archive contents: {[(m.filename, m.file_size) for m in members][:5]}")
        return pd.read_csv(io.BytesIO(archive.read(members[0])), encoding_errors="replace")


@register
class Okx(MarketAdapter):
    id = "okx"
    name = "OKX spot, perpetual swaps and dated futures"
    market_types = (MarketType.CRYPTO_SPOT, MarketType.CRYPTO_PERP, MarketType.CRYPTO_FUTURE)
    source_url = API
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.FUNDING, DataKind.OPEN_INTEREST)
    intervals = tuple(_BAR)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {
        MarketType.CRYPTO_PERP: (
            _US + "Funding history starts 2022-01-16 (monthly files; the API itself holds ~3 months), so a swap backtest before then is "
            "charged no funding. Open-interest history is about 1,000 days daily and 60 days hourly. Inverse (coin-margined) swaps are "
            "treated as plain USD exposure: the PnL of the coin collateral is not modelled. The fee table is not machine-readable; "
            "base-tier fees are taken from OKX's help pages."),
        MarketType.CRYPTO_FUTURE: (
            _US + "The instruments endpoint lists live contracts only and the candle API drops a contract about two months after it "
            "settles. Older expired contracts are rebuilt from OKX's 1-minute archive files (about 3.5 MB per family-month) with "
            "metadata inferred from a live contract of the same family; their official delivery price is not available (the API "
            "keeps ~3 months), so the last traded price stands in for settlement. No continuous or rolled series is built."),
    }
    verify_spec = (
        {"symbol": "BTC-USDT", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-04-01", "min_rows": 91},
        {"symbol": "BTC-USDT-SWAP", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-04-01", "min_rows": 91},
        {"symbol": "BTC-USDT-SWAP", "kind": "funding", "interval": "native", "start": "2024-03-01", "end": "2024-04-01", "min_rows": 93},
    )
    research_universes = {
        "swaps": {"symbols": list(_SWAPS[:5]), "interval": "1d", "start": "2022-02-01", "end": "2026-11-01"},
        "spot_majors": {"symbols": list(_SPOT), "interval": "1d", "start": "2019-01-01", "end": "2026-11-01", "has_funding": False},      # spot pairs pay no funding
        "btc_spot_and_swap": {"symbols": ["BTC-USDT", "BTC-USDT-SWAP"], "interval": "1d", "start": "2022-02-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.25)      # tightest public limit used here is 10 requests / 2 s
        self.slow = Http(min_interval_s=0.5)       # the rubik statistics endpoints allow 5 requests / 2 s
        self._inst: dict[str, dict[str, Any]] = {}
        self._loaded: set[str] = set()

    def _get(self, path: str, client: Http | None = None, **params: Any) -> list[Any]:
        try:
            payload = (client or self.http).get_json(API + path, params=params)
        except HttpError as exc:
            code = re.search(r'"code":"(\d+)"', exc.detail or "")
            if code is None:
                raise
            raise OkxError(code.group(1), exc.detail) from None
        if str(payload.get("code")) != "0":
            raise OkxError(str(payload.get("code")), str(payload.get("msg", "")))
        return payload["data"]

    # ---- instruments --------------------------------------------------------------------------------------
    def _load(self, inst_type: str) -> None:
        if inst_type not in self._loaded:
            for info in self._get("/public/instruments", instType=inst_type):
                self._inst[info["instId"]] = info
            self._loaded.add(inst_type)

    def _info(self, symbol: str) -> dict[str, Any]:
        """Venue metadata for one instrument. A settled dated future is no longer listed: its contract terms are taken from
        a live contract of the same family (or, for a delisted family, its swap) and flagged as inferred."""
        if symbol in self._inst:
            return self._inst[symbol]
        inst_type = _inst_type(symbol)
        try:
            data = self._get("/public/instruments", instType=inst_type, instId=symbol)
        except OkxError:
            data = []
        if data:
            info = data[0]
        elif inst_type == "FUTURES":
            family, stamp = symbol.rsplit("-", 1)
            expiry = pd.Timestamp(f"20{stamp[:2]}-{stamp[2:4]}-{stamp[4:]}T08:00", tz="UTC")       # OKX futures settle at 08:00 UTC
            if expiry > pd.Timestamp.now(tz="UTC"):
                raise KeyError(f"okx has no instrument named {symbol!r}")
            try:
                siblings = self._get("/public/instruments", instType="FUTURES", instFamily=family)
            except OkxError:
                siblings = []
            if not siblings:
                try:
                    siblings = self._get("/public/instruments", instType="SWAP", instId=f"{family}-SWAP")
                except OkxError:
                    siblings = []
            if not siblings:
                raise KeyError(f"okx: {symbol!r} has settled and no live contract of family {family!r} remains to take its terms from")
            info = {**siblings[0], "instId": symbol, "instType": "FUTURES", "expTime": str(_ms(expiry)), "state": "expired", "alias": "", "listTime": "",
                    "_terms_from": siblings[0]["instId"]}
        else:
            raise KeyError(f"okx has no instrument named {symbol!r}")
        self._inst[symbol] = info
        return info

    def instrument(self, symbol: str) -> Instrument:
        info = self._info(symbol)
        kind = info["instType"]
        meta: dict[str, Any] = {"state": info.get("state"), "min_size": float(info["minSz"]) if info.get("minSz") else None,
                                "listed": pd.Timestamp(int(info["listTime"]), unit="ms", tz="UTC").isoformat() if info.get("listTime") else None}
        if kind == "SPOT":
            return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.CRYPTO_SPOT, name=f"{info['baseCcy']}/{info['quoteCcy']}",
                              base=info["baseCcy"], quote=info["quoteCcy"], multiplier=1.0, tick_size=float(info["tickSz"]), lot_size=float(info["lotSz"]),
                              settlement="physical", meta=meta)
        base, quote = info["uly"].split("-")[:2]
        linear = info["ctType"] == "linear"
        contract = float(info["ctVal"]) * float(info.get("ctMult") or 1.0)
        meta.update(contract_type=info["ctType"], contract_value=contract, contract_value_currency=info["ctValCcy"], settle_currency=info["settleCcy"],
                    family=info.get("instFamily"), max_leverage=float(info["lever"]) if info.get("lever") else None, lot_contracts=float(info["lotSz"]),
                    volume_unit="contracts" if linear else f"{base} (one contract is a fixed {contract:g} {info['ctValCcy']}; contract count is in the bars' `contracts` column)")
        if info.get("_terms_from"):
            meta["terms_inferred_from"] = info["_terms_from"]
        expiry = pd.Timestamp(int(info["expTime"]), unit="ms", tz="UTC").isoformat() if info.get("expTime") else None
        label = "perpetual swap" if kind == "SWAP" else f"future expiring {expiry[:10]}"
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=_TYPES[kind], name=f"{base}-{quote} {info['ctType']} {label}", base=base, quote=quote,
            multiplier=contract if linear else 1.0, tick_size=float(info["tickSz"]), lot_size=float(info["lotSz"]) if linear else None,
            min_notional=None if linear else float(info["minSz"]) * contract, expiry=expiry, underlying=info["uly"], settlement="cash", meta=meta)

    def list_instruments(self, all: bool = False, market: str | None = None, **_: Any) -> list[Instrument]:
        """A curated set by default: six USDT spot pairs, six perpetual swaps (five linear, one inverse) and the live BTC-USD
        and ETH-USD dated futures. `all=True` lists every live instrument (three requests). `market` filters to
        "crypto_spot", "crypto_perp" or "crypto_future". Settled futures are never listed by the venue."""
        for inst_type in ("SPOT", "SWAP", "FUTURES"):
            self._load(inst_type)
        live = [i for i in self._inst.values() if i.get("state") == "live"]
        if all:
            names = [i["instId"] for i in live]
        else:
            futures = sorted((i for i in live if i["instType"] == "FUTURES" and i.get("instFamily") in _FUTURE_FAMILIES), key=lambda i: (i["instFamily"], int(i["expTime"])))
            names = list(_SPOT) + list(_SWAPS) + [i["instId"] for i in futures]
        out = [self.instrument(n) for n in names]
        return [i for i in out if market is None or i.market_type.value == market]

    def funding_terms(self, symbol: str) -> dict[str, Any]:
        """The swap's live funding terms from the venue: interval, cap and floor per event, interest rate, formula."""
        row = self._get("/public/funding-rate", instId=symbol)[0]
        return {"interval_hours": (int(row["nextFundingTime"]) - int(row["fundingTime"])) / 3_600_000.0, "cap": float(row["maxFundingRate"]),
                "floor": float(row["minFundingRate"]), "interest_rate_per_event": float(row["interestRate"]) if row.get("interestRate") else None,
                "formula": row.get("formulaType"), "method": row.get("method"), "next_payment": pd.Timestamp(int(row["fundingTime"]), unit="ms", tz="UTC").isoformat()}

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        if kind is DataKind.FUNDING:
            return self._funding(symbol, start, end)
        if kind is DataKind.OPEN_INTEREST:
            return self._open_interest(symbol, start, end, interval)
        if interval not in _BAR:
            raise ValueError(f"interval must be one of {list(_BAR)}")
        return self._bars(symbol, start, end, interval)

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        """Candles with open time in [start, end), completed and with real trades only. `start=None` means the whole listing
        for daily and weekly bars and the latest 3,000 bars for intraday intervals."""
        info = self._info(symbol)
        expiry_ms = int(info["expTime"]) if info.get("expTime") else None
        end_ms = _ms(end)
        if start is not None:
            start_ms = _ms(start)
        else:
            start_ms = 0 if interval in ("1d", "1w") else end_ms - 3000 * _STEP_MS[interval]
        rows: list[list[str]] = []
        cursor = end_ms
        try:
            while cursor > start_ms:
                batch = self._get("/market/history-candles", instId=symbol, bar=_BAR[interval], after=cursor, limit=300)   # rows older than `after`, newest first
                if not batch:
                    break
                rows.extend(batch)
                cursor = int(batch[-1][0])
        except OkxError as exc:
            if exc.code != "50047" or info["instType"] != "FUTURES":       # 50047: "has already settled" — the API no longer serves it
                raise
            return self._settled_future_bars(symbol, info, start, end, interval)
        now_ms = int(time.time() * 1000)
        settled = expiry_ms is not None and expiry_ms <= now_ms            # a settled contract's last, shortened bar is never flagged "confirmed"
        keep = [r for r in rows if start_ms <= int(r[0]) < end_ms and (r[8] == "1" or (settled and int(r[0]) < expiry_ms)) and float(r[5]) > 0]
        return self._frame(info, [int(r[0]) for r in keep], *([float(r[k]) for r in keep] for k in range(1, 8)))

    def _frame(self, info: dict[str, Any], stamps: list[int], o: list[float], h: list[float], l: list[float], c: list[float],
               vol: list[float], vol_ccy: list[float], vol_quote: list[float]) -> pd.DataFrame:
        index = to_utc_index(stamps, unit="ms")
        columns: dict[str, Any] = {"open": o, "high": h, "low": l, "close": c}
        if info["instType"] == "SPOT":
            columns.update(volume=vol, quote_volume=vol_quote)                              # vol is in base coins
        elif info["ctType"] == "linear":
            columns.update(volume=vol, volume_base=vol_ccy, quote_volume=vol_quote)         # vol is in contracts of ctVal base coins
        else:
            columns.update(volume=vol_ccy, contracts=vol, quote_volume=vol_quote)           # inverse: contracts of a fixed USD amount
        frame = pd.DataFrame(columns, index=index, dtype=float)
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    def _settled_future_bars(self, symbol: str, info: dict[str, Any], start: pd.Timestamp | None, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        """A settled contract from the monthly 1-minute "futureschain" files of its family, aggregated to `interval`.
        `start=None` means the three months before expiry (each month is a multi-megabyte download)."""
        expiry = pd.Timestamp(int(info["expTime"]), unit="ms", tz="UTC")
        end = min(end, expiry)
        start = start if start is not None else expiry - pd.Timedelta(days=92)
        family = symbol.rsplit("-", 1)[0]
        parts = []
        if start < end:
            for period in pd.period_range((start + _HK).tz_localize(None), (end + _HK - pd.Timedelta(1, "ms")).tz_localize(None), freq="M"):
                url = f"{CDN}/candlesticks/monthly/{period.strftime('%Y%m')}/{family}-futureschain-candlesticks-{period.strftime('%Y-%m')}.zip"
                try:
                    table = _zip_table(self.http.get_bytes(url, timeout=120))
                except HttpError as exc:
                    if exc.status in (403, 404):       # no file for that month: it stays a gap
                        continue
                    raise
                table.columns = ["instrument", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "open_time", "confirm"][: len(table.columns)]
                parts.append(table[(table["instrument"] == symbol) & (table["vol"] > 0)])
        minutes = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "open_time"])
        minutes = minutes.drop_duplicates("open_time").sort_values("open_time")
        opened = pd.to_datetime(minutes["open_time"].astype("int64"), unit="ms", utc=True)
        if interval == "1w":                                               # weeks start on Monday 00:00 UTC, as in the API's 1Wutc bars
            bucket = (opened - pd.Timedelta(days=4)).dt.floor("7D") + pd.Timedelta(days=4)
        else:
            bucket = opened.dt.floor(_FREQ[interval])
        bars = minutes.groupby(bucket).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                                           vol=("vol", "sum"), vol_ccy=("vol_ccy", "sum"), vol_quote=("vol_quote", "sum"))
        if len(bars):
            bars = bars[(bars.index >= start) & (bars.index < end)]
        stamps = [int(round(t.timestamp() * 1000)) for t in bars.index]
        return self._frame(info, stamps, *(bars[k].astype(float).tolist() for k in ("open", "high", "low", "close", "vol", "vol_ccy", "vol_quote")))

    def _funding(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp) -> pd.DataFrame:
        """Funding payments in [start, end): `rate` is the fraction of notional longs paid at that settlement (negative:
        shorts paid). The API serves the latest ~3 months; older months come from OKX's monthly funding files (continuous from
        2022-01-16). `start=None` means from there."""
        if _inst_type(symbol) != "SWAP":
            raise ValueError(f"funding exists only for perpetual swaps, not {symbol!r}")
        start = start if start is not None else FUNDING_FILES_START
        start_ms, end_ms = _ms(start), _ms(end)
        rates: dict[int, float] = {}
        api_first = end_ms
        if end > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=80):
            cursor: int | None = None
            while cursor is None or cursor > start_ms:
                params = {"instId": symbol, "limit": 400, **({"after": cursor} if cursor else {})}
                batch = self._get("/public/funding-rate-history", **params)
                if not batch:
                    break
                for row in batch:
                    rates[_snap_to_hour(int(row["fundingTime"]))] = float(row.get("realizedRate") or row["fundingRate"])
                cursor = int(batch[-1]["fundingTime"])
            api_first = min(rates) if rates else end_ms
        if start_ms < api_first:
            last = min(end, pd.Timestamp(api_first, unit="ms", tz="UTC"))
            for period in pd.period_range((start + _HK).tz_localize(None), (last + _HK - pd.Timedelta(1, "ms")).tz_localize(None), freq="M"):
                url = f"{CDN}/swaprates/monthly/{period.strftime('%Y%m')}/{symbol}-fundingrates-{period.strftime('%Y-%m')}.zip"
                try:
                    table = _zip_table(self.http.get_bytes(url))
                except HttpError as exc:
                    if exc.status in (403, 404):       # no file: before 2022-01, before the swap was listed, or not yet published
                        continue
                    raise
                table = table[table.iloc[:, 0] == symbol]
                for stamp, rate in zip(table.iloc[:, 2].astype("int64"), table.iloc[:, 1].astype(float)):
                    rates.setdefault(_snap_to_hour(int(stamp)), float(rate))
        stamps = sorted(s for s in rates if start_ms <= s < end_ms)
        frame = pd.DataFrame({"rate": [rates[s] for s in stamps]}, index=to_utc_index(stamps, unit="ms"), dtype=float)
        frame.attrs["allow_nonpositive"] = True
        return frame

    def _open_interest(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        """Open interest per period (`1d` or `1h`), stamped at the period start. The venue does not document the sampling time; the
        daily point sits within a fraction of a percent of the hourly reading at the end of that day. `open_interest` is in contracts; base-coin and USD equivalents are alongside. The period in progress is dropped."""
        if interval not in _OI_PERIOD:
            raise ValueError(f"open interest intervals are {list(_OI_PERIOD)}")
        if _inst_type(symbol) == "SPOT":
            raise ValueError("open interest exists only for swaps and futures")
        end_ms = _ms(end)
        start_ms = _ms(start) if start is not None else 0
        last_complete = int(time.time() * 1000) - _STEP_MS[interval]
        rows: list[list[str]] = []
        cursor = end_ms
        for _ in range(60):
            batch = self._get("/rubik/stat/contracts/open-interest-history", client=self.slow, instId=symbol, period=_OI_PERIOD[interval], end=cursor, limit=100)
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) - 1
            if cursor < start_ms:
                break
        keep = sorted({int(r[0]): r for r in rows if start_ms <= int(r[0]) < end_ms and int(r[0]) <= last_complete}.items())
        return pd.DataFrame({"open_interest": [float(r[1]) for _, r in keep], "open_interest_base": [float(r[2]) for _, r in keep],
                             "open_interest_usd": [float(r[3]) for _, r in keep]}, index=to_utc_index([s for s, _ in keep], unit="ms"), dtype=float)

    def live_quote(self, symbol: str) -> dict[str, Any]:
        row = self._get("/market/ticker", instId=symbol)[0]
        return {"bid": float(row["bidPx"]), "ask": float(row["askPx"]), "bid_size": float(row["bidSz"]), "ask_size": float(row["askSz"]),
                "ts": pd.Timestamp(int(row["ts"]), unit="ms", tz="UTC").isoformat(), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        tight = instrument.base in _TIGHT
        notes = ("Fees: OKX regular-user base tier, taker fills assumed — spot 0.08 % maker / 0.10 % taker, swaps and futures 0.02 % maker / 0.05 % taker "
                 "(the fee table at okx.com/fees is rendered client-side and could not be read by machine; these are the figures in OKX's help pages "
                 "and should be re-checked there). Assumptions: half-spread, slippage, square-root impact and the 5 % participation cap. ")
        sources = ("https://www.okx.com/fees", "https://www.okx.com/help/trading-fee-rules-faq", "https://www.okx.com/help/fee-details")
        common = dict(slippage_bps=1.0, impact_coeff=0.015, max_participation=0.05, sources=sources)
        if instrument.market_type is MarketType.CRYPTO_SPOT:
            return CostModel(fee_bps=10.0, half_spread_bps=0.5 if tight else 2.5, settlement="T+0", notes=notes, **common)
        derivative = notes + "Margin, position tiers and liquidation are NOT simulated; OKX does not offer derivatives to US persons."
        if instrument.market_type is MarketType.CRYPTO_PERP:
            return CostModel(fee_bps=5.0, half_spread_bps=0.5 if tight else 2.5, has_funding=True, settlement=f"continuous ({instrument.meta.get('settle_currency')}-margined)",
                             notes=derivative + " Funding is the venue's real per-settlement series.", **common)
        return CostModel(fee_bps=5.0, half_spread_bps=2.0 if tight else 5.0, settlement=f"cash at expiry ({instrument.meta.get('settle_currency')}-margined)",
                         notes=derivative + " Dated futures are thinner than the swaps, hence the wider assumed spread.", **common)
