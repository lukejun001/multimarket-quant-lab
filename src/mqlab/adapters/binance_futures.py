"""Binance USD-M perpetual futures — public bulk archive `data.binance.vision`, no key. Bars and real funding.

The live futures API (`fapi.binance.com`) answers HTTP 451 from the US, so everything here comes from the static
archive, verified reachable from the US on 2026-11-20. Data only: Binance does not accept US persons for derivatives
trading, so results are research on that venue's prices.

What the archive really holds (checked 2026-11-20):
  * klines: one zip per symbol, interval and calendar month from 2020-01 (the contract traded from 2019-09; earlier months
    are not published), plus one zip per day for the days since the last monthly file. Older csv files have no header
    row, newer ones do; both are handled.
  * fundingRate: one zip per symbol and month from 2020-01 (`calc_time`, `funding_interval_hours`, `last_funding_rate`).
    There are NO daily funding files, so funding ends with the last complete month.
  * every zip has a `.CHECKSUM` (sha256) beside it. Each download is verified and a mismatch raises `ChecksumError`.
  * no instrument metadata file: tick and lot sizes are not available from here and are left as `None`.

Funding: BTCUSDT paid every 8 hours (00:00/08:00/16:00 UTC) in all 7,488 events from 2020-01 to 2026-10, with rates
inside the published +/-0.30 % cap. Some alt contracts were moved to 4-hour funding; the archive shows it per event
(`interval_hours` column) — for example TRBUSDT from the 2023-10-12 12:00 UTC payment and BLZUSDT on 2023-08-14.
`calc_time` carries up to ~50 ms of jitter and is rounded to the whole second, which is the scheduled payment time.
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

ARCHIVE = "https://data.binance.vision/data/futures/um"
LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"     # the bucket index the archive's own website uses
_PREFIX = "data/futures/um"
_INTERVALS = ("1d", "8h", "4h", "1h", "30m", "15m", "5m", "1m")
_MAJORS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT")
_TIGHT = {"BTCUSDT", "ETHUSDT"}
_QUOTES = ("USDT", "USDC", "BUSD", "BTC")
_KLINE_COLS = ("open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume",
               "taker_buy_quote_volume", "ignore")
_MAX_MEMBER_BYTES = 400_000_000      # refuse absurd zip members instead of inflating them


class ChecksumError(RuntimeError):
    """A downloaded archive file does not match the sha256 Binance publishes beside it."""


def verify_sha256(raw: bytes, checksum_text: str, name: str) -> str:
    """Compare `raw` with a published `.CHECKSUM` body ("<sha256>  <file name>"). Returns the digest; raises on mismatch."""
    parts = checksum_text.split()
    digest = hashlib.sha256(raw).hexdigest()
    if not parts or len(parts[0]) != 64:
        raise ChecksumError(f"{name}: unreadable checksum file {checksum_text[:80]!r}")
    if digest != parts[0].lower():
        raise ChecksumError(f"{name}: sha256 {digest} does not match the published {parts[0]}")
    return digest


def _month_start(month: str) -> pd.Timestamp:
    return pd.Timestamp(f"{month}-01", tz="UTC")


@register
class BinanceFutures(MarketAdapter):
    id = "binance_futures"
    name = "Binance USD-M perpetual futures (public bulk archive)"
    market_types = (MarketType.CRYPTO_PERP,)
    source_url = ARCHIVE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.FUNDING)
    intervals = _INTERVALS
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {
        MarketType.CRYPTO_PERP: (
            "Data research only: Binance does not accept US persons for derivatives trading and its live futures API is geo-blocked "
            "(HTTP 451) from the US, so this adapter reads the public bulk archive. History starts 2020-01 (no 2019 files). Funding has "
            "monthly files only, so it ends with the last complete month; bars run to yesterday via daily files. No instrument metadata "
            "is published in the archive: tick size, lot size, minimum notional and leverage brackets are None/unknown. No live quote "
            "(the default last-bar quote is used). Margin, liquidation and auto-deleveraging are not modelled. Dated delivery contracts "
            "(symbols like BTCUSDT_210326) are not served."),
    }
    verify_spec = (
        {"symbol": "BTCUSDT", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-04-01", "min_rows": 91},
        {"symbol": "BTCUSDT", "kind": "funding", "interval": "native", "start": "2024-03-01", "end": "2024-04-01", "min_rows": 93},
        {"symbol": "ETHUSDT", "kind": "bars", "interval": "1h", "start": "2024-03-01", "end": "2024-03-08", "min_rows": 168},
    )
    research_universes = {
        "majors": {"symbols": list(_MAJORS[:8]), "interval": "1d", "start": "2021-01-01", "end": "2026-11-01"},
        "btc_eth": {"symbols": ["BTCUSDT", "ETHUSDT"], "interval": "1d", "start": "2020-01-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.1)       # static files behind a CDN; no published rate limit
        self._symbols: set[str] = set()
        self.files_verified = 0                    # archive files whose sha256 matched, this process

    # ---- archive plumbing ---------------------------------------------------------------------------------
    def _listing(self, prefix: str, marker: str = "") -> tuple[list[str], list[str]]:
        """(file keys, sub-directory prefixes) under an archive directory, following the bucket's pagination."""
        keys: list[str] = []
        folders: list[str] = []
        while True:
            xml = self.http.get_text(LISTING, params={"delimiter": "/", "prefix": prefix, "marker": marker})
            found = re.findall(r"<Key>([^<]+)</Key>", xml)
            sub = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", xml)
            keys += found
            folders += sub
            nxt = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
            if "<IsTruncated>true</IsTruncated>" not in xml or not (nxt or found or sub):
                return keys, folders
            marker = nxt.group(1) if nxt else (found or sub)[-1]

    def _download(self, path: str) -> bytes:
        """One archive zip, checked against its published sha256."""
        url = f"{ARCHIVE}/{path}"
        raw = self.http.get_bytes(url)
        verify_sha256(raw, self.http.get_text(url + ".CHECKSUM"), path.rsplit("/", 1)[-1])
        self.files_verified += 1
        return raw

    @staticmethod
    def _csv(raw: bytes, columns: tuple[str, ...]) -> pd.DataFrame:
        """The single csv inside a zip, read in memory. Files from 2020-2021 have no header row; later ones do."""
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) != 1 or not members[0].filename.endswith(".csv") or members[0].file_size > _MAX_MEMBER_BYTES:
                raise ValueError(f"unexpected archive contents: {[(m.filename, m.file_size) for m in members][:5]}")
            data = archive.read(members[0])
        has_header = data[:1].isalpha()
        return pd.read_csv(io.BytesIO(data), header=None, names=list(columns), skiprows=1 if has_header else 0)

    def _months(self, directory: str) -> dict[str, str]:
        """{YYYY-MM: file name} for the monthly zips that exist in an archive directory."""
        keys, _ = self._listing(f"{_PREFIX}/monthly/{directory}/")
        out = {}
        for key in keys:
            match = re.search(r"-(\d{4}-\d{2})\.zip$", key)
            if match:
                out[match.group(1)] = key.rsplit("/", 1)[-1]
        return out

    # ---- instruments --------------------------------------------------------------------------------------
    def _all_symbols(self) -> set[str]:
        if not self._symbols:
            _, folders = self._listing(f"{_PREFIX}/monthly/klines/")
            self._symbols = {f.rstrip("/").rsplit("/", 1)[-1] for f in folders}
        return self._symbols

    def instrument(self, symbol: str) -> Instrument:
        """What can be established without the geo-blocked metadata endpoint: base/quote from the symbol, linear contract
        margined and settled in the quote asset, one unit = one base coin. Tick and lot sizes are unknown (None)."""
        if "_" in symbol or (symbol not in _MAJORS and symbol not in self._all_symbols()):
            raise KeyError(f"binance_futures has no perpetual named {symbol!r} in the archive (dated contracts are not served)")
        quote = next((q for q in _QUOTES if symbol.endswith(q)), "")
        if not quote:
            raise KeyError(f"cannot split {symbol!r} into base and quote")
        base = symbol[: -len(quote)]
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.CRYPTO_PERP, name=f"{base}/{quote} USD-M perpetual", base=base, quote=quote,
            multiplier=1.0, tick_size=None, lot_size=None, min_notional=None, settlement="cash",
            meta={"contract_type": "linear", "margin_asset": quote, "funding_interval_hours_default": 8,
                  "funding_times_utc": "00:00, 08:00, 16:00 by default; the per-event interval is the funding frame's interval_hours column",
                  "metadata_gap": "tick/lot/min-notional/leverage come from fapi exchangeInfo, which is HTTP 451 from the US and absent from the archive"})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """A curated set of liquid USDT perpetuals by default; `all=True` lists every perpetual symbol that has kline files
        in the archive (including delisted ones)."""
        if not all:
            return [self.instrument(s) for s in _MAJORS]
        return [self.instrument(s) for s in sorted(self._all_symbols()) if "_" not in s and any(s.endswith(q) for q in _QUOTES)]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        if kind is DataKind.FUNDING:
            return self._funding(symbol, start, end)
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {list(_INTERVALS)}")
        return self._bars(symbol, start, end, interval)

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp, interval: str) -> pd.DataFrame:
        """Klines with open time in [start, end): monthly files, then daily files for the days after the last monthly file."""
        directory = f"klines/{symbol}/{interval}"
        months = self._months(directory)
        if not months:
            raise KeyError(f"binance_futures: no kline files for {symbol!r} at {interval}")
        first = _month_start(min(months))
        start = max(start, first) if start is not None else first
        frames = []
        if start < end:
            for period in pd.period_range(start.tz_localize(None), (end - pd.Timedelta(1, "ms")).tz_localize(None), freq="M"):
                if str(period) in months:        # a month with no file (before listing, after delisting) stays a gap
                    frames.append(self._csv(self._download(f"monthly/{directory}/{months[str(period)]}"), _KLINE_COLS))
        tail_from = max(start, _month_start(max(months)) + pd.offsets.MonthBegin(1))
        if tail_from < end:                      # days not yet rolled into a monthly file
            prefix = f"{_PREFIX}/daily/{directory}/"     # the marker (no extension) sorts just before that day's own zip
            keys, _ = self._listing(prefix, marker=f"{prefix}{symbol}-{interval}-{tail_from.strftime('%Y-%m-%d')}")
            for key in keys:
                match = re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", key)
                if match and tail_from.floor("D") <= pd.Timestamp(match.group(1), tz="UTC") < end:
                    frames.append(self._csv(self._download(f"daily/{directory}/{key.rsplit('/', 1)[-1]}"), _KLINE_COLS))
        raw =pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(_KLINE_COLS))
        opened = raw["open_time"].astype("int64")
        unit = "us" if len(opened) and int(opened.max()) > 10 ** 14 else "ms"     # guard: the spot archive moved to microseconds in 2025
        frame = pd.DataFrame({
            "open": raw["open"].astype(float).to_numpy(), "high": raw["high"].astype(float).to_numpy(), "low": raw["low"].astype(float).to_numpy(),
            "close": raw["close"].astype(float).to_numpy(), "volume": raw["volume"].astype(float).to_numpy(),
            "quote_volume": raw["quote_volume"].astype(float).to_numpy(), "trades": raw["count"].astype("int64").to_numpy(),
        }, index=to_utc_index(opened.to_numpy(), unit=unit))
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame[(frame.index >= start) & (frame.index < end)]

    def _funding(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp) -> pd.DataFrame:
        """Funding payments in [start, end): `rate` is the fraction of notional longs paid at that event (negative: shorts paid)."""
        directory = f"fundingRate/{symbol}"
        months = self._months(directory)
        if not months:
            raise KeyError(f"binance_futures: no funding files for {symbol!r}")
        first = _month_start(min(months))
        start = max(start, first) if start is not None else first
        frames = []
        if start < end:
            for period in pd.period_range(start.tz_localize(None), (end - pd.Timedelta(1, "ms")).tz_localize(None), freq="M"):
                if str(period) in months:
                    frames.append(self._csv(self._download(f"monthly/{directory}/{months[str(period)]}"), ("calc_time", "funding_interval_hours", "last_funding_rate")))
        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
        seconds = (raw["calc_time"].astype("int64") + 500) // 1000          # calc_time jitters by a few ms around the scheduled payment time
        frame = pd.DataFrame({"rate": raw["last_funding_rate"].astype(float).to_numpy(), "interval_hours": raw["funding_interval_hours"].astype("int64").to_numpy()},
                             index=to_utc_index(seconds.to_numpy(), unit="s"))
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame[(frame.index >= start) & (frame.index < end)]
        frame.attrs["allow_nonpositive"] = True
        return frame

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        tight = instrument.symbol in _TIGHT
        return CostModel(
            fee_bps=5.0,                                # regular-user (VIP 0) USD-M taker 0.05 %; maker is 0.02 %
            half_spread_bps=0.5 if tight else 2.0,      # assumption; BTC/ETH perps usually quote one tick wide
            slippage_bps=1.0,                           # assumption
            impact_coeff=0.015,                         # assumption: sqrt law, Y = 0.5, ~3 % daily volatility
            max_participation=0.05,
            has_funding=True,                           # the engine charges the archive's real funding events
            settlement="continuous (USDT-margined, funding every 8h or 4h)",
            notes="Published fact: regular-user USD-M fees of 0.02 % maker / 0.05 % taker (no BNB discount, no VIP tier); taker fills assumed. "
                  "Funding is the venue's real per-event series. Assumptions: half-spread, slippage, impact and the 5 % participation cap. "
                  "Margin, leverage brackets and liquidation are NOT simulated; Binance does not accept US persons for derivatives.",
            sources=("https://www.binance.com/en/fee/futureFee", "https://www.binance.com/en/support/faq/360033544231",
                     "https://www.binance.com/en/support/faq/360033525031"))
