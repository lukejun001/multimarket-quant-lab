"""Coinbase US perpetual-style futures: the nano Bitcoin ("BIP") and nano Ether ("ETP") contracts on Coinbase
Derivatives Exchange, a CFTC-regulated venue that US residents can use. Public market data, no key; data only.

Source: https://api.coinbase.com/api/v3/brokerage/market (`products`, `products/{id}/candles`, `product_book`).
Read from this machine on 2026-12-04.

What matters about this venue:
  * It is the US-legal counterpart of an offshore perpetual swap: no expiry in practice (the listed contract runs to
    2030), with a funding payment every hour between longs and shorts.
  * Trading began on 2025-07-21, so that is where the bars start. Candles are served at most 349 per request.
  * THERE IS NO PUBLIC FUNDING HISTORY. The API shows only the latest hourly rate. `record_funding` saves that rate each
    time it is called (the scheduled task calls it every 15 minutes) to data/recorded/, and `fetch(..., FUNDING)` serves
    what has been recorded. Hours when this machine was asleep are missing and count as zero funding in a backtest, so a
    funding result is only as good as `recorded()["coverage"]` says. Nothing about funding before recording began
    (2026-12-04) can be tested here.
  * Prices are per coin; one contract is 0.01 BTC or 0.1 ETH (`multiplier`), and orders are whole contracts.
"""
from __future__ import annotations

import csv
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.paths import data_dir
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.coinbase.com/api/v3/brokerage/market"
_GRANULARITY = {"15m": ("FIFTEEN_MINUTE", 900), "1h": ("ONE_HOUR", 3600), "1d": ("ONE_DAY", 86400)}
_ROOTS = {"BIP": "BTC", "ETP": "ETH"}
_FIRST_DAY = pd.Timestamp("2025-07-21", tz="UTC")
_FIELDS = ("funding_time", "rate", "price", "index_price", "open_interest", "recorded_at")


@register
class CoinbasePerp(MarketAdapter):
    id = "coinbase_perp"
    name = "Coinbase US perpetual-style futures (nano BTC and ETH, CFTC-regulated)"
    market_types = (MarketType.CRYPTO_PERP,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.FUNDING)
    intervals = tuple(_GRANULARITY)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.CRYPTO_PERP: "no public funding history: funding is recorded by this lab from 2026-12-04 and has gaps when the machine was off"}
    verify_spec = (
        {"symbol": "BIP", "kind": "bars", "interval": "1d", "start": "2025-08-01", "end": "2025-11-01", "min_rows": 92},
        {"symbol": "ETP", "kind": "bars", "interval": "1h", "start": "2026-03-02", "end": "2026-03-09", "min_rows": 150},
    )
    research_universes: dict[str, dict[str, Any]] = {}      # opened through workflow.CROSS_UNIVERSES once funding has been recorded for long enough

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.25)
        self._products: dict[str, dict[str, Any]] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    def _product(self, symbol: str, fresh: bool = False) -> dict[str, Any]:
        if symbol not in _ROOTS:
            raise KeyError(f"coinbase_perp has no contract {symbol!r}; it has {sorted(_ROOTS)}")
        if fresh or symbol not in self._products:
            listed = self.http.get_json(f"{BASE}/products", params={"product_type": "FUTURE", "limit": 250})["products"]
            for p in listed:
                details = p.get("future_product_details") or {}
                if details.get("contract_code") in _ROOTS and "perp" in str(p.get("display_name", "")).lower():
                    self._products[details["contract_code"]] = p
            if symbol not in self._products:
                raise KeyError(f"coinbase no longer lists a perpetual-style contract with code {symbol}")
        return self._products[symbol]

    def instrument(self, symbol: str) -> Instrument:
        p = self._product(symbol)
        d = p["future_product_details"]
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.CRYPTO_PERP, name=str(d.get("display_name") or p.get("display_name")),
                          base=_ROOTS[symbol], quote="USD", multiplier=float(d["contract_size"]), lot_size=float(p.get("base_increment") or 1.0),
                          tick_size=float(p.get("quote_increment") or 0.0) or None, settlement="cash (USD), funding every hour",
                          meta={"product_id": p["product_id"], "contract_size": d["contract_size"], "funding_interval": d.get("funding_interval"),
                                "intraday_margin_rate": d.get("intraday_margin_rate"), "overnight_margin_rate": d.get("overnight_margin_rate"),
                                "venue": "Coinbase Derivatives Exchange"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        return [self.instrument(s) for s in _ROOTS]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        if kind is DataKind.FUNDING:
            return self._funding(symbol, start, end)
        if interval not in _GRANULARITY:
            raise ValueError(f"interval must be one of {list(_GRANULARITY)}")
        name, seconds = _GRANULARITY[interval]
        start = max(start, _FIRST_DAY) if start is not None else _FIRST_DAY
        product_id, rows, cursor = self._product(symbol)["product_id"], {}, int(start.timestamp())
        last = int(end.timestamp())
        while cursor < last:
            stop = min(cursor + 300 * seconds, last)
            page = self.http.get_json(f"{BASE}/products/{product_id}/candles", params={"start": cursor, "end": stop, "granularity": name})
            for c in page.get("candles") or []:
                rows[int(c["start"])] = c
            cursor = stop
        done = [rows[t] for t in sorted(rows) if start.timestamp() <= t and t + seconds <= min(last, now.timestamp())]     # completed bars only
        return pd.DataFrame({f: [float(c[f]) for c in done] for f in ("open", "high", "low", "close", "volume")},
                            index=to_utc_index([int(c["start"]) for c in done], unit="s"))

    # ---- funding: recorded here, because the venue publishes only the latest value -----------------------
    def _file(self, symbol: str):
        folder = data_dir() / "recorded"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"coinbase_perp_funding_{symbol}.csv"

    def _recorded(self, symbol: str) -> pd.DataFrame:
        path = self._file(symbol)
        if not path.is_file():
            return pd.DataFrame(columns=["rate", "price", "index_price", "open_interest"], index=to_utc_index([]), dtype=float)
        frame = pd.read_csv(path)
        frame.index = to_utc_index(frame.pop("funding_time"))
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    def _funding(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp) -> pd.DataFrame:
        """Recorded hourly funding in [start, end): `rate` is the fraction of notional longs paid for that hour."""
        frame = self._recorded(symbol)
        frame = frame[(frame.index < end) & ((frame.index >= start) if start is not None else True)][["rate"]].astype(float)
        frame.attrs["allow_nonpositive"] = True
        return frame

    def record_funding(self) -> dict[str, Any]:
        """Save the venue's latest hourly funding rate for each contract, once per funding time. Safe to call at any
        frequency; called every 15 minutes it catches every hour while this machine is awake."""
        out = {}
        for symbol in _ROOTS:
            try:
                p = self._product(symbol, fresh=True)
                d = p["future_product_details"]
                stamp, rate = d.get("funding_time"), d.get("funding_rate")
                if not stamp or rate in (None, ""):
                    out[symbol] = {"recorded": False, "reason": "the venue shows no funding rate right now"}
                    continue
                path, known = self._file(symbol), self._recorded(symbol)
                new = pd.Timestamp(stamp).tz_convert("UTC") not in known.index
                if new:
                    fresh = not path.is_file()
                    with open(path, "a", newline="", encoding="utf-8") as fh:
                        writer = csv.writer(fh)
                        if fresh:
                            writer.writerow(_FIELDS)
                        writer.writerow([pd.Timestamp(stamp).tz_convert("UTC").isoformat(), float(rate), p.get("price"), d.get("index_price"),
                                         d.get("open_interest"), pd.Timestamp.now(tz="UTC").isoformat()])
                out[symbol] = {"recorded": new, "funding_time": stamp, "rate": float(rate), **self.recorded(symbol)}
            except Exception as exc:      # a missed hour is reported, never invented
                out[symbol] = {"recorded": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        return out

    def recorded(self, symbol: str) -> dict[str, Any]:
        """How much funding history exists: hours recorded, first and last, the share of hours in between that were
        caught, and the average rate as a yearly figure (positive = shorts are paid)."""
        frame = self._recorded(symbol)
        if frame.empty:
            return {"hours": 0, "days": 0.0, "coverage": 0.0}
        span = (frame.index[-1] - frame.index[0]).total_seconds() / 3600.0 + 1.0
        return {"hours": int(len(frame)), "first": frame.index[0].isoformat(), "last": frame.index[-1].isoformat(), "days": round(span / 24.0, 2),
                "coverage": round(len(frame) / span, 3), "average_rate_per_year": float(frame["rate"].astype(float).mean() * 24 * 365)}

    def live_quote(self, symbol: str) -> dict[str, Any]:
        book = self.http.get_json(f"{BASE}/product_book", params={"product_id": self._product(symbol)["product_id"], "limit": 1})["pricebook"]
        bid, ask = book["bids"][0], book["asks"][0]
        return {"bid": float(bid["price"]), "ask": float(ask["price"]), "bid_size": float(bid["size"]), "ask_size": float(ask["size"]),
                "ts": str(book.get("time") or pd.Timestamp.now(tz="UTC").isoformat()), "source": "book"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(
            fee_bps=2.0,                    # ASSUMPTION: "pricing starts at 0.02 %" in press coverage of the July 2025 launch; Coinbase's fee pages
                                            # refuse automated readers, so this has not been read from the venue. Check the account's own fee page.
            half_spread_bps=1.0,            # ASSUMPTION from one look at the book (BTC: 2 bp wide, 2026-12-04); paper fills use the live book
            slippage_bps=1.0,
            impact_coeff=0.015,
            max_participation=0.05,
            has_funding=True,               # charged from the hours this lab has recorded; unrecorded hours count as zero
            settlement="cash (USD-margined); funding every hour",
            notes="Fee and spread are assumptions, see the adapter. Funding is the venue's own hourly rate as recorded by this lab since 2026-12-04; "
                  "hours it missed are charged nothing, so check recorded()['coverage'] before trusting a funding result. Margin, leverage limits and "
                  "liquidation are not simulated.",
            sources=("https://www.theblock.co/post/363796/coinbase-launches-perpetual-futures", BASE + "/products"))
