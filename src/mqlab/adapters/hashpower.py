"""Bitcoin mining hashpower — the NiceHash marketplace price and the network "hashprice". Public data, no key.

Two things are served, both as daily bars quoted in **USD per PH/s per day** (1 PH/s = 1e15 hashes per second):

* `NH_SHA256`, `NH_SHA256ASICBOOST` — NiceHash's two SHA-256 hashpower order books: buyers bid BTC for hashrate
  that sellers point at the buyer's pool. Source: `GET /main/api/v2/public/algo/history?algorithm=...`, one row
  per UTC day since 2019-07-12: `[day start (epoch s), speed, price, 0, paid, rigs, orders]`.
  UNITS (worked out and checked, not taken from documentation): `speed` is hashes per second; `price` is
  **satoshi per (hash/second) per day**, so BTC per PH/s per day = price x 1e-8 x 1e15 = price x 1e7 and BTC per
  EH/s per day (the unit NiceHash's own order book displays) = price x 1e10. Two checks: `speed x price x 1e-8`
  reproduces the row's `paid` field (BTC paid that day) to all printed digits, and the latest `price x 1e10`
  matches the live order-book prices in BTC/EH/day (0.474 against resting orders at 0.494 on 2026-11-21).
  A row is the day's average; there is no intraday range, so open = high = low = close. `volume` is the average
  hashrate sold that day in PH/s (i.e. PH/s-days delivered). The current, unfinished day is dropped, and days
  on which a book had no price are absent (the ASICBoost book starts later than 2019-07).
  BTC is converted to USD with the Binance BTCUSDT daily close for the same UTC day (`binance_spot` adapter);
  the unconverted price is kept in `price_btc` and the rate used in `btc_usd`.

* `HASHPRICE` — a non-tradable reference: what one PH/s earned from mining for that UTC day,
  = blockchain.com "miners-revenue" (USD: block subsidy + fees) / "hash-rate" (TH/s, estimated from blocks found).
  Because both numerator and denominator scale with the number of blocks found that day, this is the EXPECTED
  revenue per unit of hashrate (what an FPPS pool pays before its fee), not any one miner's lucky or unlucky day.
  `price_btc` divides by blockchain.com's own "market-price" for the day. History is served from the first day
  with a positive USD revenue (2010); before that there was no BTC price. Days missing from any of the three
  charts are absent (the hash-rate chart has no rows for 2025-11-13..15, for example); nothing is filled in.

The natural trade is: buy hashpower on the marketplace, point it at a pool, receive mining revenue. Profit per
PH/s per day = hashprice x (1 - pool fee) - marketplace price x (1 + NiceHash's 3 % fee). See `examples/hashpower.py`.
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

NICEHASH = "https://api2.nicehash.com/main/api/v2"
BLOCKCHAIN = "https://api.blockchain.info/charts"
FEE_INFO_URL = f"{NICEHASH}/public/service/fee/info"
_ALGO = {"NH_SHA256": "SHA256", "NH_SHA256ASICBOOST": "SHA256ASICBOOST"}
REFERENCE = "HASHPRICE"
SAT_PER_HS_DAY_TO_BTC_PER_PHS_DAY = 1e-8 * 1e15

#: NiceHash's published buyer fees, read from its own public fee endpoint (FEE_INFO_URL) on 2026-11-21:
#: `buyingSpentFee` 3 % of the amount spent, `buyingNonRefundableFee` 0.00001 BTC per new order. (Sellers pay 2 %.)
BUYER_FEE_FRAC = 0.03
NEW_ORDER_FEE_BTC = 0.00001
#: ASSUMPTION for turning the per-order fee into a per-unit fee: one new order a day for 10 PH/s, BTC at 100,000 USD.
ASSUMED_ORDER_PH = 10.0
ASSUMED_BTC_USD = 100_000.0
#: ASSUMPTION: an FPPS pool fee of 2.5 % of revenue. General knowledge, not re-read from any pool's fee page in this
#: session: FPPS pools have typically charged about 2-4 %. The example also reports the result at 4 %.
#: It is applied to the revenue leg by the example, not by the cost model (the cost model charges the purchase).
POOL_FEE_FRAC = 0.025


@register
class Hashpower(MarketAdapter):
    id = "hashpower"
    name = "Bitcoin hashpower: NiceHash SHA-256 marketplace price and network hashprice"
    market_types = (MarketType.OTHER,)
    source_url = NICEHASH
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.OTHER: (
        "one average price per UTC day per order book (no intraday range, no order-book depth, no individual orders or fills); "
        "a buyer's own fill depends on its bid, the pool it points at and NiceHash's minimum order (0.001 BTC) and speed limits; "
        "HASHPRICE is expected revenue per unit of hashrate, so block-finding luck, stale/rejected shares and pool payout schemes "
        "are not modelled; USD values use one daily BTC close; buying hashpower needs a NiceHash account with identity verification")}
    verify_spec = (
        {"symbol": "NH_SHA256", "kind": "bars", "interval": "1d", "start": "2020-01-01", "end": "2021-01-01", "min_rows": 360},
        {"symbol": "HASHPRICE", "kind": "bars", "interval": "1d", "start": "2024-01-01", "end": "2024-07-01", "min_rows": 175},
    )
    research_universes = {
        "nicehash_sha256": {"symbols": ["NH_SHA256", "NH_SHA256ASICBOOST"], "interval": "1d", "start": "2019-08-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.5, timeout_s=60.0)
        self._algorithms: dict[str, dict[str, Any]] | None = None

    # ---- instruments --------------------------------------------------------------------------------------
    def _algorithm(self, algo: str) -> dict[str, Any]:
        if self._algorithms is None:
            rows = self.http.get_json(f"{NICEHASH}/mining/algorithms")["miningAlgorithms"]
            self._algorithms = {r["algorithm"]: r for r in rows}
        return self._algorithms[algo]

    def instrument(self, symbol: str) -> Instrument:
        if symbol == REFERENCE:
            return Instrument(self.id, symbol, MarketType.OTHER, name="Bitcoin network hashprice (expected mining revenue per PH/s per day)",
                              base="PH/s-day", quote="USD", settlement="none", tradable=False,
                              meta={"unit": "USD per PH/s per day", "formula": "miners-revenue (USD) / hash-rate (PH/s)",
                                    "source": BLOCKCHAIN, "pool_fee_frac_assumed": POOL_FEE_FRAC})
        if symbol not in _ALGO:
            raise KeyError(f"unknown hashpower symbol {symbol!r}; use one of {[*_ALGO, REFERENCE]}")
        info = self._algorithm(_ALGO[symbol])
        return Instrument(self.id, symbol, MarketType.OTHER, name=f"NiceHash {info['title']} hashpower (1 PH/s for one day)",
                          base="PH/s-day", quote="USD", settlement="physical",
                          min_notional=None, lot_size=None,
                          meta={"unit": "USD per PH/s per day (converted from BTC with the Binance BTCUSDT daily close)",
                                "venue_price_unit": f"BTC per {info['displayPriceFactor']}/s per day", "venue_algorithm": info["algorithm"],
                                "min_order_btc": float(info["minimalOrderAmount"]),
                                "min_speed_limit_ph": float(info["minSpeedLimit"]) * float(info["marketFactor"]) / 1e15,
                                "max_speed_limit_ph": float(info["maxSpeedLimit"]) * float(info["marketFactor"]) / 1e15,
                                "orders_enabled": bool(info.get("ordersEnabled")), "markets": info.get("enabledMarkets"),
                                "buyer_fee_frac": BUYER_FEE_FRAC, "new_order_fee_btc": NEW_ORDER_FEE_BTC,
                                "delivery": "hashrate pointed at the buyer's own mining pool; the buyer is paid by that pool"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """The complete set: NiceHash's two SHA-256 books and the network hashprice reference."""
        return [self.instrument(s) for s in (*_ALGO, REFERENCE)]

    # ---- data ---------------------------------------------------------------------------------------------
    def _chart(self, name: str) -> pd.Series:
        data = self.http.get_json(f"{BLOCKCHAIN}/{name}", params={"timespan": "all", "format": "json", "sampled": "false"})
        values = data["values"]
        s = pd.Series([float(v["y"]) for v in values], index=to_utc_index([int(v["x"]) for v in values], unit="s"), name=name)
        return s[~s.index.duplicated(keep="last")].sort_index()

    def _hashprice(self) -> pd.DataFrame:
        revenue, hashrate, price = self._chart("miners-revenue"), self._chart("hash-rate"), self._chart("market-price")
        df = pd.concat([revenue, hashrate, price], axis=1, keys=["revenue_usd", "hashrate_ths", "btc_usd"], sort=True).dropna()
        df = df[(df["revenue_usd"] > 0) & (df["hashrate_ths"] > 0) & (df["btc_usd"] > 0)]
        usd = df["revenue_usd"] / (df["hashrate_ths"] / 1000.0)
        return pd.DataFrame({"open": usd, "high": usd, "low": usd, "close": usd, "volume": 0.0, "price_btc": usd / df["btc_usd"],
                             "btc_usd": df["btc_usd"], "revenue_usd": df["revenue_usd"], "network_hashrate_ph": df["hashrate_ths"] / 1000.0})

    def _nicehash(self, algo: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        rows = self.http.get_json(f"{NICEHASH}/public/algo/history", params={"algorithm": algo})
        raw = pd.DataFrame([r[:7] for r in rows], columns=["ts", "speed", "price", "unused", "paid_btc", "rigs", "orders"]).astype(float)
        raw.index = to_utc_index(raw.pop("ts").astype("int64"), unit="s")
        raw = raw[(raw["price"] > 0) & (raw["speed"] > 0)]
        if start is not None:
            raw = raw[raw.index >= start]
        if end is not None:
            raw = raw[raw.index < end]
        if raw.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "price_btc", "btc_usd", "paid_btc", "rigs", "orders"], index=to_utc_index([]))
        from mqlab.adapters.base import get
        btc = get("binance_spot").history("BTCUSDT", "bars", raw.index[0], raw.index[-1] + pd.Timedelta(days=1), "1d")["close"]
        price_btc = raw["price"] * SAT_PER_HS_DAY_TO_BTC_PER_PHS_DAY
        df = pd.DataFrame({"price_btc": price_btc, "btc_usd": btc.reindex(raw.index), "volume": raw["speed"] / 1e15,
                           "paid_btc": raw["paid_btc"], "rigs": raw["rigs"], "orders": raw["orders"]}).dropna(subset=["btc_usd"])
        usd = df["price_btc"] * df["btc_usd"]
        return pd.DataFrame({"open": usd, "high": usd, "low": usd, "close": usd, "volume": df["volume"], "price_btc": df["price_btc"],
                             "btc_usd": df["btc_usd"], "paid_btc": df["paid_btc"], "rigs": df["rigs"], "orders": df["orders"]})

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Daily bars stamped at the start of the UTC day they describe, [start, end). Completed days only."""
        if interval != "1d":
            raise ValueError("hashpower serves daily bars only")
        today = pd.Timestamp(int(time.time()) // 86400 * 86400, unit="s", tz="UTC")
        end = today if end is None else min(end, today)        # the current UTC day is still accumulating
        if symbol == REFERENCE:
            df = self._hashprice()
            df = df[df.index < end]
            return df if start is None else df[df.index >= start]
        if symbol not in _ALGO:
            raise KeyError(f"unknown hashpower symbol {symbol!r}; use one of {[*_ALGO, REFERENCE]}")
        return self._nicehash(_ALGO[symbol], start, end)

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        if instrument.symbol == REFERENCE:
            return CostModel(fee_bps=POOL_FEE_FRAC * 1e4, settlement="daily pool payout",
                             notes="Reference series, not tradable. The only friction on RECEIVING this revenue is the mining pool's fee: "
                                   f"ASSUMPTION {POOL_FEE_FRAC:.1%} (FPPS pools have typically charged about 2-4 %: general knowledge, not re-read "
                                   "from a pool's fee page in this session).",
                             sources=(BLOCKCHAIN,))
        return CostModel(
            fee_bps=BUYER_FEE_FRAC * 1e4,                                           # 3 % of the amount spent on the order
            fee_per_unit=NEW_ORDER_FEE_BTC * ASSUMED_BTC_USD / ASSUMED_ORDER_PH,    # the 0.00001 BTC order fee, spread over the order
            slippage_bps=50.0,                                                      # bid above the day's average to be filled
            max_participation=0.05,
            settlement="prepaid in BTC; hashrate delivered continuously; revenue paid by the buyer's pool",
            notes=("PUBLISHED FACT (NiceHash's public fee endpoint, read 2026-11-21): buyers pay 3 % of the amount spent on an order "
                   "(`buyingSpentFee` 0.03) plus a non-refundable 0.00001 BTC per new order (`buyingNonRefundableFee`); the minimum order "
                   "is 0.001 BTC. ASSUMPTIONS: the per-order fee is converted to USD per PH/s-day as one new order per day for "
                   f"{ASSUMED_ORDER_PH:g} PH/s at {ASSUMED_BTC_USD:,.0f} USD per BTC; 0.5 % slippage because a new order must outbid the "
                   "day's average paid price to attract hashrate; at most 5 % of the day's sold hashrate. NOT IN THIS MODEL: the mining "
                   f"pool's fee on the revenue leg (assumed {POOL_FEE_FRAC:.1%}; the example deducts it from the settle price), "
                   "block-finding luck, and BTC deposit/withdrawal network fees."),
            sources=(FEE_INFO_URL, f"{NICEHASH}/mining/algorithms"))
