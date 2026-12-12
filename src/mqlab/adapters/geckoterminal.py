"""GeckoTerminal public API v2 — decentralised-exchange spot pools (Ethereum, Base, Arbitrum, Solana, ...), no key.

What is served
  * `DataKind.BARS`: the pool's OHLCV in **USD** (`currency=usd`), for the pool's non-stablecoin token (see
    "orientation"). `volume` is the bar's USD traded value divided by the bar's close, i.e. base-token-equivalent
    units chosen so that `volume x close` is exactly the venue's USD volume (the engine's liquidity cap is computed
    from that product). The raw figure is kept in `volume_usd`. Bars with no swap are absent in the source and stay absent.
  * `DataKind.TRADES`: the live tail only (the last 300 swaps, minutes to an hour in a busy pool). No history, no
    pagination. `history(..., "trades")` caches like everything else, so pass `refresh=True` for a fresh tail.

History depth: the keyless API refuses any `before_timestamp` older than 180 days (HTTP 401), so history is a
ROLLING window of about 180 days. For that reason `verify_spec` and `research_universes` are the most recent complete
calendar months (computed at import) rather than fixed dates: any fixed date would stop working within six months.

Orientation: a symbol is `<network>:<pool address>`. GeckoTerminal names one token "base" and the other "quote";
where its base is a stablecoin and its quote is not (for example "USDC / WETH" on Base), this adapter prices the
quote token instead, so the instrument is always the volatile asset in USD. `Instrument.meta["gt_token"]` says which.

Cost model (see `cost_model` and `cost_breakdown`): LP fee tier + gas per swap + price impact from the pool's
measured in-range depth + an MEV allowance. Nothing here signs a transaction, uses a wallet or needs an RPC key.

Rate limit: about 8 calls a minute were accepted from this machine on 2026-11-21 (HTTP 429 beyond that), so the
client waits 8 s between calls and backs off for 30 s on a 429. A cold run is slow by design.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.geckoterminal.com/api/v2"
_HEADERS = {"Accept": "application/json;version=20230302"}
_INTERVALS = {"1m": ("minute", 1, 60), "5m": ("minute", 5, 300), "15m": ("minute", 15, 900),
              "1h": ("hour", 1, 3600), "4h": ("hour", 4, 14400), "1d": ("day", 1, 86400)}
WALL_DAYS = 180
_STABLES = {"USDC", "USDT", "DAI", "USDBC", "USDS", "USDE", "USDC.E", "USDT0", "PYUSD", "FDUSD", "USD1", "RLUSD", "GHO", "FRAX", "LUSD"}

#: Curated deep pools: (symbol, what it is). Checked against the API on 2026-11-21.
_CURATED = (
    ("eth:0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640", "Uniswap v3 WETH/USDC 0.05 % (Ethereum)"),
    ("eth:0x4e68ccd3e89f51c3074ca5072bbac773960dfa36", "Uniswap v3 WETH/USDT 0.3 % (Ethereum)"),
    ("eth:0x11b815efb8f581194ae79006d24e0d814b7697f6", "Uniswap v3 WETH/USDT 0.05 % (Ethereum)"),
    ("eth:0xcbcdf9626bc03e24f779434178a73a0b4bad62ed", "Uniswap v3 WBTC/WETH 0.3 % (Ethereum)"),
    ("eth:0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc", "Uniswap v2 WETH/USDC constant product (Ethereum)"),
    ("base:0xd0b53d9277642d899df5c87a3966a349a798f224", "Uniswap v3 WETH/USDC 0.05 % (Base)"),
    ("base:0xb2cc224c1c9fee385f8ad6a55b4d94e92359dc59", "Aerodrome Slipstream WETH/USDC (Base)"),
    ("arbitrum:0xc6962004f452be9203591991d15f6b388e09e8d0", "Uniswap v3 WETH/USDC 0.05 % (Arbitrum)"),
    ("arbitrum:0x2f5e87c9312fa29aed5c179e456625d79015299c", "Uniswap v3 WBTC/WETH 0.05 % (Arbitrum)"),
    ("solana:Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE", "Orca Whirlpool SOL/USDC (Solana)"),
    ("solana:58oQChx4yWmvKdwLLZzBi4ChoCc2fqCUWBkwMihLYQo2", "Raydium v4 SOL/USDC constant product (Solana)"),
)
ETH_USDC, BASE_USDC, ARB_USDC, SOL_USDC, ETH_USDC_V2 = (_CURATED[i][0] for i in (0, 5, 7, 9, 4))

#: Constant-product DEXes (x*y=k over the whole price range) and their published LP fee in bps. For these the reported
#: reserves ARE the depth and the API gives no fee tier.
_CONSTANT_PRODUCT_FEE_BPS = {"uniswap_v2": 30.0, "sushiswap": 30.0, "raydium": 25.0, "pancakeswap_v2": 25.0}

#: Gas per swap. `units` x `gwei` x native-token USD price (+ `extra_usd`); Solana is a flat native amount.
#:   units 200,000: between a single-hop Uniswap v3 swap (110-190k) and the whole-transaction median of 236,525
#:     measured from receipts (n=8, blocks 17,000,000-17,000,020, routers and multi-hops included) in research/defi.json.
#:   eth 0.9 gwei: mean of Blockscout's daily "average gas price" 2026-05-24..2026-11-20 (median 0.77, p10-p90 0.49-1.37).
#:   arbitrum 0.024 gwei: same statistic on arbitrum.blockscout.com (median 0.020); 300k units because Arbitrum
#:     expresses its L1 data component as extra gas (assumption).
#:   base 0.006 gwei: eth_feeHistory over 1,024 blocks on 2026-11-21 (base fee 0.005 + median tip 0.001); plus an
#:     ASSUMED 0.005 USD for the OP-stack L1 data fee, which the L2 gas price does not include.
#:   solana: 5,000 lamports per signature (published) + an ASSUMED 50,000 lamports of priority fee / tip.
#:   mev_bps: ASSUMED sandwich/back-run allowance, charged as slippage. No free labelled MEV dataset exists; a public
#:     mempool (Ethereum) or Jito bundles (Solana) expose a swap more than a first-come-first-served L2 sequencer.
_GAS = {
    "eth": {"units": 200_000, "gwei": 0.9, "extra_usd": 0.0, "mev_bps": 3.0},
    "arbitrum": {"units": 300_000, "gwei": 0.024, "extra_usd": 0.0, "mev_bps": 1.0},
    "base": {"units": 200_000, "gwei": 0.006, "extra_usd": 0.005, "mev_bps": 1.0},
    "solana": {"native": 0.000055, "extra_usd": 0.0, "mev_bps": 3.0},
}
_GAS_UNKNOWN = {"flat_usd": 0.05, "mev_bps": 3.0}      # any other network: a flat assumption, flagged in the notes
MAX_PARTICIPATION = 0.10                                # assumption: at most 10 % of a bar's swap volume
COMPONENTS = ("lp_fee", "gas", "impact", "mev")


def month_start(offset: int = 0) -> pd.Timestamp:
    """00:00 UTC on the first day of the month `offset` months from the current one (0 = this month, -2 = two back)."""
    now = pd.Timestamp.now(tz="UTC")
    return (pd.Timestamp(year=now.year, month=now.month, day=1, tz="UTC") + pd.DateOffset(months=offset)).normalize()


def _date(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


#: The two most recent complete calendar months (verification) and the four most recent (research / the example):
#: always inside the 180-day wall whatever the day of the month.
VERIFY_START, VERIFY_END, HISTORY_START = _date(month_start(-2)), _date(month_start(0)), _date(month_start(-4))


def fit_depth(trades: pd.DataFrame) -> dict[str, Any]:
    """In-range depth and fee tier implied by a run of consecutive swaps.

    Inside one liquidity range an AMM behaves like a constant-product pool with VIRTUAL reserves, so a swap of q USD
    moves the pool price by 2q/D and is itself filled q/D away from the starting price (D = virtual reserve of one
    side, in USD), and a buy is filled at mid x (1+f), a sell at mid x (1-f). For consecutive swaps i, i+1 with
    signs s (+1 buys the instrument's base token):

        ln(px[i+1] / px[i]) = f (s[i+1] - s[i]) + (s[i] q[i] + s[i+1] q[i+1]) / D

    Least squares on the two regressors gives f and 1/D. Two passes drop the worst 10 % of residuals (swaps missing
    from the feed, or mis-ordered inside a Solana slot). `ok` is False when the fit is not usable."""
    out: dict[str, Any] = {"ok": False, "n_swaps": int(len(trades))}
    if len(trades) < 60:
        return out
    s = np.where(trades["side"].to_numpy() == "buy", 1.0, -1.0)
    signed = s * trades["volume_usd"].to_numpy(dtype=float)
    y = np.diff(np.log(trades["price_quote"].to_numpy(dtype=float)))
    X = np.column_stack([np.diff(s), signed[1:] + signed[:-1]])
    keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
    beta, r2 = np.zeros(2), 0.0
    for trim in (True, True, False):
        if keep.sum() < 50:
            return out
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        residual = y - X @ beta
        total = float((y[keep] ** 2).sum())
        r2 = 1.0 - float((residual[keep] ** 2).sum()) / total if total > 0 else 0.0
        if trim:
            keep &= np.abs(residual) <= np.quantile(np.abs(residual[keep]), 0.9)
    out.update(n_fit=int(keep.sum()), r2=r2, fee_bps=float(beta[0] * 1e4), depth_usd=float(1.0 / beta[1]) if beta[1] > 0 else math.inf,
               first_ts=trades.index[0].isoformat(), last_ts=trades.index[-1].isoformat())
    out["ok"] = bool(beta[1] > 0 and r2 >= 0.9 and 0.0 <= out["fee_bps"] <= 150.0)
    return out


@register
class GeckoTerminal(MarketAdapter):
    id = "geckoterminal"
    name = "GeckoTerminal DEX pools (public API v2)"
    market_types = (MarketType.DEX_SPOT,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.TRADES)
    intervals = tuple(_INTERVALS)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.DEX_SPOT: (
        "Keyless history is a rolling window of about 180 days per pool (older requests are refused). Bars are "
        "aggregated USD OHLCV, not per-swap or tick-level pool state; there is no historical liquidity distribution, "
        "so price impact uses the pool's CURRENT in-range depth (fitted from its last 300 swaps, or its reserves) for "
        "the whole backtest and assumes liquidity is flat across the ticks a trade crosses. Gas is a stated typical "
        "cost per chain, not a per-block series; MEV is an assumed allowance; every order is modelled as one swap in one "
        "pool (no order splitting or routing). Trades are a live tail only.")}
    verify_spec = (
        {"symbol": ETH_USDC, "kind": "bars", "interval": "1d", "start": VERIFY_START, "end": VERIFY_END, "min_rows": 55},
        {"symbol": SOL_USDC, "kind": "bars", "interval": "1d", "start": VERIFY_START, "end": VERIFY_END, "min_rows": 55},
        {"symbol": ETH_USDC, "kind": "bars", "interval": "1h", "start": _date(month_start(0) - pd.Timedelta(days=7)), "end": VERIFY_END, "min_rows": 160},
    )
    research_universes = {
        "deep_pools": {"symbols": [ETH_USDC, BASE_USDC, ARB_USDC, SOL_USDC], "interval": "1d", "start": HISTORY_START, "end": VERIFY_END},
        "eth_mainnet": {"symbols": [s for s, _ in _CURATED[:4]], "interval": "1d", "start": HISTORY_START, "end": VERIFY_END},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=8.0, retries=0)
        self._pools: dict[str, dict[str, Any]] = {}
        self._tails: dict[str, tuple[float, pd.DataFrame]] = {}
        self._depths: dict[str, dict[str, Any]] = {}

    # ---- transport ----------------------------------------------------------------------------------------
    def _get(self, path: str, **params: Any) -> Any:
        """One GET with the API's version header. A 429 or a network error waits 30 s (then 60 s, 90 s) and retries."""
        for attempt in range(4):
            try:
                return self.http.get_json(BASE + path, params=params, headers=_HEADERS)
            except HttpError as exc:
                if exc.status not in (429, None, 500, 502, 503, 504) or attempt == 3:
                    raise
                time.sleep(30.0 * (attempt + 1))
        raise AssertionError("unreachable")

    @staticmethod
    def _split(symbol: str) -> tuple[str, str]:
        network, sep, address = symbol.partition(":")
        if not sep or not address:
            raise ValueError(f"symbol must be '<network>:<pool address>', got {symbol!r}")
        return network, address.lower() if address.startswith("0x") else address      # Solana addresses are case-sensitive

    def _key(self, symbol: str) -> str:
        return ":".join(self._split(symbol))

    # ---- instruments --------------------------------------------------------------------------------------
    def _ingest(self, network: str, payload: dict[str, Any]) -> list[str]:
        included = {x["id"]: x.get("attributes", {}) for x in payload.get("included", [])}
        data = payload["data"] if isinstance(payload["data"], list) else [payload["data"]]
        keys = []
        for pool in data:
            a, rel = pool["attributes"], pool.get("relationships", {})
            net = pool["id"].split("_", 1)[0] if network == "" else network
            ref = lambda name: included.get(((rel.get(name) or {}).get("data") or {}).get("id", ""), {})
            key = self._key(f"{net}:{a['address']}")
            self._pools[key] = {"attributes": a, "base": ref("base_token"), "quote": ref("quote_token"),
                                "dex": ((rel.get("dex") or {}).get("data") or {}).get("id", ""), "network": net}
            keys.append(key)
        return keys

    def _pool(self, symbol: str) -> dict[str, Any]:
        key = self._key(symbol)
        if key not in self._pools:
            network, address = self._split(symbol)
            curated = [self._split(s)[1] for s, _ in _CURATED if s.startswith(network + ":")]
            if address in curated:                     # one call for every curated pool on the network
                self._ingest(network, self._get(f"/networks/{network}/pools/multi/{','.join(curated)}", include="base_token,quote_token,dex"))
            if key not in self._pools:
                self._ingest(network, self._get(f"/networks/{network}/pools/{address}", include="base_token,quote_token,dex"))
        return self._pools[key]

    def instrument(self, symbol: str) -> Instrument:
        pool = self._pool(symbol)
        a, network = pool["attributes"], pool["network"]
        gt_base, gt_quote = pool["base"].get("symbol", ""), pool["quote"].get("symbol", "")
        flip = gt_base.upper() in _STABLES and gt_quote.upper() not in _STABLES
        base, quote = (pool["quote"], pool["base"]) if flip else (pool["base"], pool["quote"])
        num = lambda v: float(v) if v not in (None, "") else None
        native_per_base, usd_per_base = num(a.get("base_token_price_native_currency")), num(a.get("base_token_price_usd"))
        fee_pct = num(a.get("pool_fee_percentage"))
        return Instrument(
            adapter=self.id, symbol=self._key(symbol), market_type=MarketType.DEX_SPOT,
            name=f"{a.get('name', '')} on {pool['dex']} ({network})", base=base.get("symbol", ""), quote=quote.get("symbol", ""), settlement="physical",
            meta={"network": network, "address": a["address"], "dex": pool["dex"], "pool_name": a.get("name"),
                  "amm": "constant_product" if pool["dex"] in _CONSTANT_PRODUCT_FEE_BPS else "concentrated_or_other",
                  "fee_pct": fee_pct, "reserve_usd": num(a.get("reserve_in_usd")), "volume_usd_24h": num((a.get("volume_usd") or {}).get("h24")),
                  "base_token": base.get("address"), "quote_token": quote.get("address"), "base_decimals": base.get("decimals"),
                  "gt_token": "quote" if flip else "base", "price_currency": "USD",
                  "spot_usd": num(a.get("quote_token_price_usd") if flip else a.get("base_token_price_usd")),
                  "native_usd": usd_per_base / native_per_base if usd_per_base and native_per_base else None,
                  "pool_created_at": a.get("pool_created_at"), "snapshot": "reserve, volume and prices are a snapshot at metadata fetch time"})

    def list_instruments(self, network: str | None = None, top: bool = False, search: str | None = None, **_: Any) -> list[Instrument]:
        """A curated set of deep pools on Ethereum, Base, Arbitrum and Solana by default (optionally one `network`).
        `top=True` with a `network` lists that network's current top pools (one page, 20 pools); `search="weth usdc"`
        runs the API's pool search (optionally within `network`)."""
        if search:
            keys = self._ingest("", self._get("/search/pools", query=search, include="base_token,quote_token,dex", **({"network": network} if network else {})))
        elif top:
            if not network:
                raise ValueError("top=True needs a network, e.g. network='eth'")
            keys = self._ingest(network, self._get(f"/networks/{network}/pools", page=1, include="base_token,quote_token,dex"))
        else:
            keys = [s for s, _ in _CURATED if network is None or s.startswith(network + ":")]
        return [self.instrument(k) for k in keys]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is DataKind.TRADES:
            tail = self._tail(symbol, fresh=True)
            keep = np.ones(len(tail), dtype=bool)
            if start is not None:
                keep &= tail.index >= start
            if end is not None:
                keep &= tail.index < end
            return tail[keep]
        if kind is not DataKind.BARS:
            raise ValueError(f"{self.id} serves bars and trades, not {kind.value}")
        return self._bars(symbol, start, end, interval)

    def _bars(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """USD OHLCV with bar start in [start, end), paged backwards 1,000 bars at a time to the 180-day wall.
        Only completed bars are returned. `start=None` means "back to the wall"."""
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {list(_INTERVALS)}")
        unit, aggregate, step = _INTERVALS[interval]
        network, address = self._split(symbol)
        token = self.instrument(symbol).meta["gt_token"]
        now = int(time.time())
        wall = now - WALL_DAYS * 86400 + 3600
        end_s = min(int(end.timestamp()) if end is not None else now, now)
        start_s = int(start.timestamp()) if start is not None else wall
        if end_s - 1 < wall:
            raise ValueError(f"{self.id}: the keyless API only serves the past {WALL_DAYS} days; nothing before "
                             f"{pd.Timestamp(wall, unit='s', tz='UTC'):%Y-%m-%d} can be fetched (requested end {end})")
        rows: dict[int, list[float]] = {}
        before = end_s - 1                                # `before_timestamp` is inclusive of a bar starting exactly then
        while before >= wall:
            batch = self._get(f"/networks/{network}/pools/{address}/ohlcv/{unit}", aggregate=aggregate, limit=1000,
                              before_timestamp=before, currency="usd", token=token)["data"]["attributes"]["ohlcv_list"]
            if not batch:
                break
            rows.update({int(r[0]): r for r in batch})
            oldest = min(int(r[0]) for r in batch)
            if oldest <= start_s or len(batch) < 1000:
                break
            before = oldest - 1
        keep = sorted(t for t in rows if start_s <= t < end_s and t + step <= now)      # in range, and the bar has closed
        close = np.array([float(rows[t][4]) for t in keep])
        volume_usd = np.array([float(rows[t][5]) for t in keep])
        return pd.DataFrame({
            "open": [float(rows[t][1]) for t in keep], "high": [float(rows[t][2]) for t in keep], "low": [float(rows[t][3]) for t in keep],
            "close": close, "volume": volume_usd / close if len(keep) else volume_usd, "volume_usd": volume_usd,
        }, index=to_utc_index(keep, unit="s"))

    def _tail(self, symbol: str, fresh: bool = False) -> pd.DataFrame:
        """The last 300 swaps in pool order. `price` is the USD execution price of the instrument's base token,
        `size` its amount, `side` buy/sell of that token, `price_quote` the exact quote-per-base ratio of the amounts.
        Kept in memory for a minute so one request serves both the trades frame and the depth fit."""
        key = self._key(symbol)
        cached = self._tails.get(key)
        if cached and (time.time() - cached[0] < (60.0 if fresh else 3600.0)):
            return cached[1]
        network, address = self._split(symbol)
        base_token = str(self.instrument(symbol).meta["base_token"])
        raw = self._get(f"/networks/{network}/pools/{address}/trades")["data"]
        records = []
        for order, trade in enumerate(reversed(raw)):      # served newest first
            a, parts = trade["attributes"], trade["id"].split("_")
            buy = a["to_token_address"].lower() == base_token.lower()
            base_amount, quote_amount = (float(a["to_token_amount"]), float(a["from_token_amount"])) if buy else (float(a["from_token_amount"]), float(a["to_token_amount"]))
            if base_amount <= 0 or quote_amount <= 0:
                continue
            log_index = int(parts[-2]) if len(parts) >= 5 and parts[-2].isdigit() else order
            records.append({"ts": a["block_timestamp"], "price": float(a["volume_in_usd"]) / base_amount, "size": base_amount, "side": "buy" if buy else "sell",
                            "price_quote": quote_amount / base_amount, "volume_usd": float(a["volume_in_usd"]), "block": int(a["block_number"]),
                            "log_index": log_index, "tx_hash": a["tx_hash"]})
        frame = pd.DataFrame(records, columns=["ts", "price", "size", "side", "price_quote", "volume_usd", "block", "log_index", "tx_hash"])
        frame = frame.sort_values(["block", "log_index"], kind="stable")
        frame.index = to_utc_index(frame.pop("ts"))
        self._tails[key] = (time.time(), frame)
        return frame

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The pool's current USD price widened by the LP fee on each side (an AMM's "spread" is its fee). Read-only."""
        self._pools.pop(self._key(symbol), None)
        inst = self.instrument(symbol)
        fee = self._fee_bps(inst)[0] / 1e4
        return {"bid": inst.meta["spot_usd"] * (1 - fee), "ask": inst.meta["spot_usd"] * (1 + fee), "ts": pd.Timestamp.now(tz="UTC").isoformat(), "source": "pool_spot"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def depth(self, symbol: str) -> dict[str, Any]:
        """Depth of one side of the pool in USD: the `D` in "a swap of q USD is filled q/(D+q) away from the pool price".

        Constant-product pools (Uniswap v2, Raydium v4): D = half the reported reserves — exact for x*y=k.
        Every other pool (Uniswap v3 and other concentrated-liquidity designs): D is the VIRTUAL in-range reserve fitted
        from the pool's last 300 swaps (`fit_depth`); if that fit is not usable, half the reported reserves is used and
        flagged. One request per pool per process."""
        key = self._key(symbol)
        if key not in self._depths:
            meta = self.instrument(symbol).meta
            half = (meta.get("reserve_usd") or 0.0) / 2.0
            if meta["amm"] == "constant_product":
                result = {"depth_usd": half, "source": "reserves (constant product: exact)"}
            else:
                try:
                    fit = fit_depth(self._tail(symbol))
                except HttpError as exc:
                    fit = {"ok": False, "error": str(exc)[:120]}
                result = ({**fit, "source": "swaps (virtual in-range reserve fitted from the last swaps)"} if fit["ok"] else
                          {**fit, "depth_usd": half, "source": "reserves (fallback: swap fit unusable; treats the pool as constant product)"})
            result["half_reserve_usd"] = half
            self._depths[key] = result
        return self._depths[key]

    def _fee_bps(self, instrument: Instrument, depth: dict[str, Any] | None = None) -> tuple[float, str]:
        meta = instrument.meta
        if meta.get("fee_pct") is not None:
            return float(meta["fee_pct"]) * 100.0, "pool fee tier from the API"
        if meta["dex"] in _CONSTANT_PRODUCT_FEE_BPS:
            return _CONSTANT_PRODUCT_FEE_BPS[meta["dex"]], f"published {meta['dex']} fee (the API gives none)"
        depth = depth if depth is not None else self.depth(instrument.symbol)
        if depth.get("ok"):
            return round(depth["fee_bps"], 2), "fee implied by the pool's last swaps (the API gives none)"
        return 30.0, "ASSUMED 0.30 % (no fee tier from the API and no usable swap fit)"

    def gas_usd(self, instrument: Instrument) -> tuple[float, str]:
        """Typical cost of one swap transaction in USD, and how it was built (see `_GAS`)."""
        network, native = instrument.meta["network"], instrument.meta.get("native_usd")
        g = _GAS.get(network)
        if g is None or not native:
            return _GAS_UNKNOWN["flat_usd"], f"ASSUMED flat {_GAS_UNKNOWN['flat_usd']} USD (no gas figures for network {network!r})"
        if "native" in g:
            return g["native"] * native, f"{g['native']} native x {native:,.2f} USD"
        usd = g["units"] * g["gwei"] * 1e-9 * native + g["extra_usd"]
        return usd, f"{g['units']:,} gas x {g['gwei']} gwei x {native:,.2f} USD" + (f" + {g['extra_usd']} USD L1 data fee" if g["extra_usd"] else "")

    def cost_breakdown(self, symbol: str, notional_usd: float) -> dict[str, float]:
        """Estimated cost in USD of ONE swap of `notional_usd`, by component (the same numbers `cost_model` charges)."""
        inst = self.instrument(symbol)
        depth = self.depth(symbol)
        out = {"lp_fee": notional_usd * self._fee_bps(inst, depth)[0] / 1e4, "gas": self.gas_usd(inst)[0],
               "impact": notional_usd * notional_usd / (depth["depth_usd"] + notional_usd) if depth["depth_usd"] > 0 else notional_usd,
               "mev": notional_usd * _GAS.get(inst.meta["network"], _GAS_UNKNOWN)["mev_bps"] / 1e4}
        out["total"] = sum(out.values())
        return out

    def cost_model(self, instrument: Instrument, components: tuple[str, ...] = COMPONENTS) -> CostModel:
        """LP fee + gas + depth-based impact + MEV allowance for one pool. `components` selects a subset, so an
        example can show how much of the cost each part is.

        How it maps onto `CostModel` (which has no field for "impact linear in trade size over pool depth", and whose
        `min_fee` is a floor rather than an addition):
          * `fee_fn(price, quantity)` charges, per order of notional N: N x fee tier + gas + N x N/(D + N). These land
            in the engine's "fees" bucket. `fee_bps` and `min_fee` carry the fee tier and the gas for reference.
          * `slippage_bps` is the MEV allowance (the engine's "spread_slippage_impact" bucket).
          * `half_spread_bps` = 0 (an AMM quotes no spread; the fee is the spread) and `impact_coeff` = 0 (the
            square-root-of-participation law is the wrong shape for an AMM, whose impact depends on depth, not volume).
          * `max_participation` caps a trade at 10 % of the bar's swap volume (assumption)."""
        unknown = set(components) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown cost components {sorted(unknown)}; choose from {COMPONENTS}")
        depth = self.depth(instrument.symbol)
        fee_bps, fee_source = self._fee_bps(instrument, depth)
        gas, gas_source = self.gas_usd(instrument)
        mev_bps = _GAS.get(instrument.meta["network"], _GAS_UNKNOWN)["mev_bps"]
        D = float(depth["depth_usd"])
        use_fee, use_gas, use_impact = (fee_bps if "lp_fee" in components else 0.0), (gas if "gas" in components else 0.0), "impact" in components

        def fee_fn(price: float, quantity: float) -> float:
            notional = abs(price * quantity)
            impact = (notional * notional / (D + notional) if D > 0 else notional) if use_impact else 0.0
            return notional * use_fee / 1e4 + use_gas + impact

        half = depth["half_reserve_usd"]
        notes = (
            f"Per swap of notional N USD: LP fee {fee_bps:g} bps [{fee_source}] + gas {gas:.4f} USD [{gas_source}; typical figures, see _GAS] "
            f"+ impact N/(D+N) with D = {D:,.0f} USD [{depth['source']}"
            + (f"; fit R2 {depth['r2']:.3f} on {depth['n_fit']} swaps, implied fee {depth['fee_bps']:.2f} bps" if depth.get("ok") else "")
            + f"; half the reported reserves is {half:,.0f} USD] + MEV allowance {mev_bps:g} bps [assumption]. "
            "Published or measured: the fee tier, the reserves, the swaps behind D, gas units and gas prices. Assumed: liquidity is flat across "
            "the ticks a trade crosses and equal to today's for the whole backtest; the L1 data fee on Base; Solana priority fee; the MEV "
            "allowance; the 10 % volume cap; and that each order is ONE swap in ONE pool (no splitting across blocks, no routing across "
            "pools), so impact at large size is an upper bound for a patient trader. fee_fn carries fee + gas + impact (fee_bps and min_fee "
            "are shown for reference only)."
            + ("" if set(components) == set(COMPONENTS) else f" COMPONENTS LIMITED TO {sorted(components)} (for cost attribution)."))
        return CostModel(
            fee_bps=use_fee, min_fee=use_gas, fee_fn=fee_fn, half_spread_bps=0.0, slippage_bps=mev_bps if "mev" in components else 0.0,
            impact_coeff=0.0, max_participation=MAX_PARTICIPATION, settlement="T+0", notes=notes,
            sources=("https://www.geckoterminal.com/dex-api", "https://docs.uniswap.org/concepts/protocol/fees",
                     "https://uniswap.org/whitepaper-v3.pdf", "https://eth.blockscout.com/stats-service/api/v1/lines/averageGasPrice",
                     "https://arbitrum.blockscout.com/stats-service/api/v1/lines/averageGasPrice", "https://docs.optimism.io/stack/transactions/fees",
                     "https://solana.com/docs/core/fees", "https://arxiv.org/abs/2009.14021"))
