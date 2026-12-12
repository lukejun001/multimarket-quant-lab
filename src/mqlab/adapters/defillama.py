"""DefiLlama free API — DeFi yields, lending supply rates and stablecoins, no key.

THESE ARE RATE SERIES, NOT PRICE SERIES. A yield pool's history says what a deposit was earning (percent a year) and
how much was deposited (USD); it has no open/high/low/close and cannot be marked to market from this data. A pool
is `tradable=True` only in the sense that you can deposit into it and withdraw from it.

What is served, all as `DataKind.CURVE`:
  * a yield pool (symbol = DefiLlama pool id, a UUID), `interval="1d"`: `apy`, `apy_base`, `apy_reward` in PERCENT
    per year (compounded, as served; 4.5 means 4.5 %) and `tvl_usd` in USD (for a lending pool DefiLlama's TVL is
    the money supplied and NOT lent out, i.e. supply minus borrows, not total deposits). `apy_base` is paid by the protocol
    (interest, staking rewards, swap fees); `apy_reward` is an incentive paid in a reward token and depends on that
    token's price. One snapshot a day, taken about 23:00 UTC and stamped on that day: the row for day D is known
    only at the END of day D. The current, unfinished day is dropped.
  * a stablecoin (symbol `stable:<SYMBOL>`, e.g. `stable:USDC`), `interval="1d"`: `price` (USD), `circulating`
    (tokens) and `circulating_usd`. DefiLlama stamps the value observed at 00:00 UTC; under this lab's convention
    (a row is stamped at the START of its bar and known at its end) that is the close of the PREVIOUS day, so rows
    are re-stamped one day back: the USDC depeg of 11 March 2023 is the row 2023-03-11 (0.961).
    `interval="1h"`: `price` only, from DefiLlama's coins API (an aggregated CEX+DEX price, first observation in
    each hour) — the daily series hides intraday lows (USDC touched 0.877 that morning).

Not available keyless: historical BORROW rates and utilisation (DefiLlama moved `chartLendBorrow` to its paid tier:
HTTP 402), so everything here is the SUPPLY side. No bars, so `Lab.backtest` does not apply; the example runs
`mqlab.engines.vector.run_weights` on deposit-value indices built by compounding the real daily rates
(`deposit_index`). Nothing here signs a transaction, uses a wallet or needs an RPC key.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

YIELDS = "https://yields.llama.fi"
STABLES = "https://stablecoins.llama.fi"
COINS = "https://coins.llama.fi"

#: Curated default set: (pool id, category). Ids checked against /pools on 2026-11-21.
_CURATED = (
    ("aa70268e-4b52-42bf-a116-608b370f9501", "lending_supply"),     # Aave v3 USDC, Ethereum
    ("f981a304-bb6c-45b8-b0c5-fd2f515ad23a", "lending_supply"),     # Aave v3 USDT, Ethereum
    ("3665ee7e-6c5d-49d9-abb7-c47ab5d9d4ac", "lending_supply"),     # Aave v3 DAI, Ethereum
    ("e880e828-ca59-4ec6-8d4f-27182a4dc23d", "lending_supply"),     # Aave v3 WETH, Ethereum
    ("7da72d09-56ca-4ec5-a45f-59114353e487", "lending_supply"),     # Compound v3 USDC, Ethereum
    ("4438dabc-7f0c-430b-8136-2722711ae663", "lending_supply"),     # Fluid USDC, Ethereum
    ("931ea9be-5f4d-428e-beaf-205fc5b4e2b5", "lending_supply"),     # Morpho Steakhouse USDC vault, Ethereum
    ("e26ce7d9-db75-4aa4-b1db-cc21ae17bdfb", "lending_supply"),     # SparkLend DAI, Ethereum
    ("0ed981dc-b49d-426d-ade5-6014728b1ef9", "lending_supply"),     # SparkLend USDS, Ethereum
    ("c5c74dd1-995c-4445-9d84-3e710bad7d52", "savings"),            # Spark Savings USDC, Ethereum
    ("d8c4eff5-c8a9-46fc-a888-057c4c668e72", "savings"),            # Sky Savings Rate sUSDS, Ethereum
    ("747c1d2a-c668-4682-b9f9-296708a3dd90", "liquid_staking"),     # Lido stETH
    ("d4b3c522-6127-4b89-bedf-83641cdcd2eb", "liquid_staking"),     # Rocket Pool rETH
    ("0f45d730-b279-4629-8e11-ccb5cc3038b4", "liquid_staking"),     # Coinbase cbETH
    ("46bd2bdf-6d92-4066-b482-e885ee172264", "liquid_staking"),     # ether.fi weETH
    ("0e7d0722-9054-4907-8593-567b353c0900", "liquid_staking"),     # Jito jitoSOL, Solana
    ("665dc8bc-c79d-4800-97f7-304bf368e547", "lp"),                 # Uniswap v3 USDC-WETH 0.05 %, Ethereum
    ("25171c4c-1877-449a-9f88-45a9f153ee31", "lp"),                 # Curve 3pool DAI-USDC-USDT, Ethereum
    ("57d30b9c-fc66-4ac2-b666-69ad5f410cce", "lp"),                 # Curve ETH-stETH, Ethereum
)
_CATEGORY = dict(_CURATED)
_CURATED_STABLES = ("stable:USDC", "stable:USDT", "stable:DAI")
AAVE_USDC, AAVE_USDT, COMPOUND_USDC, FLUID_USDC, MORPHO_USDC, SPARK_SAVINGS_USDC, LIDO_STETH, ROCKET_RETH = (
    _CURATED[i][0] for i in (0, 1, 4, 5, 6, 9, 11, 12))
_LENDING_PROJECTS = {"aave-v3", "aave-v2", "compound-v3", "compound-v2", "morpho-blue", "sparklend", "fluid-lending", "euler-v2", "kamino-lend", "venus-core-pool"}

#: Share of the reward-token APY that is NOT counted. 1.0 = reward yields are excluded altogether (the default
#: assumption: incentives are paid in a volatile token, must be claimed and sold, and can stop without notice).
REWARD_HAIRCUT = 1.0

#: Gas units for ONE deposit or ONE withdrawal, by category. Measured from mainnet receipts (research/defi.json, Aave v3
#: Pool, blocks 19,000,000-19,000,300): supply median 197,382 (+ ~46,000 for the ERC-20 approval), withdraw median
#: 255,572 -> 250,000 for either; assumed to hold for other lending protocols and for staking or unstaking through a
#: router. A Uniswap v3 position mint measured 437,493 (median, n=4) -> 450,000 for LP deposits.
_GAS_UNITS = {"lending_supply": 250_000, "savings": 250_000, "liquid_staking": 250_000, "lp": 450_000, "yield": 250_000}
#: Stated gas price and native-token price per chain.
#:   Ethereum 4.6 gwei x 2,750 USD: means over 2024-07-01..2026-10-31 of Blockscout's daily average gas price (median
#:     1.8; the last 365 days averaged 0.94, so this is about four times too high for late 2026 and about right as a
#:     long-run average) and of DefiLlama's daily ETH price. A constant: real gas varied more than tenfold in that period.
#:   Arbitrum 0.029 gwei: the same statistic on arbitrum.blockscout.com. Base 0.006 gwei: eth_feeHistory, 1,024 blocks
#:     on 2026-11-21. `extra_usd` is an ASSUMED allowance for the L1 data fee on rollups.
_GAS_CHAIN = {
    "Ethereum": {"gwei": 4.6, "native_usd": 2750.0, "extra_usd": 0.0},
    "Arbitrum": {"gwei": 0.029, "native_usd": 2750.0, "extra_usd": 0.01},
    "Base": {"gwei": 0.006, "native_usd": 2750.0, "extra_usd": 0.01},
}
_GAS_FLAT_USD = 0.05        # every other chain (Solana, other L2s and side chains): an ASSUMED flat cost per transaction
#: ASSUMED cost of getting into or out of the position's token, per side, in bps of the amount (not a protocol fee):
#: a liquid-staking token is usually exited by a DEX swap at a small discount; an LP deposit needs part of the money swapped.
_ENTRY_SLIPPAGE_BPS = {"liquid_staking": 5.0, "lp": 15.0}

RISKS = (
    "smart-contract and governance risk: a bug, exploit or bad parameter change can lose the whole deposit; a rate series never shows it",
    "depeg risk: the deposited stablecoin or staking token can trade below par (see the stable:<SYMBOL> series)",
    "withdrawal limits: at high utilisation a lending pool has no cash to withdraw; staking exits queue; vaults can pause",
    "rate impact: a large deposit lowers the pool's own supply rate; published rates are for the marginal small depositor",
    "bad debt can be socialised to suppliers (Morpho markets, Fluid) and incentives can stop without notice",
)


def net_rate(curve: pd.DataFrame, reward_haircut: float = REWARD_HAIRCUT) -> pd.Series:
    """The rate counted for a depositor, percent a year: the base APY plus (1 - haircut) of the reward APY."""
    reward = curve["apy_reward"].fillna(0.0)
    base = curve["apy_base"].where(curve["apy_base"].notna(), curve["apy"] - reward)
    return (base + (1.0 - reward_haircut) * reward).rename("rate_pct")


def deposit_index(curve: pd.DataFrame, reward_haircut: float = REWARD_HAIRCUT) -> pd.Series:
    """Value of 1.0 deposited before the first row, compounding the published daily rates.

    The level stamped day D is the value at the END of day D, after earning the rate published at the end of D for
    the days since the previous row (one day, or more across a gap in the source): growth = (1 + rate/100)^(days/365).
    So the return from D-1 to D depends only on a number published after D-1 closed."""
    rate = net_rate(curve, reward_haircut).dropna()
    days = rate.index.to_series().diff().dt.total_seconds().div(86400.0).fillna(1.0).to_numpy()
    growth = np.power(1.0 + rate.to_numpy().clip(min=-99.0) / 100.0, days / 365.0)
    return pd.Series(np.cumprod(growth), index=rate.index, name="deposit_index")


def rotation_weights(rates: pd.DataFrame, min_advantage_pp: float = 0.0) -> pd.DataFrame:
    """One-hot target weights: on each row, the pool with the best rate PUBLISHED ON THAT ROW among those that
    published one; a held pool is left only for one that is more than `min_advantage_pp` percentage points better.
    Row t uses rates up to t only. Give the result to an engine that trades it with a lag."""
    weights = pd.DataFrame(0.0, index=rates.index, columns=rates.columns)
    current = None
    for ts, row in rates.iterrows():
        row = row.dropna()
        if len(row):
            best = row.idxmax()
            if current is None or current not in row.index or row[best] - row[current] > min_advantage_pp:
                current = best
        if current is None:
            weights.loc[ts] = np.nan
        else:
            weights.loc[ts, current] = 1.0
    return weights


@register
class DefiLlama(MarketAdapter):
    id = "defillama"
    name = "DefiLlama yields, lending supply rates and stablecoins (free API)"
    market_types = (MarketType.YIELD, MarketType.LENDING_RATE)
    source_url = YIELDS
    access = "keyless"
    kinds = (DataKind.CURVE,)
    intervals = ("1d", "1h")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {
        MarketType.LENDING_RATE: (
            "Supply-side rates only: historical borrow APY and utilisation are behind DefiLlama's paid tier (HTTP 402). One "
            "snapshot a day (about 23:00 UTC), so intraday rate spikes are missed. A rate series, not a price: it omits "
            "smart-contract, bad-debt, depeg and withdrawal-liquidity risk and the effect of a large deposit on the rate. "
            "Gas is a stated constant per chain."),
        MarketType.YIELD: (
            "Daily APY and TVL snapshots only, no price or share-value series: a liquid-staking token's discount to par, an LP "
            "position's impermanent loss and reward-token price moves are not in the series (reward APYs depend on token "
            "prices and are excluded by default). Protocol, depeg, slashing and withdrawal-queue risk are omitted. "
            "Stablecoin prices are daily points; the hourly series is an aggregated price, not a pool price."),
    }
    verify_spec = (
        {"symbol": AAVE_USDC, "kind": "curve", "interval": "1d", "start": "2024-01-01", "end": "2025-01-01", "min_rows": 360},
        {"symbol": LIDO_STETH, "kind": "curve", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 360},
        {"symbol": "stable:USDC", "kind": "curve", "interval": "1d", "start": "2023-03-01", "end": "2023-04-01", "min_rows": 31},
    )
    research_universes: dict[str, dict[str, Any]] = {}      # curves only: the automated bar-strategy loop does not apply

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.2)
        self._pool_list: dict[str, dict[str, Any]] | None = None
        self._stable_list: dict[str, dict[str, Any]] | None = None
        self._stable_prices: list[dict[str, Any]] | None = None

    # ---- instruments --------------------------------------------------------------------------------------
    def _pools(self) -> dict[str, dict[str, Any]]:
        if self._pool_list is None:      # one 10 MB call per process: every pool DefiLlama tracks
            keep = ("pool", "project", "chain", "symbol", "tvlUsd", "apy", "apyBase", "apyReward", "rewardTokens", "poolMeta", "exposure", "stablecoin", "ilRisk", "underlyingTokens")
            self._pool_list = {p["pool"]: {k: p.get(k) for k in keep} for p in self.http.get_json(f"{YIELDS}/pools")["data"]}
        return self._pool_list

    def _stables(self) -> dict[str, dict[str, Any]]:
        if self._stable_list is None:
            assets = self.http.get_json(f"{STABLES}/stablecoins", params={"includePrices": "true"})["peggedAssets"]
            ranked = sorted(assets, key=lambda a: -float((a.get("circulating") or {}).get(a.get("pegType", ""), 0) or 0))
            self._stable_list = {}
            for a in ranked:             # the largest asset wins a shared ticker
                self._stable_list.setdefault(a["symbol"].upper(), {k: a.get(k) for k in ("id", "name", "symbol", "gecko_id", "pegType", "pegMechanism", "price")})
        return self._stable_list

    def _stable(self, symbol: str) -> dict[str, Any]:
        ticker = symbol.split(":", 1)[1].upper()
        if ticker not in self._stables():
            raise ValueError(f"{self.id}: no stablecoin with ticker {ticker!r}")
        return self._stables()[ticker]

    def instrument(self, symbol: str) -> Instrument:
        if symbol.startswith("stable:"):
            s = self._stable(symbol)
            return Instrument(adapter=self.id, symbol=f"stable:{s['symbol'].upper()}", market_type=MarketType.YIELD, name=f"{s['name']} peg price and circulating supply",
                              base=s["symbol"], quote="USD", settlement="none", tradable=False,
                              meta={"series": "reference: peg price (USD) and circulating supply; the depeg risk behind a stablecoin deposit, not a yield",
                                    "stablecoin_id": s["id"], "gecko_id": s["gecko_id"], "peg_type": s["pegType"], "peg_mechanism": s["pegMechanism"], "price_now": s["price"]})
        p = self._pools().get(symbol)
        if p is None:
            raise ValueError(f"{self.id}: no yield pool with id {symbol!r} (ids are DefiLlama UUIDs from {YIELDS}/pools)")
        category = _CATEGORY.get(symbol) or ("lending_supply" if p["project"] in _LENDING_PROJECTS else "yield")
        base, reward = p.get("apyBase") or 0.0, p.get("apyReward") or 0.0
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.LENDING_RATE if category == "lending_supply" else MarketType.YIELD,
            name=f"{p['project']} {p['symbol']} on {p['chain']}" + (f" ({p['poolMeta']})" if p.get("poolMeta") else ""),
            base=p["symbol"], quote="USD", settlement="physical", tradable=True,
            meta={"series": "RATE series (APY in percent a year, TVL in USD), not a price series; tradable only in the sense that you can deposit and withdraw",
                  "project": p["project"], "chain": p["chain"], "asset": p["symbol"], "category": category,
                  "yield_source": "base+reward" if base > 0 and reward > 0 else "reward" if reward > 0 else "base",
                  "apy_now": p.get("apy"), "apy_base_now": p.get("apyBase"), "apy_reward_now": p.get("apyReward"), "reward_tokens": p.get("rewardTokens"),
                  "tvl_usd_now": p.get("tvlUsd"), "is_stablecoin_pool": p.get("stablecoin"), "exposure": p.get("exposure"), "il_risk": p.get("ilRisk"),
                  "pool_meta": p.get("poolMeta"), "underlying_tokens": p.get("underlyingTokens"), "units": {"apy": "percent per year", "tvl_usd": "USD"}})

    def list_instruments(self, project: str | None = None, chain: str | None = None, asset: str | None = None, min_tvl_usd: float = 1e7,
                         limit: int = 50, **_: Any) -> list[Instrument]:
        """A curated set by default: stablecoin supply markets on Aave, Compound, Morpho, Spark and Fluid, the large
        liquid-staking tokens, three large LP pools, and the USDC/USDT/DAI peg series. Giving `project`, `chain` or
        `asset` searches every pool DefiLlama tracks instead (largest TVL first, at least `min_tvl_usd`, `limit` rows)."""
        if project is None and chain is None and asset is None:
            return [self.instrument(pid) for pid, _ in _CURATED if pid in self._pools()] + [self.instrument(s) for s in _CURATED_STABLES]
        hits = [p for p in self._pools().values() if (project is None or p["project"] == project) and (chain is None or p["chain"].lower() == chain.lower())
                and (asset is None or p["symbol"].upper() == asset.upper()) and (p.get("tvlUsd") or 0) >= min_tvl_usd]
        return [self.instrument(p["pool"]) for p in sorted(hits, key=lambda p: -(p.get("tvlUsd") or 0))[:limit]]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.CURVE:
            raise ValueError(f"{self.id} serves curves (rate and peg series), not {kind.value}")
        if symbol.startswith("stable:"):
            frame = self._stable_hourly(symbol, start, end) if interval == "1h" else self._stable_daily(symbol) if interval == "1d" else None
        else:
            frame = self._pool_daily(symbol) if interval == "1d" else None
        if frame is None:
            raise ValueError(f"{self.id}: interval {interval!r} is not served for {symbol} (pools: 1d; stablecoins: 1d and 1h)")
        today = pd.Timestamp.now(tz="UTC").normalize()
        keep = (frame.index < (today if interval == "1d" else pd.Timestamp.now(tz="UTC").floor("h")))      # completed periods only
        if start is not None:
            keep &= frame.index >= start
        if end is not None:
            keep &= frame.index < end
        frame = frame[keep]
        frame.attrs["allow_nonpositive"] = True      # rates can be zero
        return frame

    def _pool_daily(self, pool_id: str) -> pd.DataFrame:
        """The whole daily history of one pool (the API has no date parameters)."""
        rows = self.http.get_json(f"{YIELDS}/chart/{pool_id}")["data"]
        number = lambda v: float(v) if v is not None else np.nan
        frame = pd.DataFrame({"apy": [number(r.get("apy")) for r in rows], "apy_base": [number(r.get("apyBase")) for r in rows],
                              "apy_reward": [number(r.get("apyReward")) for r in rows], "tvl_usd": [number(r.get("tvlUsd")) for r in rows]},
                             index=to_utc_index([r["timestamp"] for r in rows]).floor("D"))
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    def _stable_daily(self, symbol: str) -> pd.DataFrame:
        s = self._stable(symbol)
        if self._stable_prices is None:      # one 6.5 MB call per process: every stablecoin's daily price
            self._stable_prices = self.http.get_json(f"{STABLES}/stablecoinprices")
        price = {int(r["date"]): float(r["prices"][s["gecko_id"]]) for r in self._stable_prices if int(r["date"]) > 0 and r["prices"].get(s["gecko_id"]) is not None}
        peg = s["pegType"]
        supply = {int(r["date"]): (r.get("totalCirculating", {}).get(peg), r.get("totalCirculatingUSD", {}).get(peg))
                  for r in self.http.get_json(f"{STABLES}/stablecoincharts/all", params={"stablecoin": s["id"]})}
        stamps = sorted(set(price) | set(supply))
        frame = pd.DataFrame({"price": [price.get(t, np.nan) for t in stamps],
                              "circulating": [float(supply[t][0]) if t in supply and supply[t][0] is not None else np.nan for t in stamps],
                              "circulating_usd": [float(supply[t][1]) if t in supply and supply[t][1] is not None else np.nan for t in stamps]},
                             index=to_utc_index(stamps, unit="s").floor("D") - pd.Timedelta(days=1))      # observed at 00:00 = the previous day's close
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    def _stable_hourly(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        if start is None:
            raise ValueError(f"{self.id}: hourly stablecoin prices need a start (at most a few weeks at a time)")
        coin = f"coingecko:{self._stable(symbol)['gecko_id']}"
        stop = end if end is not None else pd.Timestamp.now(tz="UTC")
        cursor, points = int(start.timestamp()), {}
        while cursor < int(stop.timestamp()):
            span = min(500, int(np.ceil((int(stop.timestamp()) - cursor) / 3600.0)))
            batch = self.http.get_json(f"{COINS}/chart/{coin}", params={"start": cursor, "span": span, "period": "1h"})["coins"].get(coin, {}).get("prices", [])
            for p in batch:
                points.setdefault(int(p["timestamp"]) // 3600 * 3600, float(p["price"]))      # first observation in the hour
            cursor += span * 3600
        stamps = sorted(points)
        return pd.DataFrame({"price": [points[t] for t in stamps]}, index=to_utc_index(stamps, unit="s"))

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise NotImplementedError(f"{self.id}: rate and peg series have no two-sided quote")

    # ---- frictions ----------------------------------------------------------------------------------------
    def gas_usd(self, instrument: Instrument) -> tuple[float, str]:
        """Stated cost of one deposit or withdrawal transaction in USD, and how it was built."""
        category, chain = instrument.meta.get("category", "yield"), instrument.meta.get("chain", "")
        units, g = _GAS_UNITS.get(category, 250_000), _GAS_CHAIN.get(chain)
        if g is None:
            return _GAS_FLAT_USD, f"ASSUMED flat {_GAS_FLAT_USD} USD per transaction on {chain}"
        return units * g["gwei"] * 1e-9 * g["native_usd"] + g["extra_usd"], (
            f"{units:,} gas x {g['gwei']} gwei x {g['native_usd']:,.0f} USD" + (f" + {g['extra_usd']} USD L1 data fee (assumed)" if g["extra_usd"] else ""))

    def cost_model(self, instrument: Instrument) -> CostModel:
        """Gas per deposit or withdrawal as a fixed cost per order (`min_fee`, with `fee_bps` = 0: protocols charge no
        deposit fee), plus an assumed entry/exit slippage for liquid-staking tokens and LP positions."""
        if not instrument.tradable:
            return CostModel(notes="Reference series (stablecoin peg price and supply): nothing to deposit, so no cost model applies.",
                             sources=("https://defillama.com/docs/api",))
        gas, how = self.gas_usd(instrument)
        slippage = _ENTRY_SLIPPAGE_BPS.get(instrument.meta.get("category", ""), 0.0)
        return CostModel(
            fee_bps=0.0, min_fee=gas, slippage_bps=slippage, max_participation=1.0, settlement="T+0",
            notes=(f"Each deposit and each withdrawal is one transaction costing {gas:.4f} USD of gas [{how}]; moving between two pools is two. "
                   "No protocol deposit or trading fee (published). Gas units are measured medians from mainnet receipts; the gas and native-token "
                   "prices are stated constants (long-run means, see _GAS_CHAIN), not a per-block series. "
                   + (f"Entry/exit slippage {slippage:g} bps is an ASSUMPTION for swapping into or out of the position's token. " if slippage else "")
                   + f"Reward-token APY is haircut by {REWARD_HAIRCUT:.0%} (excluded) by default in net_rate/deposit_index: an assumption. "
                   "Not modelled: the effect of a large deposit on the pool's rate, withdrawal queues, bridging between chains."),
            sources=("https://defillama.com/docs/api", "https://aave.com/docs/developers/smart-contracts/pool", "https://eips.ethereum.org/EIPS/eip-1559",
                     "https://eth.blockscout.com/stats-service/api/v1/lines/averageGasPrice", "https://arbitrum.blockscout.com/stats-service/api/v1/lines/averageGasPrice"))
