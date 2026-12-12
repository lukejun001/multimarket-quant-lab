"""GeckoTerminal DEX pools against the real public API. Nothing here is mocked.

The keyless API serves a rolling 180 days, so the windows are the most recent complete calendar months (the same
ones the adapter's `verify_spec` uses) rather than fixed dates. The API accepts about 8 calls a minute, so a cold run
of this module takes a few minutes.
"""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters import geckoterminal as gt
from mqlab.http import http
from mqlab.types import DataKind
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

START, END = gt.VERIFY_START, gt.VERIFY_END
DAYS = (pd.Timestamp(END) - pd.Timestamp(START)).days
ID = "geckoterminal:"


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("geckoterminal")


def _closes(adapter, symbol, interval="1d", start=START, end=END):
    return adapter.history(symbol, "bars", start, end, interval)["close"]


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    eth, sol, hourly = result.checks
    for check in (eth, sol):
        assert check["rows"] == DAYS and check["first_ts"].startswith(START)
        assert check["last_ts"].startswith((pd.Timestamp(END) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))      # end is exclusive
    assert hourly["rows"] == 168 and hourly["last_ts"].startswith((pd.Timestamp(END) - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT23"))


def test_daily_bars_are_complete_canonical_and_in_usd(adapter):
    df = adapter.history(gt.ETH_USDC, "bars", START, END, "1d")
    assert_canonical_bars(df, min_rows=DAYS)
    assert len(df) == DAYS and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()       # a liquid pool has no gaps
    assert df.index[0] == pd.Timestamp(START, tz="UTC") and df.index[-1] == pd.Timestamp(END, tz="UTC") - pd.Timedelta("1D")
    assert ((df["volume"] * df["close"] - df["volume_usd"]).abs() <= 1e-6 * df["volume_usd"]).all()      # volume x close IS the USD traded value
    assert df["volume_usd"].min() > 1e6                                                                   # a deep pool trades millions a day
    hourly = adapter.history(gt.ETH_USDC, "bars", pd.Timestamp(END) - pd.Timedelta(days=7), END, "1h")
    assert len(hourly) == 168 and (hourly.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()


def test_dex_prices_agree_with_binance_spot(adapter):
    """DEX-CEX parity: the mainnet WETH/USDC pool against Binance ETHUSDT — different venues, one arbitraged price."""
    binance = adapters.get("binance_spot")
    for interval, start, tolerance in (("1d", START, 0.005), ("1h", (pd.Timestamp(END) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"), 0.005)):
        joined = pd.concat([_closes(adapter, gt.ETH_USDC, interval, start), binance.history("ETHUSDT", "bars", start, END, interval)["close"]],
                           axis=1, keys=["dex", "cex"]).dropna()
        gap = (joined["dex"] / joined["cex"] - 1).abs()
        assert len(joined) >= (DAYS if interval == "1d" else 168) - 1
        assert gap.max() < tolerance and gap.median() < 0.0015, gap.describe()


def test_same_pair_agrees_across_networks_and_dexes(adapter):
    """WETH priced in four different pools — Uniswap v3 on mainnet, Base and Arbitrum, and Uniswap v2 on mainnet."""
    panel = pd.DataFrame({s: _closes(adapter, s) for s in (gt.ETH_USDC, gt.BASE_USDC, gt.ARB_USDC, gt.ETH_USDC_V2)})
    assert len(panel[[gt.ETH_USDC, gt.BASE_USDC, gt.ARB_USDC]].dropna()) == DAYS      # the three v3 pools have every day
    v2 = panel[gt.ETH_USDC_V2].dropna()      # the source holds a shorter history for the v2 pool (from 2026-10-09 when checked on 2026-11-21)
    assert len(v2) >= 15 and (v2.index.to_series().diff().dropna() == pd.Timedelta("1D")).all() and v2.index[-1] == panel.index[-1]
    gap = panel.div(panel[gt.ETH_USDC], axis=0).sub(1).abs()
    assert gap.max().max() < 0.01 and gap.median().max() < 0.002, gap.describe()
    sol = adapter.history(gt.SOL_USDC, "bars", START, END, "1d")
    cex = adapters.get("binance_spot").history("SOLUSDT", "bars", START, END, "1d")["close"]
    sol_gap = (sol["close"] / cex - 1).abs().dropna()      # measured 2026-09..10: median 0.05 %, worst day 0.54 % (USDC pool vs a USDT book)
    assert len(sol) == DAYS and len(sol_gap) == DAYS and sol_gap.max() < 0.01 and sol_gap.median() < 0.002, sol_gap.describe()


def test_instrument_metadata_comes_from_the_pool(adapter):
    eth, base, v2, sol = (adapter.instrument(s) for s in (gt.ETH_USDC, gt.BASE_USDC, gt.ETH_USDC_V2, gt.SOL_USDC))
    assert (eth.base, eth.quote, eth.market_type.value, eth.meta["dex"], eth.meta["fee_pct"]) == ("WETH", "USDC", "dex_spot", "uniswap_v3", 0.05)
    assert (base.base, base.quote, base.meta["gt_token"]) == ("WETH", "USDC", "quote")       # GeckoTerminal lists this pool as USDC / WETH
    assert (v2.meta["amm"], v2.meta["fee_pct"], sol.base, sol.meta["network"]) == ("constant_product", None, "SOL", "solana")
    for inst in (eth, base, v2, sol):
        assert inst.meta["reserve_usd"] > 1e6 and inst.meta["native_usd"] > 0 and inst.id == ID + inst.symbol
    symbols = {i.symbol for i in adapter.list_instruments()}
    assert {gt.ETH_USDC, gt.BASE_USDC, gt.ARB_USDC, gt.SOL_USDC} <= symbols and {s.split(":")[0] for s in symbols} == {"eth", "base", "arbitrum", "solana"}


def test_cost_model_is_fee_tier_plus_gas_plus_depth_impact(adapter):
    eth, base, v2, sol = (adapter.instrument(s) for s in (gt.ETH_USDC, gt.BASE_USDC, gt.ETH_USDC_V2, gt.SOL_USDC))
    costs = {i.symbol: adapter.cost_model(i) for i in (eth, base, v2, sol)}
    assert costs[gt.ETH_USDC].fee_bps == 5.0 and costs[gt.BASE_USDC].fee_bps == 5.0 and costs[gt.ETH_USDC_V2].fee_bps == 30.0
    assert 1.0 <= costs[gt.SOL_USDC].fee_bps <= 30.0                     # Orca gives no tier through the API: implied from swaps
    gas = {s: c.min_fee for s, c in costs.items()}
    assert 0.02 < gas[gt.ETH_USDC] < 5.0 and gas[gt.BASE_USDC] < gas[gt.ETH_USDC] / 10 and gas[gt.SOL_USDC] < gas[gt.ETH_USDC] / 10
    for c in costs.values():
        assert c.sources and c.slippage_bps > 0 and 0 < c.max_participation <= 0.1 and "assum" in c.notes.lower()
    # constant product: the depth IS half the reserves
    assert adapter.depth(gt.ETH_USDC_V2)["depth_usd"] == pytest.approx(v2.meta["reserve_usd"] / 2)
    # one swap, by component: gas is the largest part of a 100 USD swap on mainnet, impact of a 1,000,000 USD one, and
    # the engine-facing fee formula charges exactly fee + gas + impact
    small, large = adapter.cost_breakdown(gt.ETH_USDC, 100.0), adapter.cost_breakdown(gt.ETH_USDC, 1_000_000.0)
    assert max(small, key=lambda k: small[k] if k != "total" else 0) == "gas"
    assert max(large, key=lambda k: large[k] if k != "total" else 0) == "impact"
    price = eth.meta["spot_usd"]
    assert costs[gt.ETH_USDC].fee(price, 1_000_000.0 / price) == pytest.approx(large["lp_fee"] + large["gas"] + large["impact"], rel=1e-9)
    on_base = adapter.cost_breakdown(gt.BASE_USDC, 100.0)
    assert on_base["gas"] < on_base["lp_fee"] < small["gas"]             # on an L2 the fee tier, not gas, is what a small swap pays


def test_depth_fitted_from_swaps_matches_onchain_liquidity_and_the_fee_tier(adapter):
    """Independent check of the impact number: the virtual USDC reserve implied by the pool's last swaps against the
    pool contract's own `liquidity()` and `slot0()` read from a keyless public RPC, and the implied fee against the tier."""
    depth = adapter.depth(gt.ETH_USDC)
    assert depth["ok"] and depth["r2"] > 0.9 and depth["n_fit"] >= 100
    assert abs(depth["fee_bps"] - 5.0) < 0.5                             # the pool's fee tier is 0.05 %

    def call(data):
        reply = http.post_json("https://mainnet.gateway.tenderly.co", {"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [
            {"to": gt.ETH_USDC.split(":")[1], "data": data}, "latest"]})
        return reply["result"]
    sqrt_price = int(call("0x3850c7bd")[2:66], 16) / 2 ** 96             # slot0(): sqrt(token1/token0) in raw units; token0 = USDC
    virtual_usdc = int(call("0x1a686502"), 16) / sqrt_price / 1e6         # liquidity() / sqrtP = virtual token0 reserve
    assert 1e12 / sqrt_price ** 2 == pytest.approx(adapter.instrument(gt.ETH_USDC).meta["spot_usd"], rel=0.02)
    assert depth["depth_usd"] == pytest.approx(virtual_usdc, rel=0.35), (depth, virtual_usdc)   # liquidity moves as the price crosses ticks


def test_stated_mainnet_gas_price_matches_an_explorer(adapter):
    """The gas price in the cost model against Blockscout's daily average gas price over the verification window."""
    chart = http.get_json("https://eth.blockscout.com/stats-service/api/v1/lines/averageGasPrice",
                          params={"from": START, "to": END, "resolution": "DAY"})["chart"]
    observed = pd.Series([float(x["value"]) for x in chart])
    assert len(observed) >= DAYS - 1 and observed.mean() / 3 < gt._GAS["eth"]["gwei"] < observed.mean() * 3, observed.describe()


def test_recent_trades_are_real_swaps(adapter):
    trades = adapter.history(gt.ETH_USDC, DataKind.TRADES, interval="native", refresh=True)
    assert len(trades) >= 100 and trades.index.is_monotonic_increasing and set(trades["side"]) <= {"buy", "sell"}
    assert (trades[["price", "size", "volume_usd"]] > 0).all().all() and trades["tx_hash"].str.startswith("0x").all()
    assert pd.Timestamp.now(tz="UTC") - trades.index[-1] < pd.Timedelta(hours=6)
    spot = adapter.instrument(gt.ETH_USDC).meta["spot_usd"]
    assert ((trades["price"] / spot - 1).abs() < 0.05).all()


def test_history_older_than_the_public_window_is_refused_honestly(adapter):
    with pytest.raises(ValueError, match="past 180 days"):
        adapter.fetch(gt.ETH_USDC, DataKind.BARS, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"), "1d")


def test_backtest_charges_gas_on_small_accounts_and_impact_on_large_ones(lab, adapter):
    from mqlab.costs import ZERO
    pool = ID + gt.ETH_USDC
    args = dict(start=START, end=END, interval="1d", params={"lookback": 20, "entry_z": 1.5, "allow_short": False})
    paid = lambda r: r.costs["fees"] + r.costs["spread_slippage_impact"]
    inst = adapter.instrument(gt.ETH_USDC)
    alone = {capital: {c: paid(lab.backtest("mean_reversion", [pool], capital=capital, costs=adapter.cost_model(inst, components=(c,)), **args))
                       for c in gt.COMPONENTS} for capital in (1_000.0, 1_000_000.0)}
    assert max(alone[1_000.0], key=alone[1_000.0].get) == "gas" and max(alone[1_000_000.0], key=alone[1_000_000.0].get) == "impact", alone
    net = lab.backtest("mean_reversion", [pool, ID + gt.BASE_USDC, ID + gt.SOL_USDC], capital=1_000_000.0, **args)
    free = lab.backtest("mean_reversion", [pool, ID + gt.BASE_USDC, ID + gt.SOL_USDC], capital=1_000_000.0, costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] == DAYS - 1 and net.n_trades > 5
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0 and net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["periods_per_year"] == 365.0 and net.meta["liquidity_constrained"]
    assert len(net.meta["data_manifests"]) == 3 and all(m["sha256"] for m in net.meta["data_manifests"])
