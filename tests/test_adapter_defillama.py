"""DefiLlama yields, lending supply rates and stablecoins against the real free API. Nothing here is mocked."""
import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters import defillama as dl
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights
from mqlab.http import http
from mqlab.types import DataKind

pytestmark = pytest.mark.live

START, END = "2024-07-01", "2026-11-01"       # the example's window
USDC_POOLS = {"aave": dl.AAVE_USDC, "compound": dl.COMPOUND_USDC, "fluid": dl.FLUID_USDC}


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("defillama")


@pytest.fixture(scope="module")
def panel(adapter):
    curves = {name: adapter.history(pool, "curve", START, END, "1d") for name, pool in USDC_POOLS.items()}
    rates = pd.DataFrame({n: dl.net_rate(c) for n, c in curves.items()}).sort_index()
    indices = pd.DataFrame({n: dl.deposit_index(c) for n, c in curves.items()}).sort_index()
    costs = {n: adapter.cost_model(adapter.instrument(p)) for n, p in USDC_POOLS.items()}
    return rates, indices, costs


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    aave, lido, usdc = result.checks
    assert aave["rows"] == 366 and aave["first_ts"].startswith("2024-01-01") and aave["last_ts"].startswith("2024-12-31")
    assert lido["rows"] == 365 and lido["first_ts"].startswith("2023-01-01") and lido["last_ts"].startswith("2023-12-31")
    assert usdc["rows"] == 31 and usdc["first_ts"].startswith("2023-03-01") and usdc["last_ts"].startswith("2023-03-31")


def test_rate_curve_is_daily_complete_and_in_percent(adapter):
    df = adapter.history(dl.AAVE_USDC, "curve", "2024-01-01", "2025-01-01", "1d")
    assert isinstance(df.index, pd.DatetimeIndex) and str(df.index.tz) == "UTC" and df.index.name == "ts" and df.index.is_unique
    assert len(df) == 366 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()      # one snapshot a day, none missing
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC") and df.index[-1] == pd.Timestamp("2024-12-31", tz="UTC")   # end is exclusive
    assert list(df.columns) == ["apy", "apy_base", "apy_reward", "tvl_usd"] and df.attrs["allow_nonpositive"]
    assert df["apy"].between(1.0, 60.0).all() and 3.0 < df["apy"].median() < 10.0       # percent a year: USDC on Aave paid ~5 % in 2024
    assert 1e7 < df["tvl_usd"].min() and df["tvl_usd"].max() < 5e9                      # USD; for a lending pool: deposits not lent out (tens to hundreds of millions)
    assert np.allclose(df["apy"], df["apy_base"] + df["apy_reward"].fillna(0.0), atol=1e-6)
    assert df.attrs["manifest"]["rows"] == 366 and df.attrs["manifest"]["sha256"]
    with pytest.raises(ValueError, match="does not provide bars"):
        adapter.history(dl.AAVE_USDC, "bars")                                           # a rate series is not a price series


def test_liquid_staking_apy_matches_lido_and_rocket_pool_own_apis(adapter):
    """stETH's APY on DefiLlama against Lido's own API for the same days, and rETH against Rocket Pool's."""
    ours = adapter.history(dl.LIDO_STETH, "curve", pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=12), None, "1d")["apy"]
    reports = http.get_json("https://eth-api.lido.fi/v1/protocol/steth/apr/sma")["data"]["aprs"]
    lido = pd.Series({pd.Timestamp(r["timeUnix"], unit="s", tz="UTC").normalize(): float(r["apr"]) for r in reports})
    both = pd.concat([ours, lido], axis=1, keys=["defillama", "lido"]).dropna()
    assert len(both) >= 4 and (both["defillama"] - both["lido"]).abs().max() < 0.1, both      # percentage points
    assert both["defillama"].between(1.0, 8.0).all()                                           # Ethereum staking pays low single digits
    full = adapter.history(dl.LIDO_STETH, "curve", "2023-01-01", "2024-01-01", "1d")["apy"]
    assert 3.0 < full.mean() < 6.0                                                             # 2023: about 4 % after Lido's 10 % cut
    reth_now = float(http.get_json("https://api.rocketpool.net/api/mainnet/payload")["rethAPR"])
    reth = adapter.history(dl.ROCKET_RETH, "curve", pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=5), None, "1d")["apy"]
    assert len(reth) >= 3 and (reth - reth_now).abs().min() < 0.3, (reth, reth_now)


def test_aave_usdc_supply_apy_agrees_with_aave_own_api(adapter):
    """DefiLlama's daily snapshot against Aave's GraphQL daily average over the year Aave serves."""
    query = ('{supplyAPYHistory(request:{chainId:1, market:"0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2", '
             'underlyingToken:"0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", window: LAST_YEAR}){date avgRate{value}}}')
    rows = http.post_json("https://api.v3.aave.com/graphql", {"query": query})["data"]["supplyAPYHistory"]
    # Aave labels a day's average with the instant the day ENDED; ours is stamped on the day itself
    aave = pd.Series({pd.Timestamp(r["date"]).tz_convert("UTC").normalize() - pd.Timedelta(days=1): 100.0 * float(r["avgRate"]["value"]) for r in rows})
    ours = adapter.history(dl.AAVE_USDC, "curve", aave.index.min(), None, "1d")["apy"]
    both = pd.concat([ours, aave], axis=1, keys=["defillama", "aave"]).dropna()
    gap = (both["defillama"] - both["aave"]).abs()
    assert len(both) >= 330
    assert gap.median() < 0.5 and abs(both["defillama"].mean() - both["aave"].mean()) < 0.4, (gap.describe(), both.mean())    # percentage points
    assert both["defillama"].corr(both["aave"]) > 0.7           # a 23:00 snapshot against a daily average: close, not identical


def test_usdc_depeg_of_march_2023_is_in_the_stablecoin_series(adapter):
    daily = adapter.history("stable:USDC", "curve", "2023-03-01", "2023-04-01", "1d")
    assert len(daily) == 31 and list(daily.columns) == ["price", "circulating", "circulating_usd"]
    price = daily["price"]
    assert price.idxmin() == pd.Timestamp("2023-03-11", tz="UTC") and 0.95 < price.min() < 0.97       # the day Silicon Valley Bank's failure hit USDC
    assert price["2023-03-09"] > 0.999 and price["2023-03-13"] > 0.995 and (price.drop(price["2023-03-10":"2023-03-14"].index) > 0.995).all()
    assert daily["circulating"]["2023-03-31"] < 0.85 * daily["circulating"]["2023-03-09"] and daily["circulating"]["2023-03-09"] > 4e10   # ~43 bn before, redeemed after
    hourly = adapter.history("stable:USDC", "curve", "2023-03-10", "2023-03-14", "1h")["price"]
    low = hourly.idxmin()
    assert 0.86 < hourly.min() < 0.90 and low.strftime("%Y-%m-%d") == "2023-03-11" and 4 <= low.hour <= 10     # the intraday low the daily series hides
    tether = adapter.history("stable:USDT", "curve", "2023-03-01", "2023-04-01", "1d")["price"]
    assert tether.min() > 0.995                                                                         # USDT did not depeg that week


def test_instrument_metadata_and_cost_model_have_real_values(adapter):
    aave, lido, lp, usdc = (adapter.instrument(s) for s in (dl.AAVE_USDC, dl.LIDO_STETH, "665dc8bc-c79d-4800-97f7-304bf368e547", "stable:USDC"))
    assert (aave.market_type.value, aave.meta["project"], aave.meta["chain"], aave.meta["asset"], aave.meta["yield_source"]) == ("lending_rate", "aave-v3", "Ethereum", "USDC", "base")
    assert aave.tradable and "not a price series" in aave.meta["series"] and aave.meta["tvl_usd_now"] > 1e8
    assert (lido.market_type.value, lido.meta["category"], lp.meta["category"]) == ("yield", "liquid_staking", "lp")
    assert not usdc.tradable and usdc.settlement == "none" and usdc.meta["gecko_id"] == "usd-coin"
    cost = adapter.cost_model(aave)
    assert cost.fee_bps == 0.0 and cost.min_fee == pytest.approx(250_000 * 4.6e-9 * 2750.0) and cost.sources and "ASSUM" in adapter.cost_model(lido).notes
    assert cost.fee(1.0, 10_000.0) == cost.fee(1.0, 1_000_000.0) == cost.min_fee          # gas does not scale with the amount
    assert adapter.cost_model(lp).min_fee > cost.min_fee and adapter.cost_model(lp).slippage_bps > 0
    curated = adapter.list_instruments()
    assert len(curated) >= 20 and {"aave-v3", "compound-v3", "morpho-blue", "lido"} <= {i.meta.get("project") for i in curated}
    base_pools = adapter.list_instruments(project="aave-v3", chain="Base", min_tvl_usd=1e6)
    assert base_pools and adapter.cost_model(base_pools[0]).min_fee < cost.min_fee / 20      # an L2 deposit costs cents


def test_stated_gas_price_matches_an_explorer_over_the_stated_period():
    """The cost model's 4.6 gwei is the mean of Blockscout's daily average gas price over 2024-07-01..2026-10-31."""
    chart = http.get_json("https://eth.blockscout.com/stats-service/api/v1/lines/averageGasPrice",
                          params={"from": "2024-07-01", "to": "2026-10-31", "resolution": "DAY"})["chart"]
    observed = pd.Series([float(x["value"]) for x in chart])
    assert len(observed) >= 850 and observed.mean() == pytest.approx(dl._GAS_CHAIN["Ethereum"]["gwei"], rel=0.05)


def test_deposit_index_compounds_the_published_rates(panel):
    rates, indices, _ = panel
    growth = indices["aave"].pct_change().dropna()
    expected = (1.0 + rates["aave"] / 100.0) ** (1.0 / 365.0) - 1.0
    assert np.allclose(growth, expected.reindex(growth.index), rtol=1e-9)        # day D's growth is day D's published rate, nothing later
    years = (indices.index[-1] - indices.index[0]).days / 365.0
    assert indices["aave"].iloc[-1] / indices["aave"].iloc[0] == pytest.approx((1 + rates["aave"].mean() / 100) ** years, rel=0.01)


def test_rotation_never_uses_a_rate_before_it_is_published(panel):
    rates, indices, costs = panel
    weights = dl.rotation_weights(rates)
    cut = rates.index[400]
    altered = rates.copy()
    altered.loc[altered.index > cut] = altered.loc[altered.index > cut].iloc[:, ::-1].to_numpy() + 5.0      # change the future only
    assert dl.rotation_weights(altered).loc[:cut].equals(weights.loc[:cut])                                  # past targets do not move
    result = run_weights(indices, weights, costs, capital=1_000_000.0, periods_per_year=365.0, lag=1)
    held = result.weights.idxmax(axis=1)
    best_published = rates.idxmax(axis=1)
    # the pool held through day t+1 (the position after trading at the close of day t) is the best by the rate published on day t-1
    assert (held.iloc[1:].to_numpy() == best_published.shift(1).iloc[1:].to_numpy()).mean() > 0.99
    assert (result.weights.iloc[0] == 0).all()                                                               # nothing is held before a rate was known


def test_rotation_backtest_pays_gas_and_small_accounts_lose_to_it(panel):
    rates, indices, costs = panel
    weights = dl.rotation_weights(rates)
    hold = pd.DataFrame(0.0, index=indices.index, columns=indices.columns).assign(aave=1.0)
    runs = {capital: {"rotate": run_weights(indices, weights, costs, capital=capital, periods_per_year=365.0),
                      "free": run_weights(indices, weights, ZERO, capital=capital, periods_per_year=365.0),
                      "hold": run_weights(indices, hold, costs, capital=capital, periods_per_year=365.0)} for capital in (10_000.0, 1_000_000.0)}
    big, small = runs[1_000_000.0], runs[10_000.0]
    assert big["rotate"].metrics["n_periods"] == 852 and big["rotate"].n_trades > 50
    gas = costs["aave"].min_fee
    assert big["rotate"].costs["fees"] == pytest.approx(big["rotate"].n_trades * gas) and big["rotate"].costs["spread_slippage_impact"] == 0.0
    assert big["hold"].n_trades == 1 and big["hold"].costs["fees"] == pytest.approx(gas)
    assert big["free"].equity.iloc[-1] > big["rotate"].equity.iloc[-1] > big["hold"].equity.iloc[-1]         # at 1m USD chasing the best rate beat staying put
    assert small["rotate"].equity.iloc[-1] < small["hold"].equity.iloc[-1]                                   # at 10k USD the gas to move ate the extra yield
    assert 0.05 < big["hold"].metrics["total_return"] < 0.20                                                 # ~4-5 % a year for 2.3 years
