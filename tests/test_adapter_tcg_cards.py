"""Trading cards (TCGCSV daily archive of TCGplayer prices, MTGJSON dealer quotes) against real data. Nothing is mocked.

Network budget of this module. TCGCSV allows each daily archive to be downloaded ONCE and one request per 5 seconds, so:
`verify()` needs 11 archives (7 days + 4 month-ends, about 33 MB) the first time ever and none afterwards; the MTGJSON
comparison needs 3 recent archives (once each) and one streamed read of AllPrices.json.xz per UTC day (at most 48 MB);
everything else reads the stored rows or small catalogue pages (cached for a week), spaced 5.5 s apart.
"""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.tcg_cards import (COMMISSION_FRAC, MAX_DOWNLOADS_PER_FETCH, PROCESSING_FIXED_USD, PROCESSING_FRAC,
                                      round_trip_cost_usd)
from mqlab.paths import cache_dir
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

LOTUS, CRYPT, SKIES_BOX = "1/2708/226669", "1/2655/214835", "3/2848/242436"
MAGIC_SINGLES = [LOTUS, CRYPT, "1/2809/239857", "1/3102/282800", "1/23019/487805"]


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("tcg_cards")


@pytest.fixture(scope="module")
def verified(adapter):
    """Run verify() once: it downloads the 11 archives only if they were never downloaded before; later tests reuse them."""
    before = adapter.downloads
    result = adapter.verify()
    return result, adapter.downloads - before


def test_verify_downloads_real_archives(adapter, verified):
    result, downloads = verified
    assert result.ok, result.to_dict()
    daily, monthly = result.checks
    assert daily["rows"] == 7 and daily["first_ts"].startswith("2024-09-20") and daily["last_ts"].startswith("2024-09-26")
    assert monthly["rows"] == 4 and monthly["first_ts"].startswith("2024-03-01") and monthly["last_ts"].startswith("2024-06-01")
    assert downloads in (0, 11)                              # one archive per bar on first use; none once they are stored


def test_an_archive_is_never_downloaded_twice(adapter, verified):
    """The source's rule (its HTTP 429 says so). A refresh re-reads stored archives and still returns the same real rows."""
    before = adapter.downloads
    again = adapter.history(LOTUS, "bars", "2024-09-20", "2024-09-27", "1d", refresh=True)
    assert adapter.downloads == before and len(again) == 7 and again.attrs["manifest"]["cache"] == "miss"
    meta = adapter._day_meta("2024-09-23")
    assert meta["status"] == "ok" and meta["source"].endswith("prices-2024-09-23.ppmd.7z") and 2_000_000 < meta["archive_bytes"] < 6_000_000
    assert adapter.http.min_interval_s >= 5.0 and adapter.archive_http.retries == 0 and adapter.archive_http._last is adapter.http._last


def test_bars_are_canonical_and_built_as_documented(adapter, verified):
    daily = adapter.history(LOTUS, "bars", "2024-09-20", "2024-09-27", "1d")
    assert_canonical_bars(daily, min_rows=7)
    assert len(daily) == 7 and (daily.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()       # every day present
    assert daily.index[0] == pd.Timestamp("2024-09-20", tz="UTC") and daily.index[-1] == pd.Timestamp("2024-09-26", tz="UTC")   # end exclusive
    assert (daily["open"] == daily["close"]).all() and (daily["volume"] == 0).all()                       # one observation, no volume
    assert (daily["asof"] == daily.index.strftime("%Y-%m-%d")).all()
    low_from_listing = daily["low_listing"] <= daily["close"]
    assert (daily.loc[low_from_listing, "low"] == daily.loc[low_from_listing, "low_listing"]).all()
    assert (daily.loc[~low_from_listing, "low"] == daily.loc[~low_from_listing, "close"]).all() and (~low_from_listing).any()   # 2024-09-23: listings above market
    assert (daily["high"] == daily["high_listing"]).all()                                                  # the dearest listing: an ask, not a trade
    monthly = adapter.history(SKIES_BOX, "bars", "2024-03-01", "2024-07-01", "1M")
    assert_canonical_bars(monthly, min_rows=4)
    assert list(monthly.index.strftime("%Y-%m-%d")) == ["2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"]
    assert list(monthly["asof"]) == ["2024-03-31", "2024-04-30", "2024-05-31", "2024-06-30"]               # a month bar is its last day's snapshot


def test_a_fetch_refuses_an_unbounded_number_of_downloads(adapter):
    before = adapter.downloads
    with pytest.raises(ValueError, match="archive downloads"):
        adapter.fetch(LOTUS, "bars", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-12-31", tz="UTC"), "1d")
    assert adapter.downloads == before and MAX_DOWNLOADS_PER_FETCH == 100
    assert len(adapter._periods(pd.Timestamp("2024-02-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC"), "1M")) == 33   # all history, monthly


def test_commander_ban_of_2024_09_23_shows_on_the_right_day(adapter, verified):
    """Known, dated event: on Monday 23 September 2024 the Commander Rules Committee banned Jeweled Lotus and Mana Crypt.
    Both cards lost about half their price that day and not before."""
    for symbol in (LOTUS, CRYPT):
        close = adapter.history(symbol, "bars", "2024-09-20", "2024-09-27", "1d")["close"]
        change = close.pct_change()
        assert change.idxmin() == pd.Timestamp("2024-09-23", tz="UTC") and -0.65 < change.min() < -0.40, change
        assert change.loc[:"2024-09-22"].abs().max() < 0.03                      # quiet until the announcement
        assert close.loc["2024-09-24":].max() < 0.7 * close.loc[:"2024-09-22"].min()   # and it stayed down
    assert 85 < adapter.history(LOTUS, "bars", "2024-09-20", "2024-09-27", "1d")["close"].iloc[0] < 95


def test_market_sits_between_low_and_high_for_almost_every_row(adapter, verified):
    """All priced rows of the 11 curated sets on one cached day: low <= market <= high holds for about 98 %."""
    rows = pd.read_parquet(cache_dir() / "tcg_cards" / "_days" / "2024-09-23.parquet").dropna(subset=["market", "low", "high"])
    assert len(rows) > 7000 and rows["grp"].nunique() == 11
    bounded = (rows["low"] <= rows["market"]) & (rows["market"] <= rows["high"])
    assert 0.97 < bounded.mean() < 0.995, bounded.mean()                         # measured 0.980; the misses are low listings above market
    assert (rows["market"] <= rows["high"]).mean() > 0.998
    live_ids = {p["productId"] for p in adapter._live("3/604/products")}         # members were paired with the right set
    assert set(rows.loc[rows["grp"] == 604, "product"]) <= live_ids


def test_tcgcsv_agrees_with_mtgjson_and_dealer_quotes_are_two_sided(adapter):
    """Independent second source: MTGJSON's own daily capture of the TCGplayer market price for the same printing and
    date must match the TCGCSV archive (identical on most days, never more than 5 % apart); and its Card Kingdom
    buylist/retail pair is a real bid below a real ask, with the bid near the measured share of market in the cost model."""
    now = pd.Timestamp.now(tz="UTC").normalize()
    relative, ratios = [], {}
    for symbol in MAGIC_SINGLES:
        quotes = adapter.history(symbol, "quotes", now - pd.Timedelta(days=95), now, "1d")
        assert len(quotes) >= 45 and (quotes["bid"] > 0).all() and (quotes["bid"] < quotes["ask"]).all()
        assert quotes.index.is_unique and quotes.index.is_monotonic_increasing and quotes.index[-1] >= now - pd.Timedelta(days=10)
        assert now - quotes.index[0] <= pd.Timedelta(days=95)
        ratios[symbol] = float((quotes["bid"] / quotes["tcg_market"]).median())
        bars = adapter.history(symbol, "bars", now - pd.Timedelta(days=12), now - pd.Timedelta(days=9), "1d")
        joined = pd.concat([bars["close"], quotes["tcg_market"]], axis=1, keys=["tcgcsv", "mtgjson"], sort=True).dropna()
        assert len(joined) >= 2, joined
        relative.extend((joined["tcgcsv"] / joined["mtgjson"] - 1).abs().tolist())
    assert max(relative) < 0.05 and sorted(relative)[len(relative) // 2] < 0.01, relative
    for symbol, ratio in ratios.items():                                          # the cost model's measured buylist ratios still hold
        assert abs(ratio - adapter.instrument(symbol).meta["buylist_ratio_measured"]) < 0.15, (symbol, ratio)
        assert 0.4 < ratio < 0.9
    with pytest.raises(ValueError):
        adapter.fetch(SKIES_BOX, "quotes", None, None, "1d")                      # Pokemon: no dealer quotes


def test_instrument_metadata_and_set_lookup_come_from_the_catalogue(adapter):
    lotus = adapter.instrument(LOTUS)
    assert lotus.market_type.value == "collectible" and lotus.quote == "USD" and lotus.settlement == "physical"
    assert (lotus.meta["game"], lotus.meta["set"], lotus.meta["set_code"], lotus.meta["card_name"]) == ("Magic: The Gathering", "Commander Legends", "CMR", "Jeweled Lotus")
    assert lotus.meta["rarity"] == "M" and lotus.meta["printing"] == "Normal" and lotus.meta["foil"] is False and lotus.meta["sealed"] is False
    assert adapter.instrument(LOTUS + "/Foil").meta["foil"] is True
    box = adapter.instrument(SKIES_BOX)
    assert box.meta["sealed"] is True and box.meta["game"] == "Pokemon" and "Evolving Skies" in box.name
    curated = adapter.list_instruments()
    assert len(curated) == 15 and {i.meta["category_id"] for i in curated} == {1, 2, 3} and sum(i.meta["sealed"] for i in curated) == 6
    base_set = adapter.list_instruments(category=3, group=604)
    assert len(base_set) > 90 and all(i.meta["set"] == "Base Set" for i in base_set)
    assert any(i.meta["card_name"] == "Charizard" and i.meta["rarity"] == "Holo Rare" for i in base_set)
    with pytest.raises(KeyError):
        adapter.instrument("Jeweled Lotus")
    quote = adapter.live_quote(LOTUS)
    assert 0 < quote["bid"] < quote["market"] < quote["ask"]


def test_cost_model_is_the_published_fee_schedule_plus_stated_shipping(adapter):
    assert (COMMISSION_FRAC, PROCESSING_FRAC, PROCESSING_FIXED_USD) == (0.1075, 0.025, 0.30)
    single = round_trip_cost_usd(100.0, sealed=False)
    assert single["exit_marketplace"] == pytest.approx(10.75 + 2.50 + 0.30 + 5.00) and single["ship_in"] == 1.00
    assert single["cheapest"] == pytest.approx(19.55) and single["buylist"] == pytest.approx(1.00 + 40.0 + 5.00)
    assert round_trip_cost_usd(2000.0, sealed=False)["exit_marketplace"] == pytest.approx(75.0 + 50.0 + 0.30 + 5.00)      # commission cap per item
    assert round_trip_cost_usd(2.0, sealed=False)["cheapest"] / 2.0 > 1.0                                                  # a 2-dollar card cannot be flipped
    cost = adapter.cost_model(adapter.instrument(LOTUS))
    assert cost.fee(100.0, 1.0) == pytest.approx(19.55 / 2) and cost.fee(100.0, 3.0) == pytest.approx(3 * 19.55 / 2)       # half the round trip per side
    assert cost.half_spread_bps == 200.0 and len(cost.sources) >= 2 and "10.75%" in cost.notes and "MEASURED" in cost.notes
    assert "ASSUMED" in adapter.cost_model(adapter.instrument(SKIES_BOX)).notes
    assert 2 * cost.trade_cost_frac(100.0, 100.0) == pytest.approx(0.1955 + 0.04)                                          # 23.6 % round trip on a 100-dollar single


def test_backtest_runs_on_real_data_and_costs_reduce_returns(lab, verified):
    from mqlab.costs import ZERO
    basket = [f"tcg_cards:{s}" for s in (LOTUS, SKIES_BOX, "3/604/42382")]
    args = dict(start="2024-03-01", end="2024-07-01", interval="1M")
    net = lab.backtest("equal_weight_rebalanced", basket, **args)
    free = lab.backtest("equal_weight_rebalanced", basket, costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] == 3 and net.n_trades >= 3
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0
    assert net.equity.iloc[-1] < free.equity.iloc[-1] * 0.95                  # buying a basket costs more than 5 % of it
    assert net.meta["periods_per_year"] == 12.0 and not net.meta["liquidity_data"]    # no volume: no liquidity constraint possible
    assert len(net.meta["data_manifests"]) == 3 and all(m["sha256"] for m in net.meta["data_manifests"])
