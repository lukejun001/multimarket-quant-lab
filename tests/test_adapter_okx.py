"""OKX spot, swaps and dated futures against real history: contract-value conversion, real funding, expired contracts."""
from dataclasses import replace

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.types import DataKind, MarketType, validate_frame
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

START, END = "2024-01-01", "2024-07-01"
DAY = pd.Timedelta("1D")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("okx")


@pytest.fixture(scope="module")
def binance_spot():
    return adapters.get("binance_spot").history("BTCUSDT", "bars", START, END, "1d")


def _vwap_inside_bar(df, traded_units):
    """The venue's own quote-currency volume divided by the units traded must be a price inside the bar."""
    vwap = df["quote_volume"] / traded_units
    return bool(((vwap >= df["low"] * (1 - 1e-9)) & (vwap <= df["high"] * (1 + 1e-9))).all())


def test_verify_fetches_real_spot_swap_and_funding(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    spot, swap, funding = result.checks
    for bars in (spot, swap):
        assert bars["rows"] == 91 and bars["first_ts"].startswith("2024-01-01") and bars["last_ts"].startswith("2024-03-31")
    assert funding["rows"] == 93 and funding["first_ts"].startswith("2024-03-01T00:00") and funding["last_ts"].startswith("2024-03-31T16:00")


def test_spot_bars_are_complete_and_agree_with_binance(adapter, binance_spot):
    df = adapter.history("BTC-USDT", "bars", START, END, "1d")
    assert_canonical_bars(df, min_rows=182)
    assert len(df) == 182 and (df.index.to_series().diff().dropna() == DAY).all()                # UTC days (not OKX's default 16:00 UTC bars)
    assert df.index[0] == pd.Timestamp(START, tz="UTC") and df.index[-1] == pd.Timestamp("2024-06-30", tz="UTC")
    assert _vwap_inside_bar(df, df["volume"])                                                    # spot volume is in BTC
    joined = pd.concat([df["close"], binance_spot["close"]], axis=1, keys=["okx", "binance"]).dropna()
    assert len(joined) == 182 and ((joined["okx"] / joined["binance"] - 1).abs() < 0.002).all(), joined   # two separate order books, within 0.2 %


def test_swap_volume_is_contracts_and_the_multiplier_converts_it(adapter):
    inst = adapter.instrument("BTC-USDT-SWAP")
    assert inst.market_type is MarketType.CRYPTO_PERP and inst.multiplier == 0.01 and inst.meta["contract_type"] == "linear"
    assert (inst.base, inst.quote, inst.tick_size, inst.lot_size, inst.meta["settle_currency"]) == ("BTC", "USDT", 0.1, 0.01, "USDT")
    df = adapter.history("BTC-USDT-SWAP", "bars", START, END, "1d")
    assert_canonical_bars(df, min_rows=182)
    assert len(df) == 182 and (df.index.to_series().diff().dropna() == DAY).all()
    assert ((df["volume"] * inst.multiplier - df["volume_base"]).abs() <= 1e-6 * df["volume_base"]).all()   # contracts x ctVal = coins, as the API reports
    assert _vwap_inside_bar(df, df["volume"] * inst.multiplier)
    ratio = (df["volume"] * df["close"] * inst.multiplier).sum() / df["quote_volume"].sum()      # volume x close x multiplier ~ the API's USDT volume
    assert ratio == pytest.approx(1.0, abs=0.01), ratio
    assert (df["volume"] * df["close"]).sum() / df["quote_volume"].sum() > 90                    # ... and it is wrong by 100x without the multiplier
    # a contract of a different size: one DOGE-USDT-SWAP contract is 1,000 DOGE
    doge = adapter.instrument("DOGE-USDT-SWAP")
    bars = adapter.history("DOGE-USDT-SWAP", "bars", "2024-03-01", "2024-04-01", "1d")
    assert doge.multiplier == 1000.0 and len(bars) == 31 and _vwap_inside_bar(bars, bars["volume"] * doge.multiplier)


def test_swap_tracks_spot(adapter, binance_spot):
    swap = adapter.history("BTC-USDT-SWAP", "bars", START, END, "1d")["close"]
    spot = adapter.history("BTC-USDT", "bars", START, END, "1d")["close"]
    assert ((swap / spot - 1).abs() < 0.003).all() and swap.pct_change().corr(spot.pct_change()) > 0.999
    assert ((swap / binance_spot["close"] - 1).abs() < 0.005).all()                              # and spot on an independent exchange


def test_inverse_swap_is_served_in_coins_with_the_contract_count_alongside(adapter):
    inst = adapter.instrument("BTC-USD-SWAP")
    assert inst.meta["contract_type"] == "inverse" and inst.meta["contract_value"] == 100.0 and inst.meta["settle_currency"] == "BTC"
    assert inst.multiplier == 1.0 and inst.min_notional == 10.0 and inst.quote == "USD"
    df = adapter.history("BTC-USD-SWAP", "bars", "2024-03-01", "2024-04-01", "1d")
    assert_canonical_bars(df, min_rows=31)
    assert ((df["contracts"] * 100.0 - df["quote_volume"]).abs() < 1.0).all()                    # one contract is exactly 100 USD
    assert _vwap_inside_bar(df, df["volume"])                                                    # volume (BTC) x a price in the bar = USD traded


def test_funding_is_eight_hourly_inside_the_cap_and_positive_in_a_bull_month(adapter):
    f = adapter.history("BTC-USDT-SWAP", "funding", START, END, "native")
    terms = adapter.funding_terms("BTC-USDT-SWAP")
    assert terms["interval_hours"] == 8.0 and terms["cap"] == 0.00375 and terms["floor"] == -0.00375
    assert len(f) == 182 * 3 and str(f.index.tz) == "UTC" and set(f.index.hour) == {0, 8, 16}
    assert (f.index.to_series().diff().dropna() == pd.Timedelta("8h")).all()
    assert f["rate"].abs().max() <= terms["cap"] and f["rate"].abs().sum() > 0
    march = f["rate"].loc["2024-03"]
    assert len(march) == 93 and march.sum() == pytest.approx(0.0334, abs=0.0005) and (march > 0).all()   # new all-time high: longs paid ~3.3 %
    # Binance's BTCUSDT perpetual paid a similar amount that month (a different venue and a different formula)
    binance = adapters.get("binance_futures").history("BTCUSDT", "funding", "2024-03-01", "2024-04-01", "native")["rate"]
    assert march.sum() / binance.sum() == pytest.approx(1.0, abs=0.25)


def test_funding_files_start_in_january_2022_and_keep_the_real_irregularities(adapter):
    f = adapter.history("BTC-USDT-SWAP", "funding", "2021-10-01", "2022-03-01", "native")
    assert f.index[0] == pd.Timestamp("2022-01-16T16:00", tz="UTC")                              # nothing is published for 2021-10 .. 2022-01-16
    gaps = f.index.to_series().diff().dropna()
    odd = gaps[gaps != pd.Timedelta("8h")]
    assert list(odd.index) == [pd.Timestamp("2022-02-25T16:00", tz="UTC")] and odd.iloc[0] == pd.Timedelta("16h")   # one settlement missing at source


def test_recent_funding_joins_the_files_to_the_api_without_a_seam(adapter):
    now = pd.Timestamp.now(tz="UTC")
    f = validate_frame(adapter.fetch("BTC-USDT-SWAP", DataKind.FUNDING, (now - pd.Timedelta(days=120)).floor("D"), None, "native"), DataKind.FUNDING)
    assert len(f) >= 357 and (f.index.to_series().diff().dropna() == pd.Timedelta("8h")).all()   # monthly files, then the API's last ~3 months
    assert now - f.index[-1] < pd.Timedelta("8h1min")


def test_backtest_charges_the_real_funding(lab, adapter):
    ids = ["okx:BTC-USDT-SWAP"]
    window = dict(start="2024-03-01", end="2024-04-01", interval="1d")
    with_funding = lab.backtest("buy_and_hold", ids, **window)
    model = replace(adapter.cost_model(adapter.instrument("BTC-USDT-SWAP")), has_funding=False)
    without = lab.backtest("buy_and_hold", ids, costs=model, **window)
    assert with_funding.meta["funding_applied"] and not without.meta["funding_applied"] and with_funding.meta["liquidity_data"]
    assert with_funding.costs["fees"] > 0 and with_funding.costs["funding"] > 0 and without.costs["funding"] == 0
    assert with_funding.equity.iloc[-1] < without.equity.iloc[-1] and with_funding.metrics["unfilled_turnover"] == 0
    rate = adapter.history("BTC-USDT-SWAP", "funding", window["start"], window["end"], "native")["rate"]
    held_from = with_funding.equity.index[1] + DAY                                               # entered at the close of bar 1
    expected = rate[rate.index > held_from].sum()
    assert with_funding.costs["funding"] / 1_000_000.0 == pytest.approx(expected, rel=0.15)      # equity drifts from 1.0, hence the tolerance


def test_instruments_costs_and_live_book(adapter):
    listed = adapter.list_instruments()
    assert {i.market_type for i in listed} == {MarketType.CRYPTO_SPOT, MarketType.CRYPTO_PERP, MarketType.CRYPTO_FUTURE}
    spot = adapter.instrument("ETH-USDT")
    assert (spot.base, spot.quote, spot.multiplier, spot.settlement) == ("ETH", "USDT", 1.0, "physical") and spot.tick_size > 0 and spot.lot_size > 0
    swap, future = adapter.instrument("ETH-USDT-SWAP"), next(i for i in listed if i.market_type is MarketType.CRYPTO_FUTURE)
    spot_cost, swap_cost, future_cost = adapter.cost_model(spot), adapter.cost_model(swap), adapter.cost_model(future)
    assert (spot_cost.fee_bps, swap_cost.fee_bps, future_cost.fee_bps) == (10.0, 5.0, 5.0)
    assert swap_cost.has_funding and not spot_cost.has_funding and not future_cost.has_funding
    assert all(c.half_spread_bps > 0 and c.sources and "okx.com" in c.sources[0] for c in (spot_cost, swap_cost, future_cost))
    for market in (MarketType.CRYPTO_PERP, MarketType.CRYPTO_FUTURE):
        assert "US persons" in adapter.limitations[market] and "liquidation" in adapter.limitations[market]
    book = adapter.live_quote("BTC-USDT-SWAP")
    assert book["source"] == "book" and 0 < book["bid"] < book["ask"]
    with pytest.raises(KeyError):
        adapter.instrument("NOSUCHCOIN-USDT")


def test_live_dated_future_has_an_expiry_and_trades_near_spot(adapter):
    now = pd.Timestamp.now(tz="UTC")
    futures = [i for i in adapter.list_instruments(market="crypto_future") if i.base == "BTC"]
    assert len(futures) >= 2 and all(i.meta["contract_type"] == "inverse" and i.meta["contract_value"] == 100.0 for i in futures)
    inst = next(i for i in futures if pd.Timestamp(i.expiry) > now + pd.Timedelta(days=21))
    expiry = pd.Timestamp(inst.expiry)
    assert expiry.hour == 8 and expiry.weekday() == 4 and inst.symbol.endswith(expiry.strftime("%y%m%d"))   # Fridays, 08:00 UTC
    today = now.floor("D")
    bars = adapter.history(inst.symbol, "bars", today - pd.Timedelta(days=21), today, "1d")
    assert_canonical_bars(bars, min_rows=15)
    spot = adapter.history("BTC-USDT", "bars", today - pd.Timedelta(days=21), today, "1d")["close"]
    joined = pd.concat([bars["close"], spot], axis=1, keys=["future", "spot"]).dropna()
    assert len(joined) >= 15 and ((joined["future"] / joined["spot"] - 1).abs() < 0.05).all(), joined
    assert ((bars["contracts"] * 100.0 - bars["quote_volume"]).abs() < 1.0).all()


def test_expired_future_is_rebuilt_from_the_archive_and_converges_to_spot(adapter, binance_spot):
    symbol = "BTC-USD-240329"                                                                    # settled 29 March 2024; long gone from the API
    inst = adapter.instrument(symbol)
    assert inst.market_type is MarketType.CRYPTO_FUTURE and inst.expiry.startswith("2024-03-29T08:00") and inst.meta["state"] == "expired"
    assert inst.meta["terms_inferred_from"].startswith("BTC-USD-")
    bars = adapter.history(symbol, "bars", "2024-03-01", "2024-03-30", "1d")
    assert_canonical_bars(bars, min_rows=29)
    assert len(bars) == 29 and (bars.index.to_series().diff().dropna() == DAY).all() and bars.index[-1] == pd.Timestamp("2024-03-29", tz="UTC")
    assert ((bars["contracts"] * 100.0 - bars["quote_volume"]).abs() < 1.0).all() and _vwap_inside_bar(bars, bars["volume"])
    spot = binance_spot["close"].reindex(bars.index[:-1])
    premium = bars["close"].iloc[:-1] / spot - 1
    assert (premium.abs() < 0.03).all() and premium.mean() > 0 and premium.iloc[-1] < premium.iloc[0]   # contango that decays into expiry
    # OKX settles a future on the index averaged over its final hour, so the last trade converges to that average rather than
    # to spot at 08:00 sharp (spot fell 0.9 % during the hour): compare with Binance spot's 07:00-08:00 UTC one-minute average.
    minutes = adapters.get("binance_spot").history("BTCUSDT", "bars", "2024-03-29T07:00", "2024-03-29T08:00", "1m")["close"]
    assert len(minutes) == 60 and bars["close"].iloc[-1] / minutes.mean() == pytest.approx(1.0, abs=0.001)
    assert abs(bars["close"].iloc[-1] / minutes.iloc[-1] - 1) > 0.003                             # ... and visibly not to the 08:00 print
    usdt = adapter.instrument("BTC-USDT-250328")                                                 # a family with no live contract left: terms from its swap
    assert usdt.meta["terms_inferred_from"] == "BTC-USDT-SWAP" and usdt.multiplier == 0.01 and usdt.expiry.startswith("2025-03-28T08:00")


def test_open_interest_history(adapter):
    today = pd.Timestamp.now(tz="UTC").floor("D")
    oi = adapter.history("BTC-USDT-SWAP", "open_interest", today - pd.Timedelta(days=60), today, "1d")
    assert len(oi) == 60 and (oi.index.to_series().diff().dropna() == DAY).all() and (oi["open_interest"] > 0).all()
    assert ((oi["open_interest"] * 0.01 - oi["open_interest_base"]).abs() <= 1e-6 * oi["open_interest_base"]).all()   # contracts x ctVal = coins
    closes = adapter.history("BTC-USDT-SWAP", "bars", today - pd.Timedelta(days=60), today, "1d")["close"]
    implied = (oi["open_interest_usd"] / oi["open_interest_base"]).reindex(closes.index)
    assert ((implied / closes - 1).abs() < 0.08).all()                                           # the USD figure is coins x a price from that day
