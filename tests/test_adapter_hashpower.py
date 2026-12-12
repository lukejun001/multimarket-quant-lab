"""Hashpower (NiceHash SHA-256 price, network hashprice) against real history. Nothing here is mocked."""
import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.hashpower import BUYER_FEE_FRAC, FEE_INFO_URL, NEW_ORDER_FEE_BTC, NICEHASH
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("hashpower")


@pytest.fixture(scope="module")
def frames(adapter):
    window = ("2019-08-01", "2026-11-01", "1d")
    return {s: adapter.history(s, "bars", *window) for s in ("NH_SHA256", "NH_SHA256ASICBOOST", "HASHPRICE")}


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    nicehash, hashprice = result.checks
    assert nicehash["rows"] == 366 and nicehash["first_ts"].startswith("2020-01-01") and nicehash["last_ts"].startswith("2020-12-31")
    assert 175 <= hashprice["rows"] <= 182 and hashprice["first_ts"].startswith("2024-01-0") and hashprice["last_ts"].startswith("2024-06-30")


def test_bars_are_canonical_daily_and_complete(adapter, frames):
    df = adapter.history("NH_SHA256", "bars", "2021-01-01", "2022-01-01", "1d")
    assert_canonical_bars(df, min_rows=365)
    assert len(df) == 365 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()        # one row per UTC day, no gaps
    assert df.index[0] == pd.Timestamp("2021-01-01", tz="UTC") and df.index[-1] == pd.Timestamp("2021-12-31", tz="UTC")   # end is exclusive
    assert (df["volume"] > 0).all() and (df[["open", "high", "low"]].eq(df["close"], axis=0)).all().all()   # a daily average, no range
    reference = frames["HASHPRICE"]
    assert_canonical_bars(reference, min_rows=2600)
    steps = reference.index.to_series().diff().dropna()
    gaps = steps[steps > pd.Timedelta("1D")]       # blockchain.com's hash-rate chart has no rows for 2025-11-13..15: the gap stays a gap
    assert (reference["volume"] == 0).all() and len(gaps) <= 1 and (gaps <= pd.Timedelta("4D")).all(), gaps
    assert reference.index[-1] == pd.Timestamp("2026-10-31", tz="UTC")


def test_price_units_match_the_live_order_book_and_the_paid_amount(adapter):
    """The history's price is satoshi per H/s per day. Two checks that do not depend on our conversion constant
    being right by luck: (1) speed x price reproduces the BTC `paid` field of the same row; (2) converted to
    BTC per EH/s per day it sits where NiceHash's own live order book quotes."""
    rows = http.get_json(f"{NICEHASH}/public/algo/history", params={"algorithm": "SHA256ASICBOOST"})
    done = [r for r in rows[-40:-1] if r[2] > 0]
    assert len(done) >= 30
    assert all(abs(r[1] * r[2] * 1e-8 / r[4] - 1) < 1e-6 for r in done)
    book = http.get_json(f"{NICEHASH}/hashpower/orderBook", params={"algorithm": "SHA256ASICBOOST", "size": 100})["stats"]["BTC"]
    assert book["displayPriceFactor"] == "EH"
    paying = [float(o["price"]) for o in book["orders"] if o["alive"] and float(o["payingSpeed"]) > 0]
    assert paying, "no live paying orders in the book"
    last_btc_per_eh_day = done[-1][2] * 1e10
    assert 0.5 < last_btc_per_eh_day / float(np.median(paying)) < 2.0, (last_btc_per_eh_day, paying[:5])
    ours = adapter.fetch("NH_SHA256ASICBOOST", "bars", pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=5), None, "1d")
    assert ours["price_btc"].iloc[-1] == pytest.approx(done[-1][2] * 1e7, rel=1e-9)        # BTC per PH/s per day


def test_hashrate_and_revenue_agree_with_coin_metrics(frames):
    """Second source: Coin Metrics' community API (own node data). Hashrate within 2 %, revenue within 10 %
    (they cut the day and price BTC slightly differently) on sample dates either side of the 2024 halving."""
    data = http.get_json("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
                         params={"assets": "btc", "metrics": "HashRate,IssTotNtv,FeeTotNtv,PriceUSD", "frequency": "1d",
                                 "start_time": "2024-03-01", "end_time": "2024-06-30", "page_size": 1000})["data"]
    theirs = pd.DataFrame(data).set_index(pd.DatetimeIndex(pd.to_datetime([d["time"] for d in data], utc=True)))
    theirs = theirs[["HashRate", "IssTotNtv", "FeeTotNtv", "PriceUSD"]].astype(float)
    ours = frames["HASHPRICE"].reindex(theirs.index).dropna()
    theirs = theirs.reindex(ours.index)
    assert len(ours) >= 115
    hashrate_ratio = ours["network_hashrate_ph"] / (theirs["HashRate"] / 1000.0)                 # both report TH/s
    revenue_ratio = ours["revenue_usd"] / ((theirs["IssTotNtv"] + theirs["FeeTotNtv"]) * theirs["PriceUSD"])
    assert (hashrate_ratio - 1).abs().max() < 0.02, hashrate_ratio.describe()
    assert (revenue_ratio - 1).abs().median() < 0.03 and ((revenue_ratio - 1).abs() < 0.10).mean() > 0.95, revenue_ratio.describe()


def test_halvings_cut_revenue_per_hash_roughly_in_half(frames):
    """Block subsidy halved on 2020-05-11 (12.5 -> 6.25 BTC) and 2024-04-20 (6.25 -> 3.125). In BTC terms the
    hashprice of the two weeks after must be about half that of the two weeks before (fees and difficulty move it a little)."""
    btc = frames["HASHPRICE"]["price_btc"]
    for day in ("2020-05-11", "2024-04-20"):
        d = pd.Timestamp(day, tz="UTC")
        before = btc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=1)].median()
        after = btc[d + pd.Timedelta(days=1): d + pd.Timedelta(days=14)].median()
        assert 0.45 < after / before < 0.65, (day, before, after)
    quiet = pd.Timestamp("2023-04-20", tz="UTC")       # a date with no halving: no such step
    ratio = btc[quiet + pd.Timedelta(days=1): quiet + pd.Timedelta(days=14)].median() / btc[quiet - pd.Timedelta(days=14): quiet - pd.Timedelta(days=1)].median()
    assert 0.8 < ratio < 1.25
    usd = frames["HASHPRICE"]["close"]
    assert 80 < usd["2024-04-10":"2024-04-18"].median() < 130      # hashprice was about 100 USD per PH/s-day before the 2024 halving


def test_marketplace_price_tracks_hashprice(frames):
    """Rented hashpower should cost about what it earns: same order of magnitude (median ratio near 1) and co-moving."""
    reference = frames["HASHPRICE"]["price_btc"]
    for symbol in ("NH_SHA256", "NH_SHA256ASICBOOST"):
        price = frames[symbol]["price_btc"]
        joined = pd.concat([price, reference.reindex(price.index)], axis=1, keys=["market", "hashprice"]).dropna()
        assert len(joined) > 2500
        ratio = joined["market"] / joined["hashprice"]
        assert 0.9 < ratio.median() < 1.15 and ratio.between(0.5, 2.0).mean() > 0.97, ratio.describe()
        assert np.corrcoef(np.log(joined["market"]), np.log(joined["hashprice"]))[0, 1] > 0.98
        weekly = np.log(joined).diff(7).dropna()
        assert np.corrcoef(weekly["market"], weekly["hashprice"])[0, 1] > 0.15       # weekly changes co-move too


def test_instrument_metadata_and_fees_come_from_the_venue(adapter):
    inst = adapter.instrument("NH_SHA256ASICBOOST")
    assert inst.market_type.value == "other" and inst.tradable and inst.meta["venue_price_unit"] == "BTC per EH/s per day"
    assert inst.meta["min_order_btc"] > 0 and inst.meta["max_speed_limit_ph"] > inst.meta["min_speed_limit_ph"] > 0
    reference = adapter.instrument("HASHPRICE")
    assert not reference.tradable and reference.settlement == "none"
    assert [i.symbol for i in adapter.list_instruments()] == ["NH_SHA256", "NH_SHA256ASICBOOST", "HASHPRICE"]
    cost = adapter.cost_model(inst)
    fees = http.get_json(FEE_INFO_URL)                                   # NiceHash's own published fee rules, read live
    assert fees["buyingSpentFee"]["intervals"][0]["element"]["value"] == pytest.approx(BUYER_FEE_FRAC)
    assert fees["buyingNonRefundableFee"]["intervals"][0]["element"]["value"] == pytest.approx(NEW_ORDER_FEE_BTC)
    assert cost.fee_bps == pytest.approx(300.0) and cost.fee_per_unit > 0 and cost.slippage_bps > 0 and FEE_INFO_URL in cost.sources
    assert adapter.cost_model(reference).fee_bps > 0


def test_spread_backtest_charges_fees_and_does_not_look_ahead():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("hashpower_example", Path(__file__).resolve().parents[1] / "examples" / "hashpower.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    out = example.main()
    net, free, always = (out["comparison"][k] for k in ("rule_net", "rule_frictionless_no_pool_fee", "buy_every_day_net"))
    assert out["engines"] == ["spread"] and out["metrics"]["n_periods"] > 2600 and out["n_trades"] > 50
    assert net["fees_usd"] > 0 and net["slippage_usd"] > 0 and free["fees_usd"] == 0
    assert net["fees_usd"] == pytest.approx(0.03 * _notional(example) + net["ph_days_bought"] * 0.1, rel=1e-6)   # 3 % of spend + the order fee per PH/s-day
    assert always["ph_days_bought"] > net["ph_days_bought"] and always["total_pnl_usd"] < net["total_pnl_usd"]   # buying every day pays the fees for nothing
    # No look-ahead: the quantity for day D must not change when day D's own prices are altered.
    lab = example.Lab()
    entry, settle, volume, _ = example.legs(lab)
    base = example.quantities(entry, settle, volume, 0.035)
    day = entry.index[500]
    bumped = settle.copy()
    bumped.loc[day] = bumped.loc[day] * 10.0
    changed = example.quantities(entry, bumped, volume, 0.035)
    assert changed.loc[:day].equals(base.loc[:day]) and not changed.loc[day:].iloc[1:2].equals(base.loc[day:].iloc[1:2])


def _notional(example) -> float:
    """Entry notional of the rule's purchases, recomputed independently of the engine."""
    lab = example.Lab()
    entry, settle, volume, _ = example.legs(lab)
    quantity = example.quantities(entry, settle, volume, 0.035)
    return float((entry * quantity).where(settle.notna()).sum().sum())
