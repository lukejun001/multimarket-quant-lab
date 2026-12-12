"""Binance USD-M perpetuals from the public bulk archive: checksummed bars, the real funding events, and a hedged carry."""
from dataclasses import replace

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.binance_futures import ARCHIVE, ChecksumError, verify_sha256
from mqlab.api import accrue_to_bars
from mqlab.engines import vector
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

SPOT, PERP = "binance_spot:BTCUSDT", "binance_futures:BTCUSDT"
START, END = "2024-01-01", "2024-07-01"


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("binance_futures")


def test_verify_fetches_real_bars_and_funding(adapter):
    before = adapter.files_verified
    result = adapter.verify()
    assert result.ok, result.to_dict()
    daily, funding, hourly = result.checks
    assert daily["rows"] == 91 and daily["first_ts"].startswith("2024-01-01") and daily["last_ts"].startswith("2024-03-31")
    assert funding["rows"] == 93 and funding["first_ts"].startswith("2024-03-01T00:00") and funding["last_ts"].startswith("2024-03-31T16:00")
    assert hourly["rows"] == 168
    assert adapter.files_verified - before == 5        # 3 monthly kline zips + 1 funding zip + 1 hourly zip, each matched its sha256


def test_published_checksum_is_enforced(adapter):
    name = "BTCUSDT-1d-2024-03.zip"
    url = f"{ARCHIVE}/monthly/klines/BTCUSDT/1d/{name}"
    raw, published = adapter.http.get_bytes(url), adapter.http.get_text(url + ".CHECKSUM")
    assert published.split()[1] == name and len(verify_sha256(raw, published, name)) == 64
    tampered = raw[:-1] + bytes([raw[-1] ^ 1])          # the real file with one bit flipped must be rejected
    with pytest.raises(ChecksumError):
        verify_sha256(tampered, published, name)
    with pytest.raises(ChecksumError):
        verify_sha256(raw, "not a checksum", name)


def test_daily_bars_are_complete_and_canonical(adapter):
    df = adapter.history("BTCUSDT", "bars", START, END, "1d")
    assert_canonical_bars(df, min_rows=182)
    assert len(df) == 182 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()      # six stitched months, no gap or overlap
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC") and df.index[-1] == pd.Timestamp("2024-06-30", tz="UTC")
    assert (df["volume"] > 0).all() and (df["trades"] > 0).all()
    # volume is in BTC, so volume x a price inside the bar is the quote volume the venue reports
    vwap = df["quote_volume"] / df["volume"]
    assert ((vwap >= df["low"]) & (vwap <= df["high"])).all()
    assert df.at[pd.Timestamp("2024-03-14", tz="UTC"), "high"] == 73881.4                                          # the March 2024 all-time high on this contract


def test_perpetual_tracks_binance_spot(adapter):
    perp = adapter.history("BTCUSDT", "bars", START, END, "1d")["close"]
    spot = adapters.get("binance_spot").history("BTCUSDT", "bars", START, END, "1d")["close"]
    joined = pd.concat([perp, spot], axis=1, keys=["perp", "spot"]).dropna()
    gap = (joined["perp"] / joined["spot"] - 1).abs()
    assert len(joined) == 182 and gap.max() < 0.003 and gap.mean() < 0.001, gap.describe()             # under 0.3 % every day
    assert joined["perp"].pct_change().corr(joined["spot"].pct_change()) > 0.999


def test_funding_events_are_eight_hours_apart_and_inside_the_cap(adapter):
    f = adapter.history("BTCUSDT", "funding", START, END, "native")
    assert len(f) == 182 * 3 and str(f.index.tz) == "UTC"
    assert (f.index.to_series().diff().dropna() == pd.Timedelta("8h")).all() and set(f.index.hour) == {0, 8, 16}
    assert (f["interval_hours"] == 8).all()
    assert f["rate"].abs().max() <= 0.003 and f["rate"].abs().sum() > 0        # Binance's published BTCUSDT cap/floor is +/-0.30 %
    assert f["rate"].loc["2024-03"].sum() == pytest.approx(0.0314, abs=0.0005)   # March 2024 (new all-time high): longs paid ~3.1 % of notional
    assert f["rate"].loc["2024-03"].min() > 0


def test_archive_shows_a_symbol_moving_to_four_hour_funding(adapter):
    f = adapter.history("TRBUSDT", "funding", "2023-10-01", "2023-11-01", "native")
    switch = pd.Timestamp("2023-10-12T12:00", tz="UTC")
    assert set(f.loc[f.index < switch, "interval_hours"]) == {8} and set(f.loc[f.index >= switch, "interval_hours"]) == {4}
    gaps = f.index.to_series().diff().dropna()
    assert (gaps[gaps.index < switch] == pd.Timedelta("8h")).all() and (gaps[gaps.index >= switch] == pd.Timedelta("4h")).all()


def test_instrument_metadata_is_honest_about_the_gap(adapter):
    inst = adapter.instrument("ETHUSDT")
    assert inst.market_type.value == "crypto_perp" and (inst.base, inst.quote, inst.multiplier) == ("ETH", "USDT", 1.0)
    assert inst.tick_size is None and inst.lot_size is None and "451" in inst.meta["metadata_gap"]
    assert adapter.instrument("1000PEPEUSDT").base == "1000PEPE"
    with pytest.raises(KeyError):
        adapter.instrument("BTCUSDT_210326")                                   # dated delivery contracts are not served here
    with pytest.raises(KeyError):
        adapter.instrument("NOSUCHCOINUSDT")
    cost = adapter.cost_model(inst)
    assert cost.has_funding and cost.fee_bps == 5.0 and cost.half_spread_bps > 0 and cost.sources
    assert "US persons" in adapter.limitations[inst.market_type] and "liquidation" in adapter.limitations[inst.market_type]


def test_backtest_charges_the_real_funding(lab, adapter):
    window = dict(start="2024-03-01", end="2024-04-01", interval="1d")
    with_funding = lab.backtest("buy_and_hold", [PERP], **window)
    model = replace(adapter.cost_model(adapter.instrument("BTCUSDT")), has_funding=False)
    without = lab.backtest("buy_and_hold", [PERP], costs=model, **window)
    assert with_funding.meta["funding_applied"] and not without.meta["funding_applied"]
    assert with_funding.costs["fees"] > 0 and with_funding.costs["funding"] > 0 and without.costs["funding"] == 0
    assert with_funding.equity.iloc[-1] < without.equity.iloc[-1]
    rate = adapter.history("BTCUSDT", "funding", window["start"], window["end"], "native")["rate"]
    held_from = with_funding.equity.index[1] + pd.Timedelta("1D")              # entered at the close of bar 1
    expected = rate[rate.index > held_from].sum()
    assert with_funding.costs["funding"] / 1_000_000.0 == pytest.approx(expected, rel=0.15)   # equity drifts from 1.0, hence the tolerance


def test_cash_and_carry_is_hedged_and_collects_the_funding(lab, adapter):
    ids = [SPOT, PERP]
    closes, volumes = lab.panel(ids, START, END, "1d", "close"), lab.panel(ids, START, END, "1d", "volume")
    rate = adapter.history("BTCUSDT", "funding", START, END, "native")["rate"]
    funding = pd.DataFrame({SPOT: 0.0, PERP: accrue_to_bars(rate, closes.index, "1d")}, index=closes.index)
    models = {i: lab.adapter(i.split(":")[0]).cost_model(lab.instrument(i)) for i in ids}
    weights = pd.DataFrame({SPOT: float("nan"), PERP: float("nan")}, index=closes.index)
    weights.iloc[0] = [0.5, -0.5]                                              # enter once, then hold and drift
    result = vector.run_weights(closes, weights, models, volumes=volumes, funding=funding, periods_per_year=365.0)
    assert result.n_trades == 2 and result.costs["fees"] > 0 and result.costs["spread_slippage_impact"] > 0
    spot_vol = closes[SPOT].pct_change().dropna().std()
    assert result.returns.iloc[2:].std() < 0.05 * spot_vol                     # the hedge removes more than 95 % of spot's daily volatility
    # Reconcile with the real payments: the short is a fixed number of coins (entered at the close of bar 1), and each
    # payment is rate x coins x the perpetual's last daily close before the day in which it falls.
    perp = closes[PERP]
    coins = 0.5 * 1_000_000.0 / perp.iloc[1]
    paid = rate[rate.index > closes.index[1] + pd.Timedelta("1D")]
    marks = perp.reindex((paid.index - pd.Timedelta(1, "ns")).floor("D") - pd.Timedelta("1D")).to_numpy()
    expected = float((paid.to_numpy() * coins * marks).sum())
    assert expected > 15_000 and -result.costs["funding"] == pytest.approx(expected, rel=0.02)
    assert result.equity.iloc[-1] > 1_000_000.0 and abs(result.weights[SPOT].iloc[-1] + result.weights[PERP].iloc[-1]) < 0.01
