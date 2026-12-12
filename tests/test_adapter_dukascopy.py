"""Dukascopy tick datafeed against real history. Nothing here is mocked.

The server tolerates only slow, spaced requests. Every hourly file is downloaded once into the adapter's raw cache,
so the first run of this module is slow and later runs make only the handful of requests `verify()` insists on.
"""
import io

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.dukascopy import _fx_day
from mqlab.http import http
from mqlab.types import DataKind, MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live
ECB = "https://data-api.ecb.europa.eu/service/data/EXR/D.{ccys}.EUR.SP00.A"
WEEK = dict(start="2024-06-09T21:00", end="2024-06-14T21:00")       # Sunday 17:00 to Friday 17:00 New York (the example's window)


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("dukascopy")


def _ecb(ccys, start, end) -> pd.DataFrame:
    """ECB euro reference rates (units of currency per EUR), one column per currency, indexed by date."""
    text = http.get_text(ECB.format(ccys="+".join(ccys)), params={"startPeriod": start, "endPeriod": end, "format": "csvdata"})
    raw = pd.read_csv(io.StringIO(text))
    return raw.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE").astype(float)


def _mid_at_fix(adapter, symbol, day) -> float:
    """Mean mid over 12:05-12:20 UTC: the ECB concertation is at about 14:10-14:15 CET, i.e. 12:10-12:15 UTC in summer."""
    q = adapter.history(symbol, "quotes", f"{day}T12:05", f"{day}T12:20", "native")
    assert len(q) > 50
    return float(((q["bid"] + q["ask"]) / 2).mean())


def test_verify_fetches_real_ticks_off_the_network(adapter):
    before = adapter.downloads
    result = adapter.verify()
    assert result.ok, result.to_dict()
    assert adapter.downloads - before >= 5          # the raw cache was bypassed too: 3 + 2 hourly files, the shared hour once
    ticks, bars, gold = result.checks
    assert ticks["rows"] == 7128 and ticks["first_ts"].startswith("2024-06-12T14:00:0") and ticks["last_ts"].startswith("2024-06-12T14:59:5")
    assert bars["rows"] == 36 and bars["first_ts"].startswith("2024-06-12T12:00") and bars["last_ts"].startswith("2024-06-12T14:55")
    assert gold["rows"] == 2 and gold["first_ts"].startswith("2020-03-16T13:00")


def test_every_tick_has_bid_below_ask(adapter):
    for symbol, start, end in (("EURUSD", "2024-06-12T14:00", "2024-06-12T15:00"), ("XAUUSD", "2020-03-16T14:00", "2020-03-16T15:00"),
                               ("EURUSD", "2004-06-15T14:00", "2004-06-15T15:00")):
        q = adapter.history(symbol, "quotes", start, end, "native")
        assert len(q) > 500 and q.index.is_monotonic_increasing and q.index.is_unique
        assert q.index[0] >= pd.Timestamp(start, tz="UTC") and q.index[-1] < pd.Timestamp(end, tz="UTC")
        assert (q["bid"] < q["ask"]).all(), symbol
        assert (q["bid"] > 0).all() and (q["bid_size"] > 0).all() and (q["ask_size"] > 0).all()


def test_intraday_bars_are_canonical_complete_and_match_the_ticks(adapter):
    bars = adapter.history("EURUSD", "bars", "2024-06-12T12:00", "2024-06-12T15:00", "5m")
    assert_canonical_bars(bars, min_rows=36)
    assert len(bars) == 36 and (bars.index.to_series().diff().dropna() == pd.Timedelta("5min")).all()     # a liquid afternoon: no empty bar
    assert bars.index[0] == pd.Timestamp("2024-06-12T12:00", tz="UTC") and bars.index[-1] == pd.Timestamp("2024-06-12T14:55", tz="UTC")
    assert (bars["bid_close"] < bars["ask_close"]).all() and (bars["spread_avg"] > 0).all() and (bars["volume"] > 0).all()
    assert ((bars["bid_close"] + bars["ask_close"]) / 2 - bars["close"]).abs().max() < 1e-9
    assert ((bars["ask_close"] - bars["bid_close"]) - bars["spread_close"]).abs().max() < 1e-9
    ticks = adapter.history("EURUSD", "quotes", "2024-06-12T14:00", "2024-06-12T15:00", "native")
    mid = (ticks["bid"] + ticks["ask"]) / 2
    last = bars.iloc[-1]
    final = mid[mid.index >= bars.index[-1]]
    assert last["close"] == pytest.approx(final.iloc[-1], abs=1e-9) and last["high"] == pytest.approx(final.max(), abs=1e-9)
    assert last["low"] == pytest.approx(final.min(), abs=1e-9)
    hourly = adapter.history("EURUSD", "bars", "2024-06-12T12:00", "2024-06-12T15:00", "1h")              # coarser bars are the same ticks
    assert len(hourly) == 3 and hourly["volume"].sum() == pytest.approx(bars["volume"].sum()) and hourly["ticks"].sum() == bars["ticks"].sum()
    assert hourly["open"].iloc[0] == bars["open"].iloc[0] and hourly["close"].iloc[-1] == bars["close"].iloc[-1]
    assert hourly["high"].max() == bars["high"].max() and hourly["low"].min() == bars["low"].min()


def test_fx_day_rolls_at_17_new_york_in_winter_and_summer():
    stamps = pd.DatetimeIndex(["2024-01-10T21:59", "2024-01-10T22:00", "2024-06-12T20:59", "2024-06-12T21:00", "2024-06-14T21:30", "2024-06-16T21:30"], tz="UTC")
    assert [d.strftime("%Y-%m-%d") for d in _fx_day(stamps)] == ["2024-01-10", "2024-01-11", "2024-06-12", "2024-06-13", "2024-06-17", "2024-06-17"]


def test_weekend_leaves_a_gap_and_nothing_is_invented(adapter):
    bars = adapter.history("EURUSD", "bars", "2024-06-14T18:00", "2024-06-17T02:00", "1h")
    assert_canonical_bars(bars, min_rows=6)
    closed = bars[(bars.index >= pd.Timestamp("2024-06-14T21:00", tz="UTC")) & (bars.index < pd.Timestamp("2024-06-16T21:00", tz="UTC"))]
    assert closed.empty                                                   # Friday 17:00 to Sunday 17:00 New York: no ticks, no bars
    assert list(bars.index.strftime("%d %H")) == ["14 18", "14 19", "14 20", "16 21", "16 22", "16 23", "17 00", "17 01"]
    before = adapter.downloads
    saturday = adapter.fetch("EURUSD", DataKind.QUOTES, pd.Timestamp("2024-06-15T08:00", tz="UTC"), pd.Timestamp("2024-06-15T12:00", tz="UTC"), "native")
    assert saturday.empty and adapter.downloads == before                 # known closure: not even requested


def test_daily_bars_end_at_the_new_york_close_and_agree_with_the_ecb(adapter):
    daily = adapter.history("EURUSD", "bars", "2024-06-10", "2024-06-15", "1d")
    assert_canonical_bars(daily, min_rows=5)
    assert list(daily.index.strftime("%Y-%m-%d")) == ["2024-06-10", "2024-06-11", "2024-06-12", "2024-06-13", "2024-06-14"]
    # Friday's bar closes on the last tick before Friday 17:00 New York (21:00 UTC); Monday's opens on Sunday evening's first tick.
    friday = adapter.history("EURUSD", "quotes", "2024-06-14T20:00", "2024-06-14T21:00", "native")
    sunday = adapter.history("EURUSD", "quotes", "2024-06-09T21:00", "2024-06-09T22:00", "native")
    assert daily["close"].iloc[-1] == pytest.approx((friday["bid"].iloc[-1] + friday["ask"].iloc[-1]) / 2, abs=1e-9)
    assert daily["open"].iloc[0] == pytest.approx((sunday["bid"].iloc[0] + sunday["ask"].iloc[0]) / 2, abs=1e-9)
    # the daily bars are the same ticks as the hourly bars of the same FX week
    hourly = adapter.history("EURUSD", "bars", interval="1h", **WEEK)
    assert daily["ticks"].sum() == hourly["ticks"].sum() and daily["high"].max() == hourly["high"].max() and daily["low"].min() == hourly["low"].min()
    ecb = _ecb(["USD"], "2024-06-10", "2024-06-14")["USD"]
    assert len(ecb) == 5
    # (a) 17:00 New York close against a 14:15 CET fixing: seven hours apart, so within 1 % (the 12th had US CPI and the FOMC in between)
    gap = (daily["close"].to_numpy() / ecb.to_numpy() - 1)
    assert abs(gap).max() < 0.01, gap
    # (b) the mid AT the fixing time agrees to a few pips
    at_fix = pd.Series({day: _mid_at_fix(adapter, "EURUSD", day) for day in ecb.index})
    assert ((at_fix / ecb - 1).abs() < 5e-4).all(), (at_fix / ecb - 1)


def test_price_scales_agree_with_ecb_cross_rates_and_known_levels(adapter):
    """Confirms the 10^5 / 10^3 scale of every listed instrument against an independent price."""
    day = "2024-06-12"
    ecb = _ecb(["USD", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD"], day, day).iloc[0].to_dict()
    ecb["EUR"] = 1.0
    for inst in adapter.list_instruments():
        mid = _mid_at_fix(adapter, inst.symbol, day)
        if inst.market_type is MarketType.FX:
            reference = ecb[inst.quote] / ecb[inst.base]
            assert abs(mid / reference - 1) < 1e-3, (inst.symbol, mid, reference)
    assert 2250 < _mid_at_fix(adapter, "XAUUSD", day) < 2400            # gold traded around USD 2,310-2,340 that day
    assert 27 < _mid_at_fix(adapter, "XAGUSD", day) < 32                # silver around USD 29-30
    yen = adapter.history("USDJPY", "quotes", "2015-01-15T09:00", "2015-01-15T10:00", "native")
    assert 115.5 < yen["bid"].min() and yen["ask"].max() < 118.5        # USD/JPY was 116-118 on 15 January 2015
    gold = adapter.history("XAUUSD", "quotes", "2020-03-16T14:00", "2020-03-16T15:00", "native")
    assert 1440 < gold["bid"].min() and gold["ask"].max() < 1580        # gold's range on 16 March 2020 was about 1,451-1,575


def test_spread_is_a_fraction_of_a_pip_now_and_about_a_pip_in_2004(adapter):
    pip = adapter.instrument("EURUSD").tick_size
    recent = adapter.history("EURUSD", "quotes", "2024-06-12T14:00", "2024-06-12T15:00", "native")
    old = adapter.history("EURUSD", "quotes", "2004-06-15T14:00", "2004-06-15T15:00", "native")
    recent_pips, old_pips = (recent["ask"] - recent["bid"]) / pip, (old["ask"] - old["bid"]) / pip
    assert 0.0 < recent_pips.median() < 0.5 and recent_pips.mean() < 0.5
    assert 0.7 < old_pips.median() < 2.0
    assert len(recent) > 5 * len(old)                                    # and the feed ticks far more often now


def test_swiss_franc_floor_removal_appears_at_0930_utc(adapter):
    """15 January 2015: the SNB dropped the EUR/CHF 1.20 floor at 09:30 UTC (10:30 Zurich)."""
    q = adapter.history("EURCHF", "quotes", "2015-01-15T09:00", "2015-01-15T10:00", "native")
    mid = (q["bid"] + q["ask"]) / 2
    cut = pd.Timestamp("2015-01-15T09:30", tz="UTC")
    before, after = mid[mid.index < cut], mid[mid.index >= cut]
    assert 1.2000 < before.min() and before.max() < 1.2030               # pinned just above the floor until the announcement
    assert after.min() < 1.05                                            # and far through it within the half hour
    first_break = mid[mid < 1.1990].index[0]
    assert cut <= first_break < cut + pd.Timedelta(minutes=2), first_break
    spread = q["ask"] - q["bid"]
    assert spread[q.index >= cut].mean() > 10 * spread[q.index < cut].mean()   # the measured spread blew out


def test_instrument_metadata_and_cost_model_have_real_values(adapter):
    listed = {i.symbol: i for i in adapter.list_instruments()}
    assert {"EURUSD", "USDJPY", "EURCHF", "XAUUSD", "XAGUSD"} <= set(listed) and len(listed) == 15
    eur, jpy, gold = listed["EURUSD"], listed["USDJPY"], listed["XAUUSD"]
    assert (eur.base, eur.quote, eur.market_type, eur.tick_size, eur.meta["price_scale"]) == ("EUR", "USD", MarketType.FX, 1e-4, 1e5)
    assert (jpy.tick_size, jpy.meta["price_scale"]) == (1e-2, 1e3) and gold.market_type is MarketType.COMMODITY and gold.meta["price_scale"] == 1e3
    cost, metal = adapter.cost_model(eur), adapter.cost_model(gold)
    assert cost.fee_bps == 0.35 and metal.fee_bps == 0.525 and cost.sources and "dukascopy.com" in cost.sources[0]
    assert 0 < cost.half_spread_bps < 1.0 and cost.slippage_bps == 0.0 and cost.financing_bps_annual == 0.0
    assert "rollover" in cost.notes and "NOT charged" in cost.notes
    assert adapter.limitations[MarketType.FX] and adapter.limitations[MarketType.COMMODITY]


def test_fetch_refuses_absurd_windows_without_touching_the_server(adapter):
    before = adapter.downloads
    with pytest.raises(ValueError, match="hourly files are not in the local cache"):
        adapter.fetch("EURUSD", DataKind.BARS, pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC"), "1d")
    with pytest.raises(ValueError, match="at most 48 hours"):
        adapter.fetch("EURUSD", DataKind.QUOTES, pd.Timestamp("2023-01-02", tz="UTC"), pd.Timestamp("2023-02-02", tz="UTC"), "native")
    assert adapter.downloads == before


def test_backtest_charges_the_measured_spread(lab, adapter):
    from mqlab.costs import ZERO
    ids, span = ["dukascopy:EURUSD", "dukascopy:USDJPY"], dict(start="2024-06-11T00:00", end="2024-06-12T00:00", interval="5m")
    measured = {i: adapter.measured_cost_model(i.split(":")[1], **span) for i in ids}
    stats = adapter.measured_spread("EURUSD", **span)
    assert stats["bars"] == 288 and 0 < stats["spread_pips_close_mean"] < 1.0                     # a full day of 5-minute bars, sub-pip spread
    assert measured[ids[0]].half_spread_bps == pytest.approx(stats["half_spread_bps_close"]) and "MEASURED" in measured[ids[0]].notes
    net = lab.backtest("mean_reversion", ids, costs=measured, **span)
    no_spread = lab.backtest("mean_reversion", ids, costs={i: m.with_(half_spread_bps=0.0) for i, m in measured.items()}, **span)
    free = lab.backtest("mean_reversion", ids, costs=ZERO, liquidity=False, **span)
    assert net.metrics["n_periods"] == 287 and net.n_trades > 20
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0 and no_spread.costs["spread_slippage_impact"] == 0
    assert net.equity.iloc[-1] < no_spread.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["periods_per_year"] == 260.0 * 288 and len(net.meta["data_manifests"]) == 2
