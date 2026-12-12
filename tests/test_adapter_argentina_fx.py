"""Argentine official / blue / CCL / MEP dollar quotes against real history. Nothing here is mocked.

A cold run makes about fifteen requests (each returns a series' whole history, 0.3-0.7 MB) to two community-run
aggregator APIs. The 2011-2026 quote frames are shared (through the cache) with the example.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import assert_canonical_bars
from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.types import DataKind, MarketType

pytestmark = pytest.mark.live

WINDOW = dict(start="2011-01-01", end="2026-11-01", interval="1d")      # the example's window: same cache files
SERIES = ("USDARS_OFFICIAL", "USDARS_BLUE", "USDARS_CCL", "USDARS_MEP", "USDARS_WHOLESALE")


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("argentina_fx")


@pytest.fixture(scope="module")
def quotes(adapter):
    return {s: adapter.history(s, "quotes", **WINDOW) for s in SERIES + ("USDARS_BLUE_BLUELYTICS",)}


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_argentina_fx", Path(__file__).resolve().parents[1] / "examples" / "argentina_fx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    blue, official, second = result.checks
    assert blue["rows"] == 260 and blue["first_ts"].startswith("2023-01-02") and blue["last_ts"].startswith("2023-12-29")       # every weekday of 2023
    assert official["rows"] == 43 and official["first_ts"].startswith("2023-11-01") and official["last_ts"].startswith("2023-12-29")
    assert second["rows"] == 260 and second["first_ts"].startswith("2023-01-02")


def test_bars_are_canonical_and_built_from_the_daily_quote(adapter, quotes):
    bars = adapter.history("USDARS_BLUE", "bars", "2019-01-01", "2026-01-01")
    assert_canonical_bars(bars, min_rows=1800)
    assert bars.index.name == "ts" and bars.index[0] == utc("2019-01-01") and bars.index[-1] == utc("2025-12-31")              # end is exclusive
    assert bars.index.equals(pd.bdate_range("2019-01-01", "2025-12-31", tz="UTC", name="ts").as_unit(bars.index.unit))         # every weekday, no weekend row
    # One observation a day: open = high = low = close = the mid of that day's buy and sell quotes; no volume is published.
    assert (bars["open"] == bars["close"]).all() and (bars["high"] == bars["low"]).all() and (bars["volume"] == 0.0).all()
    assert np.allclose(bars["close"], (bars["bid"] + bars["ask"]) / 2.0) and (bars["bid"] <= bars["close"]).all() and (bars["close"] <= bars["ask"]).all()
    same = quotes["USDARS_BLUE"].loc["2019-01-01":"2025-12-31"]
    assert np.allclose(bars["close"], same["mid"]) and len(bars) == len(same)
    with pytest.raises(ValueError, match="1d"):
        adapter.fetch("USDARS_BLUE", DataKind.BARS, utc("2024-01-01"), utc("2024-02-01"), "1h")


def test_quotes_are_never_crossed_and_one_sided_rows_are_flagged(adapter, quotes):
    for symbol in SERIES:
        q = quotes[symbol]
        assert list(q.columns) == ["bid", "ask", "mid", "spread_bps", "two_sided"] and q.attrs["manifest"]["rows"] == len(q)
        assert q.index.is_monotonic_increasing and q.index.is_unique and (q.index.day_of_week < 5).all() and q.index[-1] == utc("2026-10-30")
        assert (q["bid"] > 0).all() and (q["bid"] <= q["ask"]).all()                                      # buy <= sell on EVERY served day
        assert (q["two_sided"] == (q["ask"] > q["bid"])).all() and (q.loc[~q["two_sided"], "spread_bps"] == 0).all()
        assert np.allclose(q["spread_bps"], (q["ask"] - q["bid"]) / q["mid"] * 1e4)
    # That holds only because the adapter drops what the SOURCE gets wrong. The raw data does contain buy > sell:
    raw = adapter.raw_quotes("USDARS_BLUE")
    crossed = raw[(raw["bid"] > raw["ask"]) & (raw.index.day_of_week < 5)]
    assert 40 <= len(crossed) <= 70 and set(crossed.index.year) == {2012, 2013, 2014}                    # whole-peso rounding artefacts
    assert not quotes["USDARS_BLUE"].index.isin(crossed.index).any()
    assert (raw.index.day_of_week >= 5).sum() > 1600                                                     # the source repeats quotes over weekends; dropped
    quality = adapter.quality("USDARS_BLUE")
    assert quality["crossed_rows_dropped"] == len(crossed) and quality["crossed_years"] == [2012, 2013, 2014] and quality["first_two_sided"] == "2014-04-08"
    assert quality["share_two_sided_by_year"][2011] == 0.0 and quality["share_two_sided_by_year"][2019] == 1.0
    assert quality["share_whole_peso_quotes_by_year"][2013] == 1.0                                       # 2013 blue at 8-10 pesos, quoted in whole pesos
    # The stated history: blue has no two-sided quote in 2011-2013; CCL and MEP have none before 2023-09-08.
    assert not quotes["USDARS_BLUE"].loc[:"2013-12-31", "two_sided"].any() and quotes["USDARS_BLUE"].loc["2019":"2025", "two_sided"].mean() > 0.99
    for symbol, first in (("USDARS_CCL", "2013-01-02"), ("USDARS_MEP", "2018-10-29")):
        q = quotes[symbol]
        assert q.index[0] == utc(first) and q[q["two_sided"]].index[0] == utc("2023-09-08") and q.loc["2025", "two_sided"].mean() > 0.99


def test_official_step_devaluations_fall_on_the_right_dates(quotes):
    official, wholesale = quotes["USDARS_OFFICIAL"], quotes["USDARS_WHOLESALE"]
    move = official["mid"] / official["mid"].shift(1) - 1.0
    assert move.idxmax() == utc("2023-12-13") and move.max() > 1.0                                        # the December 2023 devaluation: more than doubled
    assert official.at[utc("2023-12-12"), "bid"] == 365.5 and official.at[utc("2023-12-12"), "ask"] == 400.5   # about 366 / 400 before
    assert official.at[utc("2023-12-13"), "bid"] == 780.0 and official.at[utc("2023-12-13"), "ask"] == 820.0   # about 800 after
    assert 0.10 < move[utc("2019-08-12")] < 0.20                                                          # the Monday after the 2019 primary election
    assert 0.20 < move[utc("2023-08-14")] < 0.25                                                          # the Monday after the 2023 primary election
    assert 0.10 < move[utc("2025-04-14")] < 0.15                                                          # controls lifted for individuals, band regime
    wmove = wholesale["mid"] / wholesale["mid"].shift(1) - 1.0
    assert wholesale.at[utc("2015-12-16"), "ask"] == 9.83 and 13.0 < wholesale.at[utc("2015-12-17"), "ask"] < 14.0 and wmove[utc("2015-12-17")] > 0.30   # end of the first cepo
    assert 6.8 < wholesale.at[utc("2014-01-21"), "ask"] < 6.95 and 8.0 <= wholesale.at[utc("2014-01-24"), "ask"] < 8.1                 # January 2014: 6.9 to 8.0


def test_the_brecha_tracks_the_capital_controls(quotes, example):
    premium = example.brecha(quotes["USDARS_BLUE"], quotes["USDARS_WHOLESALE"])
    yearly = premium.groupby(premium.index.year).mean()
    assert abs(yearly[2017]) < 0.05 and abs(yearly[2018]) < 0.05                                          # no controls, no gap
    assert yearly[2013] > 0.4 and yearly[2014] > 0.4                                                      # first cepo
    assert (yearly.loc[2020:2023] > 0.6).all() and yearly[2023] > 1.0                                     # second cepo: the blue dollar cost twice the official
    assert yearly[2026] < 0.05                                                                            # controls on individuals lifted in April 2025


def test_two_sources_agree_on_the_blue_rate(quotes):
    pair = pd.DataFrame({"a": quotes["USDARS_BLUE"]["mid"], "b": quotes["USDARS_BLUE_BLUELYTICS"]["mid"]}).dropna()
    gap = (pair["a"] / pair["b"] - 1.0).abs()
    assert len(pair) > 3900
    # 2011-2022: identical to the peso. That is agreement, but NOT independent evidence — one evidently copied the other.
    assert (gap.loc[:"2022-12-31"] == 0).mean() > 0.999
    # From 2023 they are collected separately and still agree: within 3 % on at least 99 % of days.
    recent = gap.loc["2023-01-01":]
    assert len(recent) >= 990 and (recent == 0).mean() < 0.9                                              # genuinely different observations
    assert recent.median() < 0.005 and recent.quantile(0.95) < 0.02 and (recent < 0.03).mean() >= 0.99
    # The two days on which they do NOT agree are stated, not hidden: 2023-10-19 and 2023-10-20 (a disorderly market before the election).
    assert set(recent[recent >= 0.03].index) == {utc("2023-10-19"), utc("2023-10-20")}
    official = pd.DataFrame({"a": quotes["USDARS_OFFICIAL"]["mid"], "b": quotes["USDARS_BLUE_BLUELYTICS"]["mid"]}).dropna()
    assert len(official) > 3900


def test_metadata_and_the_cost_is_measured_from_the_quotes(adapter, quotes):
    main = {i.symbol: i for i in adapter.list_instruments()}
    assert list(main) == ["USDARS_OFFICIAL", "USDARS_BLUE", "USDARS_CCL", "USDARS_MEP"]
    assert {i.symbol for i in adapter.list_instruments(all=True)} == set(SERIES) | {"USDARS_OFFICIAL_BLUELYTICS", "USDARS_BLUE_BLUELYTICS"}
    for inst in main.values():
        assert inst.market_type is MarketType.FX and (inst.base, inst.quote) == ("USD", "ARS") and inst.tradable and inst.meta["access"]
    assert "informal" in main["USDARS_BLUE"].meta["access"] and "USD 200" in main["USDARS_OFFICIAL"].meta["access"] and "bond" in main["USDARS_CCL"].meta["access"]
    assert main["USDARS_MEP"].meta["inception"] == "2018-10-29"
    for symbol in SERIES:
        q = quotes[symbol]
        measured = float(q.loc[q["two_sided"], "spread_bps"].median())                                   # recomputed here from the same real quotes
        model = adapter.cost_model(adapter.instrument(symbol))
        assert model.half_spread_bps == pytest.approx(measured / 2.0, abs=0.01) and model.half_spread_bps > 5
        assert model.notes.startswith("MEASURED, not assumed") and model.sources and model.fee_bps == (50.0 if symbol in ("USDARS_CCL", "USDARS_MEP") else 0.0)
    blue, official = adapter.cost_model(main["USDARS_BLUE"]), adapter.cost_model(main["USDARS_OFFICIAL"])
    assert 80 < blue.half_spread_bps < 130 and 200 < official.half_spread_bps < 300                      # a round trip costs about 2 % (blue) and 5 % (official)
    assert "ASSUMPTION: 50 bp" in adapter.cost_model(main["USDARS_CCL"]).notes
    assert adapter.limitations[MarketType.FX].startswith("Informal and bond-implied quotes")
    live = adapter.live_quote("USDARS_BLUE")
    assert 0 < live["bid"] <= live["ask"] and live["source"] == "aggregator_quote"
    with pytest.raises(KeyError):
        adapter.instrument("USDARS_TOURIST")


def test_backtest_through_lab_charges_the_measured_spread(lab):
    args = dict(start="2019-01-01", end="2026-01-01", params={"lookback": 60})
    net = lab.backtest("ts_momentum", ["argentina_fx:USDARS_BLUE"], **args)
    free = lab.backtest("ts_momentum", ["argentina_fx:USDARS_BLUE"], costs=ZERO, **args)
    assert net.engine == "vector" and net.metrics["n_periods"] > 1800 and net.n_trades > 5
    assert net.costs["spread_slippage_impact"] > 0 and net.costs["fees"] == 0.0                           # the dealer's spread is the whole cost
    assert net.meta["liquidity_data"] is False                                                           # no volume is published: no liquidity constraint possible
    assert net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["cost_models"]["argentina_fx:USDARS_BLUE"]["half_spread_bps"] == pytest.approx(102.0, abs=5.0)


def test_spike_trades_use_no_future_information_and_pay_the_real_spread(adapter, quotes, example):
    blue = quotes["USDARS_BLUE"]
    premium = example.brecha(blue, quotes["USDARS_OFFICIAL"])
    signal = example.spike_signal(premium)
    cut = utc("2021-06-30")
    pd.testing.assert_series_equal(example.spike_signal(premium.loc[:cut]), signal.loc[:cut])            # row t depends on rows <= t only
    assert not signal.iloc[:example.LOOKBACK - 1].any()
    study = blue.loc[example.STUDY_START:]
    trades = example.trades_after(signal.loc[example.STUDY_START:], study)
    assert len(trades) >= 10 and trades.index.is_monotonic_increasing
    where = {d: i for i, d in enumerate(study.index)}
    for entry, row in trades.iterrows():
        assert signal[row["signal_date"]] and where[entry] == where[row["signal_date"]] + 1              # acted on the quote day AFTER the signal
        assert where[row["exit_date"]] == where[entry] + example.HOLD                                    # closed 20 quote days later
        assert row["bid_entry"] == study.at[entry, "bid"] and row["ask_exit"] == study.at[row["exit_date"], "ask"]   # sell at the bid, buy back at the ask
        assert study.at[entry, "two_sided"] and study.at[row["exit_date"], "two_sided"]
    assert (pd.DatetimeIndex(trades["exit_date"])[:-1] <= trades.index[1:]).all()                        # no overlap
    model = adapter.cost_model(adapter.instrument("USDARS_BLUE")).with_(half_spread_bps=0.0)
    net, at_mid = example.run_trades(trades, model), example.run_trades(trades, model, at_mid=True)
    by_hand = float(((trades["bid_entry"] / trades["ask_exit"] - 1.0) * example.NOTIONAL).sum())
    assert net.metrics["total_pnl"] == pytest.approx(by_hand, abs=1e-6) and not net.metrics["ruined"]
    assert at_mid.metrics["total_pnl"] - net.metrics["total_pnl"] > 100.0 * len(trades)                  # more than 1 % of notional a trade went to the dealer


def test_example_runs_on_real_data(example):
    out = example.main()
    assert out["market"] == "fx" and out["engines"] == ["spread"] and out["metrics"]["n_periods"] == out["n_trades"] >= 10
    assert out["costs"]["bid_ask_spread_paid_through_real_quotes_usd"] > 0
    study = out["mean_reversion_after_spikes"]
    trade = study["trade_sell_usd_after_spike_buy_back_20_days_later"]
    assert trade["net_usd_at_real_bid_ask"] < trade["usd_at_mid_quotes_NO_SPREAD"] and trade["spread_paid_usd"] == out["costs"]["bid_ask_spread_paid_through_real_quotes_usd"]
    assert out["brecha"]["mean_by_year"][2023] > 1.0 and out["brecha"]["mean_by_year"][2018] < 0.05
    costs = out["round_trip_cost"]
    assert 1.0 < costs["blue"]["mean_cost_pct_by_year"][2025] < 2.5 and 3.0 < costs["official"]["mean_cost_pct_by_year"][2025] < 5.0
    assert costs["blue"]["mean_cost_pct_by_year"][2020] > costs["blue"]["mean_cost_pct_by_year"][2025]   # the dealer's margin was far wider in the 2020 squeeze
    assert 2011 not in costs["blue"]["mean_cost_pct_by_year"]                                            # no two-sided quote then: no cost is claimed
    assert out["source_agreement_on_blue_mid"]["share_identical_2011_2022"] == 1.0 and out["source_agreement_on_blue_mid"]["since_2023"]["share_within_3pct"] >= 0.99
