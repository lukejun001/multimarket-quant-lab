"""Overnight reference rates (New York Fed, ECB, Bank of England) against real history. Nothing here is mocked.

A cold run makes about a dozen small requests to three central-bank APIs. The SOFR and EFFR frames for 2018-2025 are
shared (through the cache) with the example.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.base import AdapterUnavailable
from mqlab.engines.spread import run_spread
from mqlab.types import DataKind, MarketType

pytestmark = pytest.mark.live

WINDOW = dict(start="2018-04-02", end="2026-01-01", interval="1d")      # the example's window: same cache files


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("nyfed_rates")


@pytest.fixture(scope="module")
def sofr(adapter):
    return adapter.history("SOFR", "curve", **WINDOW)


@pytest.fixture(scope="module")
def effr(adapter):
    return adapter.history("EFFR", "curve", **WINDOW)


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_nyfed_rates", Path(__file__).resolve().parents[1] / "examples" / "nyfed_rates.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    september, year, estr, sonia = result.checks
    assert september["rows"] == 20 and september["first_ts"].startswith("2019-09-03") and september["last_ts"].startswith("2019-09-30")   # Labor Day is absent
    assert year["rows"] == 250 and year["first_ts"].startswith("2022-01-03") and year["last_ts"].startswith("2022-12-30")
    assert estr["rows"] == 23 and estr["first_ts"].startswith("2019-10-01") and estr["last_ts"].startswith("2019-10-31")                 # the first month of the rate
    assert sonia["rows"] == 22 and sonia["first_ts"].startswith("2020-01-02") and sonia["last_ts"].startswith("2020-01-31")


def test_curve_is_canonical_and_complete(adapter, sofr, effr):
    for frame, columns in ((sofr, ["rate", "p1", "p25", "p75", "p99", "volume_bn"]),
                           (effr, ["rate", "p1", "p25", "p75", "p99", "volume_bn", "target_from", "target_to", "intraday_low", "intraday_high", "std_dev"])):
        assert isinstance(frame.index, pd.DatetimeIndex) and str(frame.index.tz) == "UTC" and frame.index.name == "ts"
        assert frame.index.is_monotonic_increasing and frame.index.is_unique and list(frame.columns) == columns
        assert frame.attrs["allow_nonpositive"] is True and frame.attrs["manifest"]["rows"] == len(frame) and frame.attrs["manifest"]["sha256"]
        assert frame.index[0] == utc("2018-04-02") and frame.index[-1] == utc("2025-12-31")                 # end is exclusive
        assert (frame.index.day_of_week < 5).all() and (frame.index == frame.index.normalize()).all()         # business days, stamped at 00:00Z
        assert frame.index.to_series().diff().dt.days.max() <= 4                                            # never more than a long weekend: no missing week
        assert frame["rate"].notna().all() and frame["volume_bn"].notna().all() and (frame["volume_bn"] > 0).all()
    assert len(sofr) == 1936 and len(effr) == 1946
    # The two calendars really differ: EFFR is published on Good Friday and a few similar days, SOFR is not. Nothing is filled in.
    extra = effr.index.difference(sofr.index)
    assert len(extra) == 10 and utc("2019-04-19") in extra and utc("2024-03-29") in extra and len(sofr.index.difference(effr.index)) == 0
    assert (sofr.dropna()["p1"] <= sofr.dropna()["p25"]).all() and (sofr.dropna()["p25"] <= sofr.dropna()["rate"]).all()
    assert (sofr.dropna()["rate"] <= sofr.dropna()["p75"]).all() and (sofr.dropna()["p75"] <= sofr.dropna()["p99"]).all()
    one_day = adapter.history("SOFR", "curve", "2019-09-17", "2019-09-18")
    assert len(one_day) == 1 and one_day.index[0] == utc("2019-09-17")                                      # start inclusive, end exclusive
    with pytest.raises(ValueError):
        adapter.history("SOFR", "bars", "2019-09-01", "2019-10-01")
    with pytest.raises(ValueError, match="1d"):
        adapter.fetch("SOFR", DataKind.CURVE, utc("2019-09-01"), utc("2019-10-01"), "1h")


def test_september_2019_repo_spike_matches_public_record(sofr, effr):
    day = utc("2019-09-17")
    assert sofr.at[day, "rate"] == 5.25 and sofr.at[day, "p99"] == 9.0 and sofr.at[day, "p1"] == 2.25       # New York Fed: SOFR 5.25 %, 99th percentile 9 %
    assert sofr.at[utc("2019-09-16"), "rate"] == 2.43 and sofr.at[utc("2019-09-18"), "rate"] == 2.55
    assert effr.at[day, "rate"] == 2.30 and (effr.at[day, "target_from"], effr.at[day, "target_to"]) == (2.0, 2.25)   # EFFR printed ABOVE the target range
    spread = (sofr["rate"] - effr["rate"]).dropna()
    assert spread.idxmax() == day and spread.max() == pytest.approx(2.95) and spread.nlargest(2).iloc[1] < 1.0   # by far the widest day on record


def test_compounded_sofr_reproduces_the_published_sofr_index(adapter, sofr, example):
    index = adapter.history("SOFR_INDEX", "curve", **WINDOW)
    assert index.index[0] == utc("2020-03-02") and index["index"].iloc[0] == pytest.approx(1.04085026, abs=1e-9)   # first published value
    assert list(index.columns) == ["index", "avg_30d", "avg_90d", "avg_180d"] and len(index.index.difference(sofr.index)) == 0
    computed = example.compounded(sofr["rate"])                      # from 1.0 on 2018-04-02, two years before the index was first published
    both = pd.DataFrame({"computed": computed, "published": index["index"]}).dropna()
    assert len(both) == len(index) == 1458
    assert (both["computed"] - both["published"]).abs().max() < 1e-8                                        # the index is published to 8 decimals
    a, b = utc("2021-06-30"), utc("2025-12-31")
    assert both.at[b, "computed"] / both.at[a, "computed"] == pytest.approx(both.at[b, "published"] / both.at[a, "published"], abs=1e-8)
    # Day counts matter: without the weekend convention (Friday's rate counts three days) the index is NOT reproduced.
    naive = (1.0 + sofr["rate"] / 100.0 / 360.0).cumprod().shift(1).fillna(1.0)
    assert abs(naive[b] - both.at[b, "published"]) > 0.05


def test_effr_sits_inside_the_fomc_target_range(adapter, effr):
    long = adapter.history("EFFR", "curve", "2008-12-01", "2026-01-01")
    assert np.isnan(long.at[utc("2008-12-15"), "target_to"]) and long.at[utc("2008-12-15"), "target_from"] == 1.0   # a single target until 2008-12-15
    assert (long.at[utc("2008-12-16"), "target_from"], long.at[utc("2008-12-16"), "target_to"]) == (0.0, 0.25)      # the first target RANGE
    ranged = long[long["target_to"].notna()]
    assert len(ranged) > 4200 and (ranged["target_to"] - ranged["target_from"]).round(6).eq(0.25).all()             # always 25 bp wide
    outside = ranged[(ranged["rate"] < ranged["target_from"]) | (ranged["rate"] > ranged["target_to"])]
    assert len(outside) <= 2 and utc("2019-09-17") in outside.index                                         # the repo spike is one of the (two) exceptions
    hike = utc("2023-07-27")                                                                                # FOMC 2023-07-26: 5.25-5.50 %, effective next day
    assert (effr.at[hike, "target_from"], effr.at[hike, "target_to"], effr.at[hike, "rate"]) == (5.25, 5.5, 5.33)
    assert effr.at[utc("2023-07-26"), "rate"] == 5.08


def test_estr_and_sonia_match_public_record(adapter):
    estr = adapter.history("ESTR", "curve", "2019-10-01", "2019-11-01")
    assert list(estr.columns) == ["rate", "p25", "p75", "volume_bn", "n_transactions"] and estr.attrs["allow_nonpositive"] is True
    assert estr["rate"].iloc[0] == -0.549 and (estr["rate"] < 0).all()                                      # the first €STR ever published: -0.549 %
    assert (estr["p25"] <= estr["rate"]).all() and (estr["rate"] <= estr["p75"]).all() and estr["volume_bn"].between(20, 60).all()
    sonia = adapter.history("SONIA", "curve", "2020-01-01", "2020-05-01")
    assert (sonia.index.day_of_week < 5).all() and sonia.loc["2020-01"].shape[0] == 22
    assert sonia.loc["2020-01", "rate"].between(0.70, 0.72).all()                                           # Bank Rate 0.75 %
    assert sonia.loc["2020-04", "rate"].between(0.05, 0.08).all()                                           # Bank Rate cut to 0.10 % on 2020-03-19


def test_instruments_are_reference_series_and_the_zero_cost_is_explained(adapter):
    instruments = {i.symbol: i for i in adapter.list_instruments()}
    assert set(instruments) == {"SOFR", "EFFR", "OBFR", "BGCR", "TGCR", "SOFR_INDEX", "ESTR", "SONIA"}
    for inst in instruments.values():
        assert inst.market_type is MarketType.RATE and inst.tradable is False and inst.settlement == "none"
        assert inst.meta["trades_against"] and inst.meta["published"] and inst.meta["day_count"] in ("ACT/360", "ACT/365")
    assert "SOFR futures" in instruments["SOFR"].meta["trades_against"] and instruments["SOFR"].meta["inception"] == "2018-04-02"
    assert instruments["ESTR"].quote == "EUR" and instruments["SONIA"].quote == "GBP" and instruments["SONIA"].meta["day_count"] == "ACT/365"
    costs = adapter.cost_model(instruments["SOFR"])
    assert costs.fee_bps == 0 and costs.half_spread_bps == 0 and costs.trade_cost_frac(1.0, 1000.0) == 0.0
    assert "NON-TRADABLE REFERENCE SERIES" in costs.notes and "not net returns" in costs.notes and costs.sources   # zero only because nothing here trades
    assert adapter.limitations[MarketType.RATE].startswith("Reference rates only")
    with pytest.raises(AdapterUnavailable, match="reference rate"):
        adapter.live_quote("SOFR")
    with pytest.raises(KeyError):
        adapter.instrument("LIBOR")


def test_basis_through_the_spread_engine_uses_no_future_information_and_adds_up(adapter, sofr, effr, example):
    legs = example.common_periods(sofr["rate"], effr["rate"])
    assert len(legs) == len(sofr) - 1 and legs.notna().all().all()
    # Each period's interest uses only that period's own fixing(s): truncating the future leaves the past unchanged.
    cut = utc("2021-01-04")
    early = example.common_periods(sofr.loc[:cut, "rate"], effr.loc[:cut, "rate"])
    pd.testing.assert_frame_equal(early, legs.loc[early.index])
    costs = adapter.cost_model(adapter.instrument("SOFR"))
    notional = pd.Series(1_000_000.0, index=legs.index)
    result = run_spread(legs["effr"], legs["sofr"], notional, costs, capital=1_000_000.0, periods_per_year=250.0)
    own_calendar = (example.accrual(sofr["rate"]).sum() - example.accrual(effr["rate"]).sum()) * 1_000_000.0
    assert result.metrics["total_pnl"] == pytest.approx(own_calendar, abs=1e-4) and -400 < own_calendar < -100   # SOFR earned slightly LESS than EFFR
    assert result.costs == {"fees": 0.0, "spread_slippage_impact": 0.0}        # zero by design: reference rates (asserted, not assumed away)
    assert result.n_trades == len(legs) and result.metrics["n_periods"] == len(legs)
    # Sanity of the levels: a dollar rolled at SOFR from 2018-04-02 to 2025-12-31 grew by about 22.6 %.
    assert example.compounded(sofr["rate"]).iloc[-1] == pytest.approx(1.2264, abs=2e-4)
    assert example.compounded(effr["rate"]).iloc[-1] == pytest.approx(1.2267, abs=2e-4)


def test_example_runs_on_real_data(example):
    out = example.main()
    assert out["market"] == "rate" and out["engines"] == ["spread"] and out["metrics"]["n_periods"] == 1935 and out["n_trades"] == 1935
    assert out["costs"] == {"fees": 0.0, "spread_slippage_impact": 0.0} and "NON-TRADABLE" in out["cost_model_note"]
    check = out["sofr_index_check"]
    assert check["published_dates_compared"] == 1458 and check["max_abs_difference"] < 1e-8 and check["published_ratio"] == check["computed_ratio"]
    carry = out["carry"]
    assert carry["receive_sofr_pay_effr_on_1m_usd"] == carry["same_from_each_leg_on_its_own_calendar"] and carry["days_effr_published_but_sofr_not"] == 10
    study = out["repo_spike_study"]
    assert next(iter(study["ten_widest_days_bp"])) == "2019-09-17" and study["2019-09-17"]["spread_bp"] == 295.0
    assert study["share_of_those_on_a_month_end"] > 3 * study["share_of_all_days_that_are_month_ends"]      # spikes cluster on month-ends
