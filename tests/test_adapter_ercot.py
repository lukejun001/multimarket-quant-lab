"""ERCOT settlement point prices against the real yearly files. Nothing here is mocked.

The 2021-2022 North-hub window is the one the example uses, so it is downloaded once and then served from the cache.
"""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.base import AdapterUnavailable
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread

pytestmark = pytest.mark.live

TZ = "America/Chicago"
WINDOW = ("2021-01-01T06:00", "2023-01-01T06:00")          # 2021-01-01 00:00 CST .. 2023-01-01 00:00 CST
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ercot.py"


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("ercot")


@pytest.fixture(scope="module")
def curve(adapter):
    return adapter.history("HB_NORTH", "curve", *WINDOW, "1h")


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(EXAMPLE), run_name="mqlab_example")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    hourly, quarter = result.checks
    assert hourly["rows"] == 28 * 24 and hourly["first_ts"].startswith("2021-02-01T00:00") and hourly["last_ts"].startswith("2021-02-28T23:00")
    assert quarter["rows"] == 14 * 96 and quarter["first_ts"].startswith("2021-11-01T00:00") and quarter["last_ts"].startswith("2021-11-14T23:45")


def test_hourly_curve_is_complete_and_in_utc(curve):
    assert list(curve.columns) == ["day_ahead", "real_time"] and curve.attrs["allow_nonpositive"] is True
    assert isinstance(curve.index, pd.DatetimeIndex) and str(curve.index.tz) == "UTC" and curve.index.name == "ts"
    assert len(curve) == 2 * 8760 and curve.index[0] == utc(WINDOW[0]) and curve.index[-1] == utc("2023-01-01T05:00")
    assert curve.index.equals(pd.date_range(curve.index[0], curve.index[-1], freq="h", name="ts"))     # no hour missing, none repeated
    assert curve.notna().all().all()
    assert curve.attrs["manifest"]["rows"] == len(curve) and curve.attrs["manifest"]["sha256"]


def test_local_days_have_24_hours_except_the_daylight_saving_days(curve):
    local = curve.index.tz_convert(TZ)
    hours = pd.Series(1, index=local).groupby(local.date).sum()
    odd = {str(day): int(n) for day, n in hours.items() if n != 24}
    assert odd == {"2021-03-14": 23, "2021-11-07": 25, "2022-03-13": 23, "2022-11-06": 25}
    assert len(hours) == 730


def test_daylight_saving_hours_land_on_the_right_utc_instants(curve, adapter):
    """Expected prices were read off ERCOT's own files by hand (a separate pass over the raw workbook rows)."""
    da = curve["day_ahead"]
    # Fall back, 2021-11-07: Hour Ending 01:00 = 00:00 CDT = 05:00Z; HE 02:00 flag N = 01:00 CDT = 06:00Z;
    # HE 02:00 flag Y (the repeated hour) = 01:00 CST = 07:00Z; HE 03:00 = 02:00 CST = 08:00Z.
    assert [da[utc(f"2021-11-07T{h:02d}:00")] for h in (5, 6, 7, 8)] == [30.12, 27.57, 28.59, 29.02]
    # Spring forward, 2021-03-14: HE 02:00 = 01:00 CST = 07:00Z, then HE 04:00 = 03:00 CDT = 08:00Z (HE 03:00 does not exist).
    assert [da[utc(f"2021-03-14T{h:02d}:00")] for h in (6, 7, 8)] == [18.36, 15.73, 14.54]

    native = adapter.history("HB_NORTH", "curve", "2021-11-06T05:00", "2021-11-09T06:00", "15m")       # three local days around the change
    assert list(native.columns) == ["real_time"] and native.attrs["allow_nonpositive"] is True
    assert (native.index.to_series().diff().dropna() == pd.Timedelta("15min")).all()
    local = native.index.tz_convert(TZ)
    assert pd.Series(1, index=local).groupby(local.date).sum().tolist() == [96, 100, 96]
    first_pass = native.loc[utc("2021-11-07T06:00"):utc("2021-11-07T06:45"), "real_time"].tolist()   # Delivery Hour 2, flag N
    second_pass = native.loc[utc("2021-11-07T07:00"):utc("2021-11-07T07:45"), "real_time"].tolist()  # Delivery Hour 2, flag Y
    assert first_pass == [23.59, 24.08, 24.09, 23.37] and second_pass == [24.91, 24.41, 23.21, 24.51]
    hourly = native["real_time"].groupby(native.index.floor("h")).mean()                             # the hourly leg is the plain mean of four intervals
    np.testing.assert_allclose(hourly.to_numpy(), curve.loc[hourly.index, "real_time"].to_numpy(), rtol=0, atol=1e-9)

    spring = adapter.history("HB_NORTH", "curve", "2021-03-14T06:00", "2021-03-15T05:00", "15m")       # the 23-hour local day
    assert len(spring) == 92
    assert spring.loc[utc("2021-03-14T07:00"):utc("2021-03-14T08:45"), "real_time"].tolist() == [3.34, 3.62, 4.54, 8.53, 7.34, 13.86, 12.15, 11.33]


def test_winter_storm_uri_is_at_the_right_utc_hours(curve):
    """Independent fact: during Winter Storm Uri the PUCT ordered scarcity pricing on 15 Feb 2021 and ERCOT real-time
    prices sat at the $9,000/MWh cap until 09:00 Central on Friday 19 Feb (Independent Market Monitor letter to the
    PUCT, 4 March 2021, Project 51812: prices were held at the cap until 09:00 on 19 Feb). 09:00 CST is 15:00 UTC."""
    rt, da = curve["real_time"], curve["day_ahead"]
    pinned = rt.loc[utc("2021-02-16T06:00"):utc("2021-02-19T14:00")]          # 16 Feb 00:00 CST .. the hour ending 09:00 CST on 19 Feb
    assert len(pinned) == 81 and pinned.min() > 8900 and pinned.max() < 9300
    assert rt[utc("2021-02-19T14:00")] > 8900 > 1000 > rt[utc("2021-02-19T15:00")] > rt[utc("2021-02-19T16:00")]
    assert rt[utc("2021-02-19T16:00")] < 50                                   # one hour after the order lapsed
    assert rt.loc[utc("2021-02-01T06:00"):utc("2021-02-08T05:00")].median() < 50  # an ordinary week just before (it had one brief spike)
    assert da.loc[utc("2021-02-17T06:00"):utc("2021-02-19T05:00")].mean() > 8000  # the day-ahead market priced the emergency too
    assert curve.loc[:utc("2021-12-31T23:00"), "real_time"].max() < 9500      # cap plus adders, never beyond


def test_negative_prices_exist_and_survive_the_round_trip(curve, adapter):
    negative = curve["real_time"] < 0
    assert negative.sum() > 100 and curve["real_time"].min() < -100
    again = adapter.history("HB_NORTH", "curve", *WINDOW, "1h")               # read back from the parquet cache
    assert again.attrs["manifest"]["cache"] == "hit" and again.attrs["allow_nonpositive"] is True
    pd.testing.assert_frame_equal(again, curve)
    assert (again["real_time"] < 0).sum() == negative.sum()
    worst = curve["real_time"].idxmin()
    native = adapter.history("HB_NORTH", "curve", worst, worst + pd.Timedelta("1h"), "15m")
    assert len(native) == 4 and native["real_time"].mean() == pytest.approx(curve.loc[worst, "real_time"]) and native["real_time"].min() < 0


def test_instruments_and_cost_model_are_explicit(adapter):
    curated, everything = adapter.list_instruments(), adapter.list_instruments(all=True)
    assert len(curated) == 9 and len(everything) == 15
    assert {i.symbol for i in everything} == set(adapter._year("dam", 2021)["point"].unique())      # exactly the points in ERCOT's file
    hub, zone = adapter.instrument("HB_NORTH"), adapter.instrument("LZ_HOUSTON")
    assert (hub.market_type.value, hub.settlement, hub.quote, hub.base) == ("power", "cash", "USD", "MWh")
    assert hub.meta["price_unit"] == "USD/MWh" and hub.meta["node_type"] == "hub" and zone.meta["node_type"] == "load_zone"
    assert hub.meta["buy_and_hold"] is False and hub.meta["storable"] is False and "cannot be stored" in hub.meta["note"]
    cost = adapter.cost_model(hub)
    assert cost.fee_per_unit == 0.10 and cost.fee(50.0, 10.0) == pytest.approx(1.0) and cost.sources
    assert "ESTIMATE" in cost.notes and "COLLATERAL" in cost.notes
    assert "market-participant" in adapter.limitations[hub.market_type] and adapter.fidelity == "settlement"
    with pytest.raises(KeyError):
        adapter.instrument("HB_NOWHERE")
    with pytest.raises(AdapterUnavailable):
        adapter.live_quote("HB_NORTH")


def test_spread_backtest_charges_the_uplift_estimate(curve, adapter, example):
    cost = adapter.cost_model(adapter.instrument("HB_NORTH"))
    quantity = example["virtual_quantities"](curve)
    assert set(np.unique(quantity)) <= {-1.0, 0.0, 1.0} and (quantity != 0).sum() > 16000
    net = run_spread(curve["day_ahead"], curve["real_time"], quantity, cost, periods_per_year=8760.0)
    free = run_spread(curve["day_ahead"], curve["real_time"], quantity, ZERO, periods_per_year=8760.0)
    assert net.engine == "spread" and net.metrics["n_periods"] == len(curve) and net.n_trades == int((quantity != 0).sum())
    assert net.costs["fees"] == pytest.approx(0.10 * quantity.abs().sum()) and free.costs["fees"] == 0
    assert net.metrics["total_pnl"] == pytest.approx(free.metrics["total_pnl"] - net.costs["fees"])
    assert net.metrics["gross_pnl"] == pytest.approx((quantity * (curve["real_time"] - curve["day_ahead"])).sum())
    summary = example["main"]()                                                # the reproducible example itself, on the same cached data
    assert summary["engines"] == ["spread"] and summary["metrics"]["n_periods"] == 17520 and summary["costs"]["fees"] > 0
    assert summary["headline"]["total_pnl_usd"] == pytest.approx(net.metrics["total_pnl"])
    long_, short_ = summary["comparison"]["always_long_da_net"], summary["comparison"]["always_short_da_net"]
    assert long_["gross_pnl_usd"] == pytest.approx(-short_["gross_pnl_usd"]) and long_["mwh_traded"] == 17520


def test_quantities_for_day_d_do_not_use_day_d_minus_1_or_later(curve, example):
    """Remove every price from local day D-1 onward (day D keeps only its empty rows): the quantities for D must not move."""
    decide = example["virtual_quantities"]
    full = decide(curve)
    local_day = pd.DatetimeIndex(curve.index.tz_convert(TZ).tz_localize(None).normalize())
    checked = 0
    for day in pd.to_datetime(["2021-02-17", "2021-03-14", "2021-03-15", "2021-07-04", "2021-11-07", "2021-11-08", "2022-06-01", "2022-12-31"]):
        on_day = local_day == day
        history_only = curve[local_day < day - pd.Timedelta(days=1)]
        blank_day = pd.DataFrame(np.nan, index=curve.index[on_day], columns=curve.columns)
        cut = decide(pd.concat([history_only, blank_day]))
        pd.testing.assert_series_equal(cut[cut.index.isin(curve.index[on_day])], full[on_day], check_freq=False)
        assert full[on_day].abs().sum() > 0                                    # the rule really was in the market that day
        checked += 1
    assert checked == 8
    # The rule does respond to the last day it is allowed to see (D-2), and not to D-1.
    poisoned = curve.copy()
    day = pd.Timestamp("2022-06-01")
    seen = local_day == day - pd.Timedelta(days=2)
    poisoned.loc[seen, "real_time"] = poisoned.loc[seen, "day_ahead"] + 1e6     # an absurd D-2 must flip day D to long everywhere
    assert (decide(poisoned)[local_day == day] == 1.0).all()
    unseen = local_day == day - pd.Timedelta(days=1)
    poisoned = curve.copy()
    poisoned.loc[unseen, "real_time"] = poisoned.loc[unseen, "day_ahead"] + 1e6  # the same shock on D-1 must not reach day D
    pd.testing.assert_series_equal(decide(poisoned)[local_day == day], full[local_day == day])
