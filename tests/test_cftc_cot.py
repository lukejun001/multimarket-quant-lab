"""CFTC Commitments of Traders source: the publication lag, trailing percentiles, mapping and sign, cache. Offline tests use small
hand-made rows shaped like the real API responses; the two live tests check one published report."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from mqlab.sources import cftc_cot as cot


def legacy_row(day, oi=1000, nc_long=300, nc_short=100, c_long=200, c_short=500):
    return {"report_date_as_yyyy_mm_dd": f"{day}T00:00:00.000", "open_interest_all": str(oi), "noncomm_positions_long_all": str(nc_long),
            "noncomm_positions_short_all": str(nc_short), "comm_positions_long_all": str(c_long), "comm_positions_short_all": str(c_short)}


def tff_row(day, oi=1000, lev_long=100, lev_short=300, am_long=400, am_short=50):
    return {"report_date_as_yyyy_mm_dd": f"{day}T00:00:00.000", "open_interest_all": str(oi), "lev_money_positions_long": str(lev_long),
            "lev_money_positions_short": str(lev_short), "asset_mgr_positions_long": str(am_long), "asset_mgr_positions_short": str(am_short)}


def disagg_row(day, oi=1000, mm_long=250, mm_short=50):
    return {"report_date_as_yyyy_mm_dd": f"{day}T00:00:00.000", "open_interest_all": str(oi), "m_money_positions_long_all": str(mm_long),
            "m_money_positions_short_all": str(mm_short)}


def days(index):
    return pd.date_range(index[0], index[1], freq="D", tz="UTC")


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    """Isolated cache; `_download` serves rows from `fake.rows[(report, code)]` and counts calls."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    state = type("State", (), {"rows": {}, "calls": []})()

    def download(report, code):
        state.calls.append((report, code))
        return state.rows.get((report, code), [])

    monkeypatch.setattr(cot, "_download", download)
    return state


# ---- the lag rule -------------------------------------------------------------------------------------------------------
def test_normal_week_published_friday_usable_monday():
    assert cot.release_date("2024-03-05") == date(2024, 3, 8)                       # Tuesday report, Friday release
    assert cot.available_from(["2024-03-05"])[0] == pd.Timestamp("2024-03-11", tz="UTC")     # the Monday row
    # never before the Monday after the Tuesday
    assert all(cot.available_from([d])[0] >= pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=6) for d in pd.date_range("2023-01-03", "2023-12-26", freq="7D"))


def test_report_is_nan_through_friday_and_first_appears_monday(fake):
    fake.rows[("legacy", "13874A")] = [legacy_row("2024-02-27", nc_long=300, nc_short=100), legacy_row("2024-03-05", nc_long=100, nc_short=300)]
    index = pd.date_range("2024-02-26", "2024-03-12", freq="B", tz="UTC")
    out = cot.positioning(["yahoo:ES=F"], index)["noncomm_net_share"]["yahoo:ES=F"]
    assert out.loc["2024-02-26":"2024-03-01"].isna().all()                          # the first report (Feb 27) is public from Monday Mar 4
    assert out.loc["2024-03-04"] == pytest.approx(0.2)
    assert out.loc["2024-03-05":"2024-03-08"].eq(0.2).all()                         # the Mar 5 report is not seen on Tue-Fri
    assert out.loc["2024-03-11"] == pytest.approx(-0.2)                             # first appears on the Monday row


def test_holiday_in_the_week_delays_release():
    assert cot.release_date("2023-07-04") == date(2023, 7, 10)                       # holiday on the report day: counted (conservative), pushed past the weekend
    assert cot.release_date("2023-06-27") == date(2023, 6, 30)
    assert cot.release_date("2023-11-21") == date(2023, 11, 27)                      # Thanksgiving Thursday: Friday 24th pushed past the weekend
    assert cot.release_date("2024-01-02") >= date(2024, 1, 8)                        # New Year Monday before the report date


def test_shutdown_backlog_waits_and_order_is_kept():
    dates = pd.date_range("2018-12-11", "2019-04-30", freq="7D")                     # Tuesdays
    avail = cot.available_from(dates)
    assert avail.is_monotonic_increasing
    inside = [a for d, a in zip(dates, avail) if date(2018, 12, 22) <= d.date() <= date(2019, 1, 25)]
    assert inside and all(a >= pd.Timestamp("2019-04-25", tz="UTC") for a in inside)
    assert avail[0] == pd.Timestamp("2018-12-17", tz="UTC") or avail[0] < pd.Timestamp("2018-12-22", tz="UTC")     # Dec 11 was public before the shutdown


# ---- features -----------------------------------------------------------------------------------------------------------
def test_shares_and_columns(fake):
    fake.rows[("legacy", "13874A")] = [legacy_row("2024-01-02", oi=2000, nc_long=500, nc_short=300, c_long=1000, c_short=1200)]
    fake.rows[("tff", "13874A")] = [tff_row("2024-01-02", oi=2000, lev_long=100, lev_short=300, am_long=600, am_short=200)]
    index = pd.date_range("2024-01-09", "2024-01-12", freq="B", tz="UTC")
    out = cot.positioning(["yahoo:ES=F"], index)
    assert set(out) == set(cot.FIELDS)
    col = "yahoo:ES=F"
    assert out["open_interest"][col].iloc[0] == 2000
    assert out["noncomm_net_share"][col].iloc[0] == pytest.approx(0.1)
    assert out["comm_net_share"][col].iloc[0] == pytest.approx(-0.1)
    assert out["lev_money_net_share"][col].iloc[0] == pytest.approx(-0.1)
    assert out["asset_mgr_net_share"][col].iloc[0] == pytest.approx(0.2)
    assert out["managed_money_net_share"][col].isna().all()                          # financial futures have no managed-money report
    assert out["noncomm_pct_52w"][col].isna().all()                                  # one report is not a 52-week window


def test_commodity_uses_managed_money(fake):
    fake.rows[("legacy", "088691")] = [legacy_row("2024-01-02")]
    fake.rows[("disagg", "088691")] = [disagg_row("2024-01-02", oi=1000, mm_long=250, mm_short=50)]
    out = cot.positioning(["yahoo:GC=F"], pd.date_range("2024-01-10", periods=3, freq="B", tz="UTC"))
    assert out["managed_money_net_share"]["yahoo:GC=F"].iloc[0] == pytest.approx(0.2)
    assert out["lev_money_net_share"]["yahoo:GC=F"].isna().all()


def test_percentiles_use_only_past_reports():
    dates = pd.date_range("2020-01-07", periods=60, freq="7D", tz="UTC")
    values = pd.Series(np.arange(60, dtype=float), index=dates)
    pct = cot.trailing_percentile(values, 52)
    assert pct.iloc[:51].isna().all()
    assert pct.iloc[51] == 1.0 and pct.iloc[59] == 1.0                                # rising series: always the highest of its window
    changed = values.copy()
    changed.iloc[58:] = -100.0                                                        # a later change must not move an earlier percentile
    assert cot.trailing_percentile(changed, 52).iloc[:58].equals(pct.iloc[:58])
    dropping = pd.Series(np.arange(60, 0, -1, dtype=float), index=dates)
    assert cot.trailing_percentile(dropping, 52).iloc[51] == pytest.approx(1 / 52)


def test_percentile_column_lags_with_its_report(fake):
    tuesdays = pd.date_range("2022-01-04", periods=60, freq="7D")
    fake.rows[("legacy", "13874A")] = [legacy_row(d.date(), nc_long=100 + i, nc_short=100) for i, d in enumerate(tuesdays)]
    last = tuesdays[-1]
    index = pd.date_range(last - pd.Timedelta(days=2), last + pd.Timedelta(days=10), freq="D", tz="UTC")
    pct = cot.positioning(["yahoo:ES=F"], index)["noncomm_pct_52w"]["yahoo:ES=F"]
    friday, monday = (last + pd.Timedelta(days=3)).tz_localize("UTC"), (last + pd.Timedelta(days=10)).tz_localize("UTC")
    assert pct.loc[friday] == 1.0 and pct.loc[monday] == 1.0                          # rising series: top of its window either way
    fake.rows[("legacy", "13874A")][-1] = legacy_row(last.date(), nc_long=0, nc_short=100)   # the last report is the lowest of the window
    cot.positioning(["yahoo:ES=F"], index, refresh=True)
    pct = cot.positioning(["yahoo:ES=F"], index)["noncomm_pct_52w"]["yahoo:ES=F"]
    assert pct.loc[friday] == 1.0                                                     # Friday still shows the previous report (top of its window)
    assert pct.loc[monday] == pytest.approx(1 / 52)


def test_unmapped_instrument_is_nan_and_makes_no_request(fake):
    out = cot.positioning(["yahoo:AAPL", "yahoo:BTC-USD"], pd.date_range("2024-01-02", periods=4, freq="B", tz="UTC"))
    assert fake.calls == []
    for field in cot.FIELDS:
        assert list(out[field].columns) == ["yahoo:AAPL", "yahoo:BTC-USD"] and out[field].isna().all().all()


def test_inverted_fx_pairs_flip_the_sign_but_not_open_interest(fake):
    fake.rows[("legacy", "097741")] = [legacy_row("2024-01-02", oi=1000, nc_long=300, nc_short=100, c_long=100, c_short=300)]
    fake.rows[("tff", "097741")] = [tff_row("2024-01-02", oi=1000, lev_long=100, lev_short=300, am_long=500, am_short=100)]
    fake.rows[("legacy", "099741")] = list(fake.rows[("legacy", "097741")])
    fake.rows[("tff", "099741")] = list(fake.rows[("tff", "097741")])
    out = cot.positioning(["yahoo:JPY=X", "yahoo:EURUSD=X"], pd.date_range("2024-01-10", periods=2, freq="B", tz="UTC"))
    for field, expected in {"noncomm_net_share": 0.2, "comm_net_share": -0.2, "lev_money_net_share": -0.2, "asset_mgr_net_share": 0.4}.items():
        assert out[field]["yahoo:EURUSD=X"].iloc[0] == pytest.approx(expected)
        assert out[field]["yahoo:JPY=X"].iloc[0] == pytest.approx(-expected)         # long yen futures = short USDJPY
    assert out["open_interest"]["yahoo:JPY=X"].iloc[0] == 1000
    assert {i: cot.CONTRACTS[i][1] for i in cot.CONTRACTS if cot.CONTRACTS[i][1] == -1} == {"yahoo:JPY=X": -1, "yahoo:CAD=X": -1, "yahoo:CHF=X": -1}


def test_all_fifteen_instruments_are_mapped_with_unique_codes():
    assert len(cot.CONTRACTS) == 15
    assert len({code for code, _, _ in cot.CONTRACTS.values()}) == 15
    assert {s for _, _, s in cot.CONTRACTS.values()} == {"tff", "disagg"}


def test_second_call_makes_no_request(fake):
    fake.rows[("legacy", "13874A")] = [legacy_row("2024-01-02")]
    fake.rows[("tff", "13874A")] = [tff_row("2024-01-02")]
    index = pd.date_range("2024-01-10", periods=3, freq="B", tz="UTC")
    first = cot.positioning(["yahoo:ES=F"], index)
    assert len(fake.calls) == 2
    second = cot.positioning(["yahoo:ES=F"], index)
    assert len(fake.calls) == 2
    pd.testing.assert_frame_equal(first["noncomm_net_share"], second["noncomm_net_share"])


def test_parse_rows_drops_duplicates_and_bad_numbers():
    rows = [legacy_row("2024-01-09"), legacy_row("2024-01-02"), legacy_row("2024-01-09", oi=5)]
    rows[0]["comm_positions_long_all"] = "."
    frame = cot.parse_rows("legacy", rows)
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-09"] and frame["oi"].iloc[-1] == 5
    assert cot.parse_rows("tff", []).empty


# ---- live (real CFTC API) -----------------------------------------------------------------------------------------------
@pytest.mark.live
def test_live_es_report_of_2020_03_03(monkeypatch, tmp_path):
    """Published legacy futures-only report for E-MINI S&P 500 dated 2020-03-03: OI 3,065,867, non-commercial 418,869 long / 413,663 short."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    frame = cot.load_report("legacy", "13874A")
    row = frame.loc["2020-03-03"]
    assert (row.oi, row.nc_long, row.nc_short) == (3065867, 418869, 413663)
    assert frame.index[0] <= pd.Timestamp("1998-01-01", tz="UTC") and frame.index.is_monotonic_increasing and frame.index.is_unique
    index = pd.date_range("2020-03-02", "2020-03-12", freq="B", tz="UTC")
    share = cot.positioning(["yahoo:ES=F"], index)["noncomm_net_share"]["yahoo:ES=F"]
    assert share.loc["2020-03-06"] != pytest.approx((418869 - 413663) / 3065867)        # Friday: not usable yet
    assert share.loc["2020-03-09"] == pytest.approx((418869 - 413663) / 3065867)        # Monday: first row


@pytest.mark.live
def test_live_inverted_pair_and_commodity_names(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    index = pd.date_range("2024-06-03", "2024-06-14", freq="B", tz="UTC")
    out = cot.positioning(["yahoo:JPY=X", "yahoo:GC=F"], index)
    jpy = cot.load_report("legacy", "097741").loc["2024-06-04"]
    assert out["noncomm_net_share"]["yahoo:JPY=X"].loc["2024-06-10"] == pytest.approx(-(jpy.nc_long - jpy.nc_short) / jpy.oi)
    gold = cot.load_report("disagg", "088691").loc["2024-06-04"]
    assert out["managed_money_net_share"]["yahoo:GC=F"].loc["2024-06-10"] == pytest.approx((gold.mm_long - gold.mm_short) / gold.oi)
    assert out["managed_money_net_share"]["yahoo:GC=F"].loc["2024-06-07"] != pytest.approx((gold.mm_long - gold.mm_short) / gold.oi)
