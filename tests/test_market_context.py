"""Cboe VVIX/SKEW/VIX9D/put-call and Treasury auction series: parsing, one-day lag, staleness. Offline tests use small hand-made payloads
shaped like the real files; the live tests read the real ones."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mqlab.sources import market_context as mc

VVIX_CSV = "DATE,VVIX\n01/02/2025,90.5\n01/03/2025,95.25\n01/06/2025,\n01/07/2025,100.0\n"
VIX9D_CSV = "DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2025,16.0,17.0,15.0,16.5\n01/03/2025,17.0,19.0,16.0,18.5\n"
PC_CSV = ("Cboe Volume and Put/Call Ratio data is compiled for the convenience of site visitors.,,,,\n, PRODUCT: EQUITY,,EXCHANGE: Cboe,\n"
          "DATE,CALL,PUT,TOTAL,P/C Ratio\n11/1/2006,976510,623929,1600439,0.64\n10/04/2019, 916877, 598296, 1515173, 0.65\n")


def auctions(rows):
    keys = ("auction_date", "security_type", "original_security_term", "bid_to_cover_ratio", "inflation_index_security", "floating_rate")
    return {"data": [dict(zip(keys, r)) for r in rows], "meta": {"total-pages": 1}}


AUCTION_ROWS = [("2025-01-08", "Note", "10-Year", "2.60", "No", "No"), ("2025-01-09", "Bond", "30-Year", "2.40", "No", "No"),
                ("2025-01-23", "Note", "10-Year", "2.50", "Yes", "No"),            # TIPS: dropped
                ("2025-02-12", "Note", "10-Year", "null", "No", "No"),             # announced, no result yet
                ("2025-02-11", "Note", "3-Year", "2.7", "No", "No"), ("2025-02-12", "Note", "2-Year", "2.9", "No", "Yes")]   # FRN: dropped


class FakeHttp:
    def __init__(self, texts=None, auction_payload=None):
        self.texts, self.payload, self.calls = texts or {}, auction_payload, []

    def get_text(self, url, **kw):
        self.calls.append(url)
        return next(v for k, v in self.texts.items() if k in url)

    def get_json(self, url, **kw):
        self.calls.append(url)
        return self.payload


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    fake = FakeHttp({"VVIX": VVIX_CSV, "SKEW": VVIX_CSV.replace("VVIX", "SKEW"), "VIX9D": VIX9D_CSV, "equitypc": PC_CSV}, auctions(AUCTION_ROWS))
    monkeypatch.setattr(mc, "http", fake)
    return fake


def utc(*stamps):
    return pd.DatetimeIndex([pd.Timestamp(s, tz="UTC") for s in stamps])


def test_parsers_read_the_real_file_shapes():
    s = mc.parse_cboe_index(VVIX_CSV, "vvix")
    assert s.index.tolist() == pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-07"]).tolist() and s.tolist() == [90.5, 95.25, 100.0]   # blank row dropped
    assert mc.parse_cboe_index(VIX9D_CSV, "vix9d", "CLOSE").tolist() == [16.5, 18.5]
    pc = mc.parse_cboe_put_call(PC_CSV)
    assert pc.index[-1] == pd.Timestamp("2019-10-04") and pc.iloc[-1] == 0.65 and len(pc) == 2


def test_auction_parser_drops_tips_frns_and_keeps_pending_auctions_without_a_ratio():
    t = mc.parse_auctions(auctions(AUCTION_ROWS))
    assert sorted(t["term"]) == ["10-Year", "10-Year", "3-Year", "30-Year"]
    pending = t[t["auction_date"] == "2025-02-12"].iloc[0]
    assert pending["term"] == "10-Year" and np.isnan(pending["bid_to_cover"])


def test_a_value_is_usable_only_from_the_day_after():
    s = pd.Series([90.5, 95.25], index=pd.to_datetime(["2025-01-02", "2025-01-03"]), name="vvix")
    index = utc("2025-01-02 00:00", "2025-01-02 23:59", "2025-01-03 00:00", "2025-01-03 12:00", "2025-01-04 00:00", "2025-01-04 03:00")
    got = mc.lag_to_index(s, index, carry_days=7)
    assert np.isnan(got.iloc[0]) and np.isnan(got.iloc[1])                          # the 2nd's close is not known during the 2nd
    assert got.iloc[2:4].tolist() == [90.5, 90.5]                                   # known from 00:00 UTC on the 3rd
    assert got.iloc[4:].tolist() == [95.25, 95.25]


def test_carry_is_bounded_so_a_gap_is_not_filled_for_ever():
    s = pd.Series([1.0], index=pd.to_datetime(["2025-01-02"]), name="x")
    got = mc.lag_to_index(s, utc("2025-01-03", "2025-01-10", "2025-01-11"), carry_days=7)
    assert got.iloc[0] == 1.0 and got.iloc[1] == 1.0 and np.isnan(got.iloc[2])


def test_frame_is_lagged_and_fetches_once_then_uses_the_cache(offline):
    index = utc("2025-01-03", "2025-01-04", "2025-01-08")
    f = mc.frame(index, names=("vvix", "vix9d"))
    assert f["vvix"].tolist() == [90.5, 95.25, 100.0]                               # the 7th's 100.0 is usable on the 8th
    assert f["vix9d"].iloc[0] == 16.5 and f.attrs["missing"] == []
    n = len(offline.calls)
    mc.frame(index, names=("vvix", "vix9d"))
    assert len(offline.calls) == n                                                  # second call served from data/cache


def test_bid_to_cover_is_known_from_the_day_after_the_auction(offline):
    f = mc.frame(utc("2025-01-08", "2025-01-09", "2025-01-10"), names=("bid_to_cover_10y", "bid_to_cover_30y"))
    assert np.isnan(f["bid_to_cover_10y"].iloc[0]) and f["bid_to_cover_10y"].iloc[1] == 2.6        # auction on the 8th
    assert np.isnan(f["bid_to_cover_30y"].iloc[1]) and f["bid_to_cover_30y"].iloc[2] == 2.4        # auction on the 9th
    # the pending 2025-02-12 10-year has no ratio and the TIPS is not counted, so the series ends on the 8th
    assert mc.bid_to_cover_10y(as_of=date(2025, 2, 1)).tolist() == [2.6]


def test_a_stale_series_is_refused_not_extended(offline):
    with pytest.raises(mc.StaleSeriesError) as err:
        mc.equity_put_call(as_of=date(2026, 12, 9))                                  # the real file stops on 2019-10-04
    assert err.value.last == date(2019, 10, 4)
    with pytest.raises(mc.StaleSeriesError):
        mc.vvix(as_of=date(2025, 3, 1))                                              # ends 2025-01-07: 53 days older than the week allowed
    assert mc.vvix(as_of=date(2025, 1, 10)).iloc[-1] == 100.0                        # three days on is fine


def test_frame_drops_a_stale_series_and_names_it(offline):
    f = mc.frame(utc("2025-03-01", "2025-03-02"), names=("vvix", "vix9d"))
    assert list(f.columns) == [] and len(f.attrs["missing"]) == 2 and "StaleSeriesError" in f.attrs["missing"][0]
    past = mc.frame(utc("2025-01-06", "2025-01-08"), names=("vvix",))                # a backtest ending in the past is not refused
    assert past["vvix"].tolist() == [95.25, 100.0] and past.attrs["missing"] == []


def test_as_of_in_the_past_never_shows_later_values(offline):
    assert mc.vvix(as_of=date(2025, 1, 3)).index[-1] == pd.Timestamp("2025-01-03")


def test_auction_flags_by_term_use_the_new_york_date(offline):
    # 13:00 New York on 2025-01-08 is 18:00 UTC; the next 00:00-04:59 UTC bars still belong to the 8th in New York.
    index = utc("2025-01-08 04:00", "2025-01-08 18:00", "2025-01-09 03:00", "2025-01-09 18:00")
    f = mc.auction_flags(index)
    assert f["auction_10y_day"].tolist() == [0.0, 1.0, 1.0, 0.0] and f["auction_30y_day"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert list(f.columns) == ["auction_2y_day", "auction_3y_day", "auction_5y_day", "auction_7y_day", "auction_10y_day", "auction_20y_day", "auction_30y_day"]
    daily = mc.auction_flags(utc("2025-02-11", "2025-02-12", "2025-02-13"))
    assert daily["auction_3y_day"].iloc[0] == 1.0 and daily["auction_10y_day"].iloc[1] == 1.0     # the announced 10-year counts as an auction day
    assert daily["auction_10y_day"].iloc[2:].isna().all()                            # past the last auction in the data: unknown, not 0.0


@pytest.mark.live
def test_live_cboe_files_are_current_and_plausible():
    today = pd.Timestamp.now(tz="UTC").date()
    for fn, first, low, high in ((mc.vvix, date(2006, 3, 6), 10, 250), (mc.skew, date(1990, 1, 2), 90, 200), (mc.vix9d, date(2011, 1, 4), 5, 120)):
        s = fn(refresh=True)
        assert s.index[0].date() == first and (today - s.index[-1].date()).days <= 7 and s.between(low, high).all() and s.index.is_monotonic_increasing
    with pytest.raises(mc.StaleSeriesError):
        mc.equity_put_call(refresh=True)                                             # still ends 2019-10-04


@pytest.mark.live
def test_live_treasury_auctions_are_plausible():
    table = mc._auction_table(refresh=True)
    ten = table[(table["term"] == "10-Year") & table["bid_to_cover"].notna()]
    assert ten["auction_date"].min() <= pd.Timestamp("2000-01-01") and ten["bid_to_cover"].between(1.2, 5).all()
    assert 2.4 < ten[ten["auction_date"].dt.year == 2019]["bid_to_cover"].mean() < 2.8
    last = ten["auction_date"].max().date()
    assert mc.bid_to_cover_10y(as_of=last).index[-1].date() == last                  # fresh as of its own last date
    if (pd.Timestamp.now(tz="UTC").date() - last).days > 45:
        with pytest.raises(mc.StaleSeriesError):
            mc.bid_to_cover_10y()
