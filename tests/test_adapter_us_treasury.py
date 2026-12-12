"""US Treasury securities and yield curves against the real sources and facts of public record. Nothing is mocked.

A first run makes about 30 requests (19 dates for `verify`, which bypasses the adapter's day cache and refills it, a
few single dates, four curve years and the auction records); later runs repeat only the `verify` requests.
"""
import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.us_treasury import AUCTIONS_URL, accrued_interest, coupon_period, modified_duration, price_from_yield, yield_from_price
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights
from mqlab.http import Http
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

TEN_YEAR = "912828Z94"       # 1.500 % note due 2030-02-15, issued 2020-02-18: the on-the-run 10-year during the March 2020 rally
TWO_YEAR = "912828YC8"       # 1.500 % note due 2021-08-31: pays a coupon on 29 February 2020
WINDOW = ("2020-02-18", "2020-03-14")


@pytest.fixture(scope="module")
def ust():
    return adapters.get("us_treasury")


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_real_prices_and_curves_with_the_day_cache_bypassed(ust):
    before = ust.requests_made
    result = ust.verify()
    assert result.ok, result.to_dict()
    note, par, real = result.checks
    assert note["rows"] == 19 and note["first_ts"].startswith("2020-02-18") and note["last_ts"].startswith("2020-03-13")
    assert ust.requests_made - before == 19                    # one real FedInvest request per date: nothing came from the adapter's own cache
    assert par["rows"] == 251 and par["first_ts"].startswith("2020-01-02") and par["last_ts"].startswith("2020-12-31")
    assert real["rows"] == 249 and real["first_ts"].startswith("2022-01-03") and real["last_ts"].startswith("2022-12-30")


def test_bars_are_canonical_complete_and_claim_no_more_than_the_source_gives(ust):
    bars = ust.history(TEN_YEAR, "bars", *WINDOW)
    assert_canonical_bars(bars, min_rows=19)
    assert list(bars.index) == list(pd.bdate_range("2020-02-18", "2020-03-13", tz="UTC"))     # every weekday: no holiday falls in the window
    assert (bars[["open", "high", "low"]].sub(bars["close"], axis=0) == 0).all().all() and bars["eod_only"].all() and not bars["redemption"].any()
    assert (bars["volume"] == 0).all()                                                         # none is published, none is invented
    row = bars.loc[day("2020-03-09")]
    assert row["close"] == 109.25 and row["buy"] == 109.296875 and row["sell"] == 109.28125   # 109-08, 109-09+, 109-09
    assert ((bars["close"] * 64) % 1 == 0).all()                                               # quoted in 32nds and halves
    assert (bars["buy"] >= bars["sell"]).all()
    assert ((bars["close"] > bars["buy"]) | (bars["close"] < bars["sell"])).any()             # buy/sell are fixed earlier in the day: not a high/low


def test_par_and_real_curves_match_public_record(ust):
    year = ust.history("PAR_CURVE", "curve", "2020-01-01", "2021-01-01")
    assert list(year.columns) == ["1M", "2M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    assert len(year) == 251 and year.index[0] == day("2020-01-02") and str(year.index.tz) == "UTC"
    assert year.loc[day("2020-03-09"), "10Y"] == 0.54 and year.loc[day("2020-03-09"), "30Y"] == 0.99    # the day the whole curve first closed below 1 %
    assert year["10Y"].min() == 0.52 and year["10Y"].idxmin() == day("2020-08-04")                      # the record low close of the 10-year
    two_years = ust.history("PAR_CURVE", "curve", "2022-01-01", "2024-01-01")
    slope = two_years["10Y"] - two_years["2Y"]
    assert slope.loc[day("2022-01-03")] == pytest.approx(0.85)
    assert slope[slope < 0].index[0] == day("2022-04-01")                                               # the first, brief 2s10s inversion of the cycle
    assert (slope[slope.index >= day("2022-07-06")] < 0).all()                                          # inverted on every day from July 2022 through 2023
    assert two_years.loc[day("2023-03-08"), "2Y"] == 5.05 and slope.loc[day("2023-03-08")] == pytest.approx(-1.07)
    assert slope.min() == pytest.approx(-1.08) and slope.idxmin() == day("2023-07-03")                  # the deepest inversion since 1981
    assert "4M" in two_years.columns and two_years["4M"].isna().any()       # the 4-month point starts in October 2022: earlier rows stay empty, not filled
    real = ust.history("REAL_CURVE", "curve", "2022-01-01", "2023-01-01")
    assert list(real.columns) == ["5Y", "7Y", "10Y", "20Y", "30Y"] and real.loc[day("2022-01-03"), "10Y"] == -0.97 and real.attrs["allow_nonpositive"]
    tenor = ust.history("PAR_10Y", "bars", "2020-01-01", "2021-01-01")
    assert len(tenor) == 251 and tenor.loc[day("2020-03-09"), "close"] == 0.54 and not ust.instrument("PAR_10Y").tradable


def test_price_moves_against_yield_and_the_notes_own_yield_matches_the_par_curve(ust):
    bars = ust.history(TEN_YEAR, "bars", *WINDOW)
    par = ust.history("PAR_CURVE", "curve", "2020-01-01", "2021-01-01")["10Y"].reindex(bars.index)
    assert par.notna().all() and par.iloc[0] == 1.55 and par.loc[day("2020-03-09")] == 0.54            # a 101 bp fall in three weeks
    assert bars["close"].iloc[0] == 99.53125 and bars.loc[day("2020-03-09"), "close"] == 109.25        # ... and a 9.7-point rise in price
    assert np.corrcoef(bars["close"].diff().dropna(), par.diff().dropna())[0, 1] < -0.99
    # Independent check: the yield computed from coupon, maturity and FedInvest's clean price is the official 10-year par yield.
    implied = pd.Series([yield_from_price(p, 1.5, "2030-02-15", t) for t, p in bars["close"].items()], index=bars.index)
    assert (implied - par).abs().max() < 0.02          # par yields are published to 0.01; the largest gap observed is 0.006
    # First-order duration: the total return to 9 March is -D x dy, plus a little convexity (a rally helps the holder).
    actual = bars.loc[day("2020-03-09"), "close_tr"] / bars["close_tr"].iloc[0] - 1.0
    duration = modified_duration(99.53125, 1.5, "2030-02-15", "2020-02-18")
    assert 9.0 < duration < 9.5
    assert 0.0 < actual - duration * 1.01 / 100.0 < 0.008 and actual == pytest.approx(0.0985, abs=0.001)


def test_every_note_and_bond_is_priced_near_the_curve_at_its_maturity(ust):
    """Cross-section on a calm day: each nominal coupon security's own yield against the par curve interpolated to its maturity."""
    table = ust.prices("2020-02-18")
    curve = ust.history("PAR_CURVE", "curve", "2020-01-01", "2021-01-01").loc[day("2020-02-18")]
    notes = table[table["security_type"].isin(["NOTE", "BOND"]) & table["eod"].notna()]
    years = (notes["maturity"] - pd.Timestamp("2020-02-18")).dt.days / 365.25
    notes, years = notes[years > 1.0], years[years > 1.0]
    implied = np.array([yield_from_price(r.eod, r.rate, r.maturity, "2020-02-18") for r in notes.itertuples()])
    on_curve = np.interp(years, [1, 2, 3, 5, 7, 10, 20, 30], curve[["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]].to_numpy(float))
    gap = np.abs(implied - on_curve)
    assert len(notes) > 250 and np.median(gap) < 0.03 and gap.max() < 0.15, (np.median(gap), gap.max())


def test_a_high_coupon_bond_is_pulled_to_par_and_a_maturing_note_redeems_at_100(ust):
    dates = ["2019-05-15", "2019-11-15", "2020-02-18", "2020-03-13", "2020-05-14"]          # the last year of the 8.750 % bond due 2020-05-15
    premium = [float(ust.prices(d).set_index("cusip").loc["912810EF1", "eod"]) - 100.0 for d in dates]
    assert premium[0] == pytest.approx(6.3125) and all(a > b for a, b in zip(premium, premium[1:])) and 0.0 <= premium[-1] < 0.05
    note = ust.history("912828W63", "bars", "2020-02-18", "2020-03-18")                    # 1.625 % note due Sunday 2020-03-15
    assert_canonical_bars(note, min_rows=20)
    last_price, redemption = note.iloc[-2], note.iloc[-1]
    assert note.index[-2] == day("2020-03-13") and abs(last_price["close"] - 100.0) < 0.02 and bool(last_price["eod_only"])
    assert note.index[-1] == day("2020-03-16") and redemption["close"] == 100.0 and bool(redemption["redemption"]) and not redemption["eod_only"]
    assert redemption["coupon_paid"] == 0.8125 and redemption["accrued"] == 0.0 and note["redemption"].sum() == 1
    assert redemption["total_return"] == pytest.approx(100.8125 / (100.0 + 0.8125 * 180 / 182) - 1.0)   # two more days of interest; 15 Sep to 15 Mar is 182 days


def test_accrued_interest_matches_treasurys_auction_records_and_coupons_are_booked(ust):
    records = Http(min_interval_s=1.0).get_json(AUCTIONS_URL, params={"filter": f"cusip:eq:{TEN_YEAR}", "fields": "issue_date,accrued_int_per1000,int_rate,maturity_date"})["data"]
    assert [r["issue_date"] for r in records] == ["2020-02-18", "2020-03-16", "2020-04-15"]              # the original issue and two reopenings
    for record in records:                                                                              # what buyers at each auction actually paid
        ours = accrued_interest(float(record["int_rate"]), record["maturity_date"], record["issue_date"]) * 10.0
        assert ours == pytest.approx(float(record["accrued_int_per1000"]), abs=6e-6)                    # published to five decimals
    assert accrued_interest(1.5, "2030-02-15", "2020-02-18") == pytest.approx(0.75 * 3 / 182)           # 15 Feb to 15 Aug 2020 is 182 days
    assert coupon_period("2021-08-31", "2020-02-28")[:2] == (pd.Timestamp("2019-08-31"), pd.Timestamp("2020-02-29"))   # month-end schedule, leap year
    assert price_from_yield(1.5, 1.5, "2030-02-15", "2020-02-15") == pytest.approx(100.0)               # at par on a coupon date when yield = coupon
    assert yield_from_price(price_from_yield(0.54, 1.5, "2030-02-15", "2020-03-09"), 1.5, "2030-02-15", "2020-03-09") == pytest.approx(0.54)
    bars = ust.history(TWO_YEAR, "bars", *WINDOW)
    before, after = bars.loc[day("2020-02-28")], bars.loc[day("2020-03-02")]                            # the coupon date, Saturday 29 February, lies between
    assert before["accrued"] == pytest.approx(0.75 * 181 / 182) and after["accrued"] == pytest.approx(0.75 * 2 / 184)
    assert after["coupon_paid"] == 0.75 and bars["coupon_paid"].sum() == 0.75
    assert after["total_return"] == pytest.approx((after["close"] + 0.75 * 2 / 184 + 0.75) / (before["close"] + 0.75 * 181 / 182) - 1.0)
    assert after["close"] / before["close"] - 1.0 == pytest.approx(after["total_return"], abs=2e-4)     # the clean price does not drop on a coupon date
    assert bars["close_tr"].iloc[-1] / bars["close_tr"].iloc[0] == pytest.approx(float(np.prod(1.0 + bars["total_return"].iloc[1:])))


def test_instruments_point_in_time_selection_and_cost_model(ust):
    note = ust.instrument(TEN_YEAR)
    assert note.market_type is MarketType.BOND and note.tradable and note.settlement == "physical" and note.expiry == "2030-02-15"
    assert note.meta["security_type"] == "NOTE" and note.meta["coupon_rate"] == 1.5 and note.meta["issue_date"] == "2020-02-18"
    assert note.meta["original_term"] == "10-Year" and note.meta["reopenings"] == 2 and note.meta["dated_date"] == "2020-02-15"
    par = ust.instrument("PAR_10Y")
    assert par.market_type is MarketType.RATE and not par.tradable and par.settlement == "none"
    with pytest.raises(KeyError):
        ust.instrument("NOT-A-CUSIP")
    listed = [i for i in ust.list_instruments(date="2020-03-09") if i.tradable]
    kinds = pd.Series([i.meta["security_type"] for i in listed]).value_counts().to_dict()
    assert kinds == {"NOTE": 237, "BOND": 75, "TIPS": 45, "BILL": 41, "FRN": 8}
    assert all(pd.Timestamp(i.expiry) > pd.Timestamp("2020-03-09") and i.meta["issue_date"] <= "2020-03-09" for i in listed)   # outstanding on that date
    assert ust.on_the_run("2020-03-09", "10-Year") == TEN_YEAR and ust.nearest_to_tenor("2020-03-09", 10) == TEN_YEAR
    assert ust.on_the_run("2020-02-14", "10-Year") == "912828YS3"       # auctioned on the 12th but not issued until the 18th: the November note is still it
    assert ust.on_the_run("2020-03-09", "2-Year") == "912828ZA1" and ust.instrument("912828ZA1").expiry == "2022-02-28"
    tight, default = ust.cost_model(note, on_the_run=True), ust.cost_model(note)
    assert tight.fee(100.0, 1_000) == 5.0                               # USD 100,000 face: the broker's published minimum
    assert tight.fee(100.0, 10_000) == pytest.approx(20.0) and tight.fee(100.0, 20_000) == pytest.approx(21.0)   # the two worked examples on the fee page
    quote = ust.prices("2020-03-09").set_index("cusip").loc[TEN_YEAR]
    assert tight.half_spread_abs == 1 / 128 and quote["buy"] - quote["sell"] == 1 / 64        # the assumed spread equals FedInvest's own buy/sell gap
    assert default.half_spread_abs == 3 / 128 and default.borrow_bps_annual == 0.0 and "NOT modelled" in default.notes and len(default.sources) == 3
    assert ust.cost_model(par).fee(1.0, 1.0) == 0.0 and ust.limitations[MarketType.BOND] and ust.limitations[MarketType.RATE]


def test_backtests_on_real_prices_charge_costs_and_earn_the_coupon(ust, lab):
    ids = [f"us_treasury:{TEN_YEAR}", f"us_treasury:{TWO_YEAR}"]
    held = lab.backtest("buy_and_hold", ids, *WINDOW)                    # through Lab: clean closes, the adapter's default cost model
    assert held.n_trades == 2 and held.costs["spread_slippage_impact"] > 0
    assert held.costs["fees"] == pytest.approx(20.0, abs=0.2)           # 0.002 % of about USD 1,000,000 of face bought (prices are near 100)
    assert held.metrics["n_periods"] == 18 and held.metrics["total_return"] > 0.02
    total = lab.panel(ids, *WINDOW, "1d", "close_tr")                    # coupons and accrued interest included
    weights = pd.DataFrame(np.nan, index=total.index, columns=ids)
    weights.iloc[0] = [0.0, 1.0]                                         # all in the 2-year note, bought at the second close and held
    models = {i: ust.cost_model(ust.instrument(i.split(":")[1])) for i in ids}
    net, free = run_weights(total, weights, models, periods_per_year=250.0), run_weights(total, weights, ZERO, periods_per_year=250.0)
    assert net.costs["fees"] == pytest.approx(20.0, abs=0.2) and net.costs["spread_slippage_impact"] == pytest.approx(1e6 * (3 / 256) / total.iloc[1, 1], rel=0.01)
    assert free.equity.iloc[-1] - net.equity.iloc[-1] > 100.0            # commission plus half of an off-the-run 3/128 spread on USD 1,000,000
    bars = ust.history(TWO_YEAR, "bars", *WINDOW)
    with_coupon = bars["close_tr"].iloc[-1] / bars["close_tr"].iloc[1] - 1.0
    assert free.equity.iloc[-1] / 1_000_000.0 - 1.0 == pytest.approx(with_coupon)
    assert with_coupon > bars["close"].iloc[-1] / bars["close"].iloc[1] - 1.0 + 0.0005        # price return alone misses about 6 bp of interest
