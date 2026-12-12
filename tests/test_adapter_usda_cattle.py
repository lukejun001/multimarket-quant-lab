"""USDA 5-Area negotiated cash cattle against real history. Nothing here is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("usda_cattle")


@pytest.fixture(scope="module")
def steers(adapter):
    return adapter.history("STEER_LIVE_FOB", "bars", "2012-01-01", "2026-11-01", "1d")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    live, dressed = result.checks
    assert 190 <= live["rows"] <= 260 and live["first_ts"].startswith("2023-01-0") and live["last_ts"].startswith("2023-12-2")
    assert 150 <= dressed["rows"] <= 260 and dressed["first_ts"].startswith("2014-01-0") and dressed["last_ts"].startswith("2014-12")


def test_bars_are_canonical_with_real_ranges_and_head_counts(adapter, steers):
    assert_canonical_bars(steers, min_rows=2900)
    assert steers.index[0] >= pd.Timestamp("2012-01-01", tz="UTC") and steers.index[-1] < pd.Timestamp("2026-11-01", tz="UTC")
    assert (steers.index.day_of_week <= 5).all() and (steers.index.day_of_week < 5).mean() > 0.99        # report days: business days
    assert (steers["open"] == steers["close"]).all()                                                 # one weighted average per report
    ranged = steers["high"] > steers["low"]                # measured: 79 % of priced reports show a range; the rest are thin single-price days
    assert 0.7 < ranged.mean() < 0.9 and steers.loc[~ranged, "head_count"].median() < 0.2 * steers.loc[ranged, "head_count"].median()
    assert (steers["head_count"] > 0).all() and (steers["head_count"] % 1 == 0).all() and steers["head_count"].median() > 1000
    assert steers["avg_weight_lb"].between(1100, 1900).all()                                         # live fed steers
    assert ((steers["volume"] - steers["head_count"] * steers["avg_weight_lb"] / 100).abs() < 1e-6).all()   # cwt
    # Completeness suited to the market: reports exist every business day, but thin days publish no price. Priced reports
    # are never more than a week apart, with ONE exception that is itself a known fact: USDA Market News went dark during
    # the federal government shutdown of 1-16 October 2013, so the series jumps from 30 September to 17 October 2013.
    steps = steers.index.to_series().diff().dropna()
    assert steps.idxmax() == pd.Timestamp("2013-10-17", tz="UTC") and steps.max() == pd.Timedelta("17D")
    assert steps.drop(steps.idxmax()).max() <= pd.Timedelta("7D")
    per_year = steers.groupby(steers.index.year).size().loc[2012:2025]
    assert per_year.min() >= 160 and per_year.max() <= 262 and 190 <= per_year.mean() <= 215, per_year.to_dict()


def test_rows_equal_the_published_report_lines(adapter):
    """Independent of our filtering: pull the whole unfiltered Detail section for one week and find our rows in it."""
    raw = http.get_json("https://mpr.datamart.ams.usda.gov/services/v1.1/reports/2466/Detail", params={"q": "report_date=06/02/2025:06/06/2025"})["results"]
    lines = {r["report_date"]: r for r in raw if (r["class_description"], r["selling_basis_description"], r["grade_description"]) == ("STEER", "LIVE FOB", "Total all grades")
             and r["weighted_avg_price"]}
    ours = adapter.history("STEER_LIVE_FOB", "bars", "2025-06-02", "2025-06-07", "1d")
    assert len(ours) == len(lines) >= 3
    for ts, row in ours.iterrows():
        line = lines[ts.strftime("%m/%d/%Y")]
        assert row["close"] == float(line["weighted_avg_price"]) and row["low"] == float(line["price_range_low"]) and row["high"] == float(line["price_range_high"])
        assert row["head_count"] == float(line["head_count"].replace(",", ""))


def test_cash_agrees_with_live_cattle_futures_within_a_basis_band(steers):
    """CME Live Cattle futures deliver these same animals, so cash and the front month must sit close together:
    typically within 2 %, almost always within 10 %, with the well-known exception of the spring-2020 plant closures."""
    future = adapters.get("yahoo").history("LE=F", "bars", "2012-01-01", "2026-11-01", "1d")["close"]
    joined = pd.concat([steers["close"], future.shift(1)], axis=1, keys=["cash", "future"], sort=True).dropna()
    assert len(joined) > 2800
    relative = joined["cash"] / joined["future"] - 1
    assert relative.abs().median() < 0.03 and (relative.abs() < 0.10).mean() > 0.97 and relative.abs().max() < 0.30, relative.describe()
    assert joined["cash"].corr(joined["future"]) > 0.99
    assert relative.abs().idxmax().year == 2020            # the widest gap on record is the COVID packing-plant disruption


def test_known_record_highs_appear(steers, adapter):
    """Fed cattle set a then-record near 172 USD/cwt in late November 2014, and broke it decisively in 2023-2025."""
    close = steers["close"]
    peak_2014 = close.loc["2014"]
    assert 168 < peak_2014.max() < 175 and peak_2014.idxmax().month == 11
    assert close.loc[:"2022"].max() == peak_2014.max()                # nothing before 2023 beat the 2014 high
    assert close.loc["2025"].max() > 225 and close.loc["2025"].max() > close.loc[:"2024"].max()
    assert close.loc["2020-04":"2020-07"].min() < 100                  # the 2020 collapse
    dressed = adapter.history("STEER_DRESSED_DEL", "bars", "2024-01-01", "2025-01-01", "1d")["close"]
    ratio = (dressed / close).dropna()                                 # carcass price = live price / dressing percentage (~63 %)
    assert len(ratio) > 100 and ratio.between(1.5, 1.7).all()


def test_instrument_metadata_and_cost_model_are_real(adapter):
    inst = adapter.instrument("STEER_LIVE_FOB")
    assert inst.market_type.value == "commodity" and inst.quote == "USD" and inst.base == "cwt" and not inst.tradable and inst.settlement == "physical"
    assert inst.meta["class_description"] == "STEER" and inst.meta["selling_basis_description"] == "LIVE FOB" and "cwt" in inst.meta["unit"]
    assert [i.symbol for i in adapter.list_instruments()] == ["STEER_LIVE_FOB", "STEER_DRESSED_DEL", "HEIFER_LIVE_FOB", "HEIFER_DRESSED_DEL"]
    assert len(adapter.list_instruments(all=True)) == 16
    with pytest.raises(KeyError):
        adapter.instrument("COW_LIVE_FOB")
    cost = adapter.cost_model(inst)
    assert 0.05 < cost.fee_per_unit < 0.08 and cost.half_spread_bps > 0 and 0 < cost.max_participation <= 0.1 and cost.sources
    assert adapter.cost_model(adapter.instrument("STEER_DRESSED_DEL")).fee_per_unit > cost.fee_per_unit


def test_backtest_runs_on_real_data_and_costs_reduce_returns(lab):
    from mqlab.costs import ZERO
    args = dict(start="2012-01-01", end="2026-11-01", interval="1d", params={"lookback": 60})
    net = lab.backtest("ts_momentum", ["usda_cattle:STEER_LIVE_FOB"], **args)
    free = lab.backtest("ts_momentum", ["usda_cattle:STEER_LIVE_FOB"], costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] > 2900 and net.n_trades > 10
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0
    assert net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["periods_per_year"] == 200.0 and net.meta["liquidity_data"]
    assert len(net.meta["data_manifests"]) == 1 and net.meta["data_manifests"][0]["sha256"]
