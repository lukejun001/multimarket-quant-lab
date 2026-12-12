"""FRED reference series against real history, public record and a second source, and the publication lag the lab
applies before a signal may see them. Nothing is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("fred")


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_yields_the_curve_and_real_yields(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    rows = {c["symbol"]: c["rows"] for c in result.checks}
    assert rows == {"DGS10": 250, "T10Y2Y": 22, "DFII10": 22}              # 250 bond-market days in 2023


def test_series_are_canonical_flat_bars_that_may_be_negative(adapter):
    df = adapter.history("T10Y2Y", "bars", "2019-08-01", "2019-09-01", "1d")
    assert_canonical_bars(df, min_rows=22)
    assert df.attrs["allow_nonpositive"] and (df["open"] == df["close"]).all() and (df["volume"] == 0).all()
    assert df.loc[day("2019-08-27"), "close"] == pytest.approx(-0.04, abs=0.011)             # the 2019 inversion at its deepest
    assert adapter.history("DFII10", "bars", "2020-03-01", "2020-04-01").min()["close"] < 0   # real yields went negative in March 2020


def test_known_values_and_agreement_with_the_treasury_and_yahoo(adapter):
    dgs10 = adapter.history("DGS10", "bars", "2020-03-01", "2020-04-01", "1d")
    assert dgs10.loc[day("2020-03-09"), "close"] == pytest.approx(0.54, abs=0.011)           # the record-low 10-year close
    recent = adapter.history("DGS10", "bars", "2023-01-01", "2024-01-01", "1d")
    tnx = adapters.get("yahoo").history("^TNX", "bars", "2023-01-01", "2024-01-01", "1d")["close"]     # CBOE's 10-year yield index
    both = pd.concat([recent["close"], tnx], axis=1).dropna()
    assert len(both) > 240 and (both.iloc[:, 0] - both.iloc[:, 1]).abs().median() < 0.03        # two sources, a few basis points apart


def test_a_window_is_respected_even_where_fred_ignores_it(adapter):
    old = adapter.history("BAMLH0A0HYM2", "bars", "2020-03-01", "2020-04-01", "1d")          # ICE series: FRED serves three years only
    assert old.empty or (old.index >= day("2020-03-01")).all() and (old.index < day("2020-04-01")).all()


def test_reference_series_are_not_tradable_and_reach_signals_only_after_publication(adapter, lab):
    inst = adapter.instrument("DGS2")
    assert inst.market_type is MarketType.RATE and inst.tradable is False and inst.settlement == "none"
    assert adapter.cost_model(inst).fee_bps == 0 and "not tradable" in adapter.cost_model(inst).notes
    index = lab.panel(["yahoo:SPY"], "2024-01-01", "2024-03-01").index
    context = lab.signal_features(["yahoo:SPY"], index, "2024-01-01", "2024-03-01", "1d")["context"]
    dgs2 = adapter.history("DGS2", "bars", "2024-01-01", "2024-03-01")["close"]
    # Monday 8 January's yield was published on Tuesday after the close: the first bar that may use it is Wednesday's.
    assert context.loc[day("2024-01-10"), "us2y_yield"] == dgs2.loc[day("2024-01-08")]
    assert context.loc[day("2024-01-09"), "us2y_yield"] == dgs2.loc[day("2024-01-05")]
    vix = lab.history("yahoo:^VIX", "bars", "2024-01-01", "2024-03-01")["close"]
    assert context.loc[day("2024-01-10"), "vix"] == pytest.approx(vix.loc[day("2024-01-09")])    # a market close: usable the next day
