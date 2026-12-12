"""EIA energy spot benchmarks against real history and public record. Nothing is mocked. If EIA's data service is
down (it returned HTTP 503 on every data route on 2026-12-03 while accepting the key), these tests fail and say so:
that is the correct result for a source that is not serving data."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    a = adapters.get("eia")
    if not a.available()[0]:
        pytest.skip("EIA_API_KEY is not set")
    return a


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_crude_and_gas(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    rows = {c["symbol"]: c["rows"] for c in result.checks}
    assert rows["WTI"] >= 20 and rows["HENRY_HUB"] >= 55


def test_wti_went_negative_on_20_april_2020(adapter):
    df = adapter.history("WTI", "bars", "2020-04-01", "2020-05-01", "1d")
    assert_canonical_bars(df, min_rows=20)
    assert df.attrs["allow_nonpositive"] and (df["volume"] == 0).all()
    assert df.loc[day("2020-04-20"), "close"] == pytest.approx(-36.98, abs=0.02)             # EIA's published spot price that day
    assert df.loc[day("2020-04-21"), "close"] > 0


def test_spot_agrees_with_the_front_month_future_on_yahoo(adapter):
    spot = adapter.history("WTI", "bars", "2023-01-01", "2023-07-01", "1d")["close"]
    future = adapters.get("yahoo").history("CL=F", "bars", "2023-01-01", "2023-07-01", "1d")["close"]
    both = pd.concat([spot, future], axis=1).dropna()
    assert len(both) > 110 and (both.iloc[:, 0] / both.iloc[:, 1] - 1).abs().median() < 0.02   # spot and front month within about 2 %


def test_benchmarks_are_reference_series_with_real_metadata(adapter):
    inst = adapter.instrument("HENRY_HUB")
    assert inst.market_type is MarketType.COMMODITY and inst.tradable is False and inst.meta["eia_series"] == "RNGWHHD"
    assert "not tradable" in adapter.cost_model(inst).notes
    assert {i.symbol for i in adapter.list_instruments()} == {"WTI", "BRENT", "HENRY_HUB", "GASOLINE_NY", "HEATING_OIL_NY"}
    with pytest.raises(KeyError):
        adapter.instrument("URANIUM")
