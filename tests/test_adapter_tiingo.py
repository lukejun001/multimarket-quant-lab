"""Tiingo end-of-day bars against real history, public record and a second vendor. Nothing is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    a = adapters.get("tiingo")
    if not a.available()[0]:
        pytest.skip("TIINGO_API_KEY is not set")
    return a


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_recent_and_thirty_nine_year_old_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    by_symbol = {c["symbol"]: c for c in result.checks}
    assert by_symbol["SPY"]["rows"] == 250                       # the NYSE had exactly 250 sessions in 2023
    assert by_symbol["KO"]["first_ts"].startswith("1987-10-01") and by_symbol["KO"]["rows"] == 22


def test_bars_are_canonical_and_on_trading_dates(adapter):
    df = adapter.history("SPY", "bars", "2023-01-01", "2024-01-01", "1d")
    assert_canonical_bars(df, min_rows=250)
    assert (df.index.day_of_week < 5).all() and (df.index == df.index.normalize()).all()
    assert day("2023-07-04") not in df.index and day("2023-07-03") in df.index
    assert (df["volume"] > 0).all()


def test_known_prices_from_public_record(adapter):
    spy = adapter.history("SPY", "bars", "2020-03-01", "2020-04-01", "1d")
    assert spy.loc[day("2020-03-23"), "close_raw"] == pytest.approx(222.95, abs=0.01)        # the COVID-crash closing low
    ko = adapter.history("KO", "bars", "1987-10-01", "1987-11-01", "1d")
    crash = ko["close_raw"].pct_change().loc[day("1987-10-19")]
    assert -0.40 < crash < -0.15                                                              # Black Monday: Coca-Cola fell about a quarter


def test_adjusted_prices_are_total_return_and_agree_with_yahoo(adapter):
    aapl = adapter.history("AAPL", "bars", "2020-08-01", "2020-10-01", "1d")
    assert aapl.loc[day("2020-08-31"), "split_factor"] == 4.0                                 # the 4-for-1 split
    assert aapl["close"].pct_change().abs().max() < 0.15                                      # ... leaves no false crash in adjusted prices
    assert aapl["close_raw"].pct_change().min() < -0.70                                       # ... but is there in the prices as traded
    assert aapl.loc[day("2020-08-07"), "div_cash"] == pytest.approx(0.82, abs=0.01)          # the August 2020 dividend, pre-split dollars
    yahoo = adapters.get("yahoo").history("AAPL", "bars", "2020-08-01", "2020-10-01", "1d")
    both = pd.concat([aapl["close"].pct_change(), yahoo["close"].pct_change()], axis=1).dropna()
    assert len(both) > 35 and (both.iloc[:, 0] - both.iloc[:, 1]).abs().max() < 2e-3           # two vendors, the same total returns


def test_metadata_cost_model_and_a_backtest_that_pays_costs(adapter, lab):
    inst = adapter.instrument("KO")
    assert inst.market_type is MarketType.EQUITY and "Coca" in inst.name and inst.meta["first_date"].startswith("1962")
    assert adapter.instrument("SPY").market_type is MarketType.ETF
    cost = adapter.cost_model(inst)
    assert cost.fee_per_unit == 0.005 and cost.min_fee == 1.0 and cost.half_spread_bps > 0 and cost.sources
    res = lab.backtest("ts_momentum", ["tiingo:SPY", "tiingo:AAPL"], "2023-01-01", "2024-01-01", params={"lookback": 20})
    assert res.n_trades > 0 and res.costs["fees"] > 0 and res.costs["spread_slippage_impact"] > 0
