"""Massive (Polygon.io) aggregates on the free plan, against real history and a second vendor. Nothing is mocked.
The plan allows 5 requests a minute, so this module is slow by design; cached history keeps repeat runs short."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    a = adapters.get("massive")
    if not a.available()[0]:
        pytest.skip("MASSIVE_API_KEY is not set")
    return a


def test_verify_fetches_daily_and_hourly_bars(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    rows = {(c["symbol"], c["interval"]): c["rows"] for c in result.checks}
    assert rows == {("SPY", "1d"): 63, ("AAPL", "1h"): 35}                 # 63 sessions June-August 2025; 5 days x 7 hourly bars


def test_bars_are_canonical_and_agree_with_yahoo_as_traded(adapter):
    df = adapter.history("SPY", "bars", "2025-06-01", "2025-09-01", "1d")
    assert_canonical_bars(df, min_rows=63)
    assert (df.index.day_of_week < 5).all() and pd.Timestamp("2025-07-04", tz="UTC") not in df.index and (df["volume"] > 0).all()
    yahoo = adapters.get("yahoo").history("SPY", "bars", "2025-06-01", "2025-09-01", "1d")
    both = pd.concat([df["close"], yahoo["close_raw"]], axis=1).dropna()       # split-adjusted here = as traded on Yahoo (no split in the window)
    assert len(both) == 63 and (both.iloc[:, 0] / both.iloc[:, 1] - 1).abs().max() < 2e-3


def test_hourly_bars_cover_the_regular_session_only(adapter):
    df = adapter.history("AAPL", "bars", "2025-06-02", "2025-06-07", "1h")     # New York on daylight time: 09:00 local is 13:00 UTC
    assert sorted(set(df.index.hour)) == [13, 14, 15, 16, 17, 18, 19] and (df.groupby(df.index.date).size() == 7).all()


def test_the_free_plan_refuses_history_older_than_two_years(adapter):
    with pytest.raises(Exception, match="(?i)plan|403|NOT_AUTHORIZED"):
        adapter.fetch("SPY", adapters.base.DataKind.BARS, pd.Timestamp("2020-03-01", tz="UTC"), pd.Timestamp("2020-04-01", tz="UTC"), "1d")


def test_metadata_cost_model_and_a_backtest_that_pays_costs(adapter, lab):
    inst = adapter.instrument("SPY")
    assert inst.market_type is MarketType.ETF and "S&P 500" in inst.name and "splits only" in inst.meta["adjusted"]
    cost = adapter.cost_model(inst)
    assert cost.fee_per_unit == 0.005 and cost.half_spread_bps == 1.0 and cost.sources
    res = lab.backtest("ts_momentum", ["massive:SPY"], "2025-06-01", "2025-09-01", params={"lookback": 20})
    assert res.metrics["n_periods"] == 62 and res.costs["fees"] >= 0 and res.engine == "vector"
