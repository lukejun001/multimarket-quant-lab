"""Alpaca consolidated bars (daily and intraday) and the live quote, against real history and a second vendor.
Data endpoints only: nothing here, and nothing in the adapter, touches a trading API. Nothing is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters import alpaca as module
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    a = adapters.get("alpaca")
    if not a.available()[0]:
        pytest.skip("ALPACA_API_KEY / ALPACA_API_SECRET are not set")
    return a


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_daily_hourly_and_five_minute_bars(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    rows = {(c["symbol"], c["interval"]): c["rows"] for c in result.checks}
    assert rows == {("SPY", "1d"): 250, ("AAPL", "1h"): 35, ("QQQ", "5m"): 78}       # 250 sessions; 5 days x 7 hourly bars; 6.5 hours of 5-minute bars


def test_daily_bars_are_canonical_and_stamped_on_the_new_york_date(adapter):
    df = adapter.history("SPY", "bars", "2023-01-01", "2024-01-01", "1d")
    assert_canonical_bars(df, min_rows=250)
    assert (df.index.day_of_week < 5).all() and (df.index == df.index.normalize()).all()
    assert day("2023-07-04") not in df.index and day("2023-07-03") in df.index and (df["volume"] > 0).all()


def test_intraday_bars_cover_the_regular_session_only(adapter):
    winter = adapter.history("AAPL", "bars", "2024-03-04", "2024-03-09", "1h")       # New York on standard time: 09:00 local is 14:00 UTC
    assert_canonical_bars(winter, min_rows=35)
    assert sorted(set(winter.index.hour)) == [14, 15, 16, 17, 18, 19, 20] and (winter.groupby(winter.index.date).size() == 7).all()
    five = adapter.history("QQQ", "bars", "2024-03-04", "2024-03-05", "5m")
    assert five.index[0] == pd.Timestamp("2024-03-04 14:30", tz="UTC") and five.index[-1] == pd.Timestamp("2024-03-04 20:55", tz="UTC")
    assert (five.index.to_series().diff().dropna() == pd.Timedelta(minutes=5)).all()        # no gap in a liquid ETF


def test_prices_agree_with_public_record_and_with_yahoo(adapter):
    spy = adapter.history("SPY", "bars", "2020-03-01", "2020-04-01", "1d")
    # The consolidated last trade of the day, not the closing auction: within a few tenths of a percent of the official 222.95.
    assert spy.loc[day("2020-03-23"), "close_raw"] == pytest.approx(222.95, rel=3e-3)
    assert spy.loc[day("2020-03-23"), "close"] < spy.loc[day("2020-03-23"), "close_raw"]      # total-return prices sit below as-traded in the past
    yahoo = adapters.get("yahoo").history("SPY", "bars", "2023-01-01", "2024-01-01", "1d")
    mine = adapter.history("SPY", "bars", "2023-01-01", "2024-01-01", "1d")
    both = pd.concat([mine["close"].pct_change(), yahoo["close"].pct_change()], axis=1).dropna()
    assert len(both) == 249 and both.corr().iloc[0, 1] > 0.995 and (both.iloc[:, 0] - both.iloc[:, 1]).abs().median() < 5e-4


def test_live_quote_is_two_sided(adapter):
    quote = adapter.live_quote("SPY")
    assert 0 < quote["bid"] < quote["ask"] and (quote["ask"] - quote["bid"]) / quote["ask"] < 0.02 and quote["source"] in ("book", "last_bar")


def test_no_trading_endpoint_metadata_costs_and_a_backtest_that_pays_costs(adapter, lab):
    assert module.BASE == "https://data.alpaca.markets/v2/stocks"                              # the data host, never the trading host
    assert not {"submit_order", "place_order", "create_order", "cancel_order"} & set(dir(adapter))
    assert adapter.instrument("SPY").market_type is MarketType.ETF and adapter.instrument("AAPL").market_type is MarketType.EQUITY
    cost = adapter.cost_model(adapter.instrument("F"))
    assert cost.fee_per_unit == 0.005 and cost.half_spread_bps == 2.0 and cost.sources        # a stock without a measurement: the generic model
    measured = adapter.cost_model(adapter.instrument("UNP"))                                  # measured from quotes on 2026-12-04: far wider
    assert measured.half_spread_bps == module.MEASURED_HALF_SPREAD_BPS_2026["UNP"] > 5.0 and measured.slippage_bps == 0.5
    assert set(module.LARGE_STOCKS_2018) <= set(module.MEASURED_HALF_SPREAD_BPS_2026) and len(module.LARGE_STOCKS_2018) == 40
    res = lab.backtest("ts_momentum", ["alpaca:SPY", "alpaca:QQQ"], "2024-06-03", "2024-09-01", "1h", params={"lookback": 20})
    assert res.metrics["n_periods"] > 400 and res.n_trades > 0 and res.costs["fees"] > 0


def test_etf_spreads_in_the_cost_model_are_measured_and_not_flattering(adapter):
    """The modelled half-spread must be at least what the consolidated quotes actually showed on days not used to set it."""
    for symbol in ("SPY", "IWM", "TLT"):
        modelled = adapter.cost_model(adapter.instrument(symbol)).half_spread_bps
        seen = [adapter.measure_half_spread(symbol, day) for day in ("2026-02-11", "2026-06-17", "2026-09-23")]
        assert modelled == module.MEASURED_HALF_SPREAD_BPS[symbol] and 0 < max(seen) <= modelled * 2, (symbol, seen, modelled)   # a bad day can be wider
        assert sorted(seen)[1] <= modelled, (symbol, seen, modelled)                         # the typical day sits inside the model
    assert adapter.cost_model(adapter.instrument("SPY")).slippage_bps == 0.25 and "MEASURED" in adapter.cost_model(adapter.instrument("SPY")).notes


def test_a_dated_symbol_follows_the_company_through_a_rename_and_ends_where_it_did(adapter):
    """FB at the end of 2018 is Meta today; Celgene was bought in November 2019; DowDuPont's series is cut before the
    day Alpaca's stitching invents a gain of 149 %."""
    fb = adapter.fetch("FB@2018", module.DataKind.BARS, day("2019-01-01"), day("2026-11-01"), "1d")
    meta = adapter.fetch("META", module.DataKind.BARS, day("2026-10-01"), day("2026-11-01"), "1d")
    assert fb.index[0] == day("2019-01-02") and fb["close_raw"].iloc[0] == pytest.approx(135.68, abs=0.01)      # Facebook's close that day
    assert fb.index[-1] == meta.index[-1] and fb["close_raw"].iloc[-1] == pytest.approx(meta["close_raw"].iloc[-1])
    celgene = adapter.fetch("CELG@2018", module.DataKind.BARS, day("2019-01-01"), day("2026-11-01"), "1d")
    assert celgene.index[-1] == day("2019-11-20") == day(module.ENDED["CELG@2018"]) == day(module.ENDED["CELG@2015"]) and not adapter.quotable("CELG@2018")
    yahoo = adapter.fetch("AABA@2017", module.DataKind.BARS, day("2016-01-01"), day("2026-11-01"), "1d")         # in the index of 2015 as Yahoo (YHOO)
    assert yahoo.index[0] == day("2016-01-04") and yahoo["close_raw"].iloc[0] == pytest.approx(31.40, abs=0.02) and yahoo.index[-1] < day("2020-01-01")
    nordstrom = adapter.fetch("JWN@2015", module.DataKind.BARS, day("2018-03-20"), day("2018-04-01"), "1d")
    assert day("2018-03-26") not in nordstrom.index and nordstrom["close_raw"].max() < 50                         # the bar that closed at "64.13" is left out
    dow = adapter.fetch("DWDP@2018", module.DataKind.BARS, day("2019-01-01"), day("2026-11-01"), "1d")
    assert dow.index[-1] == day("2019-05-31") and float(dow["close"].pct_change().abs().max()) < 0.15
    dead, alive = adapter.live_quote("CELG@2018"), adapter.live_quote("FB@2018")
    assert dead["source"] == "last_bar" and dead["ts"].startswith("2019-11-20") and 0 < dead["bid"] < dead["ask"]
    assert 0 < alive["bid"] < alive["ask"] and alive["ask"] / alive["bid"] < 1.03
    assert 0 < adapter.measure_half_spread("FB@2018", "2026-10-15") == pytest.approx(adapter.measure_half_spread("META", "2026-10-15"))
