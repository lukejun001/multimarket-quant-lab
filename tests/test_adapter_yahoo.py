"""Yahoo daily bars against real history and against facts that are a matter of public record. Nothing is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.http import http
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("yahoo")


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_every_market_type(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    by_symbol = {c["symbol"]: c for c in result.checks}
    assert by_symbol["SPY"]["rows"] == 250                       # the NYSE had exactly 250 sessions in 2023
    assert by_symbol["SPY"]["first_ts"].startswith("2023-01-03") and by_symbol["SPY"]["last_ts"].startswith("2023-12-29")


def test_bars_are_canonical_and_stamped_on_the_local_trading_date(adapter):
    df = adapter.history("SPY", "bars", "2023-01-01", "2024-01-01", "1d")
    assert_canonical_bars(df, min_rows=250)
    assert (df.index.dayofweek < 5).all() and (df.index == df.index.normalize()).all()       # weekdays, midnight UTC
    assert day("2023-07-04") not in df.index and day("2023-07-03") in df.index               # Independence Day closed; half-day before it open
    assert (df["volume"] > 0).all()


def test_known_closing_prices_from_public_record(adapter):
    spy = adapter.history("SPY", "bars", "2020-03-01", "2020-04-01", "1d")
    assert spy.loc[day("2020-03-23"), "close_raw"] == pytest.approx(222.95, abs=0.01)        # the COVID-crash closing low
    spx = adapter.history("^GSPC", "bars", "2020-03-01", "2020-04-01", "1d")
    assert spx.loc[day("2020-03-23"), "close"] == pytest.approx(2237.40, abs=0.01)


def test_splits_are_adjusted_so_there_is_no_false_crash(adapter):
    aapl = adapter.history("AAPL", "bars", "2020-08-01", "2020-10-01", "1d")
    # Apple closed at $499.23 on 28 Aug 2020, then split 4-for-1: the split-adjusted close is 124.8075.
    assert aapl.loc[day("2020-08-28"), "close_raw"] == pytest.approx(499.23 / 4, abs=0.01)
    assert aapl["close"].pct_change().abs().max() < 0.15                                      # no -75 % "return" on the split date


def test_prices_are_total_return_and_match_the_published_figure(adapter):
    spy = adapter.history("SPY", "bars", "2022-12-01", "2024-01-01", "1d")
    total = spy.loc[day("2023-12-29"), "close"] / spy.loc[day("2022-12-30"), "close"] - 1
    price_only = spy.loc[day("2023-12-29"), "close_raw"] / spy.loc[day("2022-12-30"), "close_raw"] - 1
    assert total == pytest.approx(0.2619, abs=0.004)             # SPY's published 2023 total return: 26.19 %
    assert price_only == pytest.approx(0.2429, abs=0.004)        # price return, dividends excluded
    assert (spy["close"] <= spy["close_raw"] + 1e-9).all()


def test_fx_agrees_with_the_ecb_reference_rate(adapter):
    ours = adapter.history("EURUSD=X", "bars", "2022-09-01", "2022-10-01", "1d")["close"]
    text = http.get_text("https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A",
                         params={"startPeriod": "2022-09-01", "endPeriod": "2022-09-30", "format": "csvdata"})
    rows = [line.split(",") for line in text.strip().splitlines()]
    t, v = rows[0].index("TIME_PERIOD"), rows[0].index("OBS_VALUE")
    ecb = pd.Series({pd.Timestamp(r[t], tz="UTC"): float(r[v]) for r in rows[1:]})
    joined = pd.concat([ours, ecb], axis=1, keys=["yahoo", "ecb"]).dropna()
    assert len(joined) >= 20
    assert ((joined["yahoo"] / joined["ecb"] - 1).abs() < 0.015).all(), joined                # different fixing times, same market
    assert joined["yahoo"].min() < 0.97                                                       # the euro's September 2022 slide below parity
    assert (adapter.history("EURUSD=X", "bars", "2022-09-01", "2022-10-01", "1d")["volume"] == 0).all()


def test_negative_crude_oil_price_of_april_2020_is_real_data_and_is_booked_as_a_loss(adapter, lab):
    cl = adapter.history("CL=F", "bars", "2020-04-01", "2020-05-01", "1d")
    assert cl.loc[day("2020-04-20"), "close"] == pytest.approx(-37.63, abs=0.01)             # front-month WTI's famous negative settlement
    assert cl.attrs["allow_nonpositive"] and cl.loc[day("2020-04-21"), "close"] > 0
    again = adapter.history("CL=F", "bars", "2020-04-01", "2020-05-01", "1d")                # second read comes from the cache
    assert again.attrs["manifest"]["cache"] == "hit" and again.loc[day("2020-04-20"), "close"] < 0
    res = lab.backtest("equal_weight_rebalanced", ["yahoo:CL=F", "yahoo:GC=F"], "2020-04-01", "2020-05-01", liquidity=False)
    # Half the account in front-month crude lost 153 % of the account that day: it is wiped out, not skipped and not rescued by the rebound.
    assert res.returns.loc[day("2020-04-20")] == pytest.approx(-1.0) and res.equity.loc[day("2020-04-20")] == 0.0
    assert res.equity.iloc[-1] == 0.0


def test_instruments_carry_the_right_type_multiplier_and_costs(adapter):
    spy, es, spx, eur = (adapter.instrument(s) for s in ("SPY", "ES=F", "^GSPC", "EURUSD=X"))
    assert (spy.market_type, es.market_type, spx.market_type, eur.market_type) == (MarketType.ETF, MarketType.FUTURE, MarketType.INDEX, MarketType.FX)
    assert es.multiplier == 50.0 and es.meta["continuous_contract"] and not spx.tradable and spy.tradable
    stock = adapter.cost_model(adapter.instrument("AAPL"))
    assert stock.fee(200.0, 100) == pytest.approx(1.0) and stock.fee(200.0, 1000) == pytest.approx(5.0)   # $0.005/share, $1 minimum
    assert stock.borrow_bps_annual > 0 and stock.sources
    future = adapter.cost_model(es)
    assert future.fee(5000.0, 50.0) == pytest.approx(2.25)       # one ES contract is 50 index units: about $2.25 a side
    assert set(adapter.limitations) == {MarketType.INDEX, MarketType.FX, MarketType.FUTURE}


def test_backtest_on_real_etf_history_charges_commissions_and_respects_the_calendar(lab):
    from mqlab.costs import ZERO
    ids = ["yahoo:SPY", "yahoo:TLT", "yahoo:GLD"]
    args = dict(start="2015-01-01", end="2020-01-01", interval="1d", params={"lookback": 120})
    net = lab.backtest("ts_momentum", ids, **args)
    free = lab.backtest("ts_momentum", ids, costs=ZERO, liquidity=False, **args)
    assert net.meta["periods_per_year"] == 252.0 and net.metrics["n_periods"] == 1257        # 1,258 sessions in 2015-2019
    assert net.n_trades > 10 and net.costs["fees"] > 0 and net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["liquidity_constrained"]


def test_mixed_calendars_join_without_inventing_prices(lab):
    panel = lab.panel(["yahoo:SPY", "binance_spot:BTCUSDT"], "2024-01-01", "2024-02-01", "1d")
    assert len(panel) == 31 and panel["binance_spot:BTCUSDT"].notna().all()                   # crypto trades every day
    assert panel["yahoo:SPY"].notna().sum() == 21 and panel["yahoo:SPY"].isna().sum() == 10   # stocks do not: gaps stay gaps
    res = lab.backtest("ts_momentum", ["yahoo:SPY", "binance_spot:BTCUSDT"], "2023-01-01", "2024-01-01", params={"lookback": 20})
    assert 360 <= res.meta["periods_per_year"] <= 366 and res.n_trades > 0
