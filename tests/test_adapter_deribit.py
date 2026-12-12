"""Deribit options, dated futures and perpetuals against the real public API and independent facts. Nothing is mocked."""
import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.deribit import expiry_code, parse_option_name, settlement_value
from mqlab.api import accrue_to_bars
from mqlab.engines.vector import run_weights
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

DELIVERY_27DEC24 = 95058.56        # Deribit's published BTC delivery price for 27 December 2024


@pytest.fixture(scope="module")
def deribit():
    return adapters.get("deribit")


def ts(value):
    return pd.Timestamp(value, tz="UTC")


def test_verify_fetches_every_kind_for_real(deribit):
    result = deribit.verify()
    assert result.ok, result.to_dict()
    perp, future, option, funding, dvol = result.checks
    assert perp["rows"] == 91 and perp["first_ts"].startswith("2024-01-01") and perp["last_ts"].startswith("2024-03-31")
    assert future["rows"] == 88 and future["last_ts"].startswith("2024-12-27")          # nothing after the expiry day, although a later end was asked for
    assert option["rows"] == 8 and option["last_ts"].startswith("2024-12-27")
    assert funding["rows"] == 14 * 24 and dvol["rows"] == 31


def test_perpetual_daily_bars_are_complete_utc_days_and_track_binance_spot(deribit):
    perp = deribit.history("BTC-PERPETUAL", "bars", "2024-01-01", "2024-04-01", "1d")
    assert_canonical_bars(perp, min_rows=91)
    assert len(perp) == 91 and (perp.index.to_series().diff().dropna() == pd.Timedelta("1D")).all() and (perp.index.hour == 0).all()
    assert (perp["volume"] > 1000).all() and (perp["volume_usd"] / perp["volume"] / perp["close"]).between(0.9, 1.1).all()    # coins x price = USD turnover
    spot = adapters.get("binance_spot").history("BTCUSDT", "bars", "2024-01-01", "2024-04-01", "1d")["close"]
    joined = pd.concat([perp["close"], spot], axis=1, keys=["perp", "spot"]).dropna()
    gap = (joined["perp"] / joined["spot"] - 1).abs()
    assert len(joined) == 91 and gap.max() < 0.005 and gap.mean() < 0.0015, gap.describe()     # an independent exchange, same UTC close


def test_dated_future_ends_on_the_published_delivery_price_and_meets_spot_there(deribit):
    daily = deribit.history("BTC-27DEC24", "bars", "2024-10-01", "2025-01-10", "1d")
    assert_canonical_bars(daily, min_rows=88)
    assert daily.index[-1] == ts("2024-12-27") and daily["settlement"].iloc[-1] and daily["settlement"].sum() == 1
    assert daily["close"].iloc[-1] == pytest.approx(DELIVERY_27DEC24)
    assert daily["last_trade"].iloc[-1] == pytest.approx(95067.5)                       # the last print, kept beside the settlement
    published = deribit.history("BTC-DELIVERY", "curve", "2024-12-20", "2024-12-28", "1d")["delivery_price"]
    assert len(published) == 8 and published.index[-1] == ts("2024-12-27 08:00") and published.iloc[-1] == daily["close"].iloc[-1]
    hourly = deribit.history("BTC-27DEC24", "bars", "2024-12-26", "2024-12-28", "1h")
    assert hourly.index[-1] == ts("2024-12-27 07:00") and hourly["close"].iloc[-1] == pytest.approx(DELIVERY_27DEC24)
    # Independent: Binance spot around the 07:30-08:00 UTC averaging window (the 07:00 hourly bar's range brackets a TWAP of it).
    spot = adapters.get("binance_spot").history("BTCUSDT", "bars", "2024-12-27", "2024-12-28", "1h").loc[ts("2024-12-27 07:00")]
    assert spot["low"] * 0.998 < DELIVERY_27DEC24 < spot["high"] * 1.002 and abs(DELIVERY_27DEC24 / spot["close"] - 1) < 0.005
    # Before expiry a future trades at a premium or discount, but within a few percent of spot.
    assert (daily["close"].iloc[:-1] > 50_000).all()


def test_expired_options_settle_at_intrinsic_value_in_usd(deribit):
    window = dict(kind="bars", start="2024-12-26", end="2024-12-28", interval="1d")
    worthless = deribit.history("BTC-27DEC24-100000-C", **window)
    assert_canonical_bars(worthless, min_rows=2)
    assert worthless.attrs["allow_nonpositive"] and worthless["close"].iloc[-1] == 0.0 and worthless["settlement"].iloc[-1]
    assert worthless["last_trade"].iloc[-1] > 0 and worthless["close_native"].iloc[-1] == 0.0
    call = deribit.history("BTC-27DEC24-90000-C", **window)
    put = deribit.history("BTC-27DEC24-100000-P", **window)
    assert call["close"].iloc[-1] == pytest.approx(max(0.0, DELIVERY_27DEC24 - 90_000)) == pytest.approx(5058.56)
    assert put["close"].iloc[-1] == pytest.approx(max(0.0, 100_000 - DELIVERY_27DEC24)) == pytest.approx(4941.44)
    assert call["close_native"].iloc[-1] == pytest.approx(5058.56 / DELIVERY_27DEC24)    # what the venue credits, in BTC per contract
    assert call["index_price"].iloc[-1] == pytest.approx(DELIVERY_27DEC24)
    for frame in (call, put):                                                             # the day before, prices are real trades near intrinsic value
        before = frame.iloc[-2]
        assert before["trades"] > 0 and before["close"] == pytest.approx(before["close_native"] * before["index_price"]) and 2000 < before["close"] < 12000
    inst = deribit.instrument("BTC-27DEC24-100000-P")
    assert settlement_value(inst, 95_000.0) == 5000.0 and settlement_value(inst, 105_000.0) == 0.0


def test_option_trades_carry_usd_price_side_and_implied_volatility(deribit):
    trades = deribit.history("BTC-27DEC24-100000-C", "trades", "2024-12-27", "2024-12-27 09:00", "native")
    assert len(trades) == 41 and trades.index.is_monotonic_increasing and trades.index[-1] < ts("2024-12-27 08:00")
    assert set(trades["side"]) <= {"buy", "sell"} and (trades["size"] > 0).all()
    assert np.allclose(trades["price"], trades["price_native"] * trades["index_price"]) and trades["price_native"].iloc[0] == 0.0001
    assert trades["iv"].between(0.3, 2.0).all()                                           # a fraction (0.70 = 70 %), not percent
    perp = deribit.history("BTC-PERPETUAL", "trades", "2024-08-02 12:00", "2024-08-02 12:05", "native")
    assert len(perp) == 162 and "iv" not in perp.columns and perp["price"].between(60_000, 70_000).all()
    assert perp["size"].iloc[0] == pytest.approx(10.0 / 64622.5)                          # a 10 USD inverse contract, served in coins


def test_put_call_parity_on_the_real_tape(deribit):
    """Independent structural check on the USD conversion: C - P = F - K for a European pair (rates ~ 0), F being within a
    fraction of a percent of the index a week from expiry. Pairs are a call and a put of one strike printed within 5 minutes."""
    tape = deribit.history("BTC-OPTIONS", "trades", "2024-08-02 12:00", "2024-08-02 13:00", "native")
    assert len(tape) > 1000 and {"expiry", "strike", "option_type", "iv", "instrument"} <= set(tape.columns)
    name = tape["instrument"].iloc[0]
    _, expiry, strike, option_type = parse_option_name(name)
    assert (tape["expiry"].iloc[0], tape["strike"].iloc[0], tape["option_type"].iloc[0]) == (expiry.strftime("%Y-%m-%d"), strike, option_type)
    week = tape[tape["expiry"] == "2024-08-09"]
    errors = []
    for strike, group in week.groupby("strike"):
        calls, puts = group[group["option_type"] == "call"], group[group["option_type"] == "put"]
        for when, call in calls.iterrows():
            near = puts[(puts.index - when).to_series().abs().to_numpy() <= pd.Timedelta(minutes=5)]
            if len(near):
                put = near.iloc[0]
                index = (call["index_price"] + put["index_price"]) / 2
                errors.append((strike, (call["price"] - put["price"] - (index - strike)) / index, (call["price_native"] - put["price_native"] - (index - strike)) / index))
    errors = pd.DataFrame(errors, columns=["strike", "usd", "unconverted"])
    # Observed: 17 pairs at two strikes, error +0.07 % to +0.28 % of the index, median +0.16 % - the forward premium of a week at the
    # ~10 % annualised basis the futures showed that month. Tolerance 0.5 % covers that plus two spreads and 5 minutes of index drift.
    # The same test on the coin-quoted premiums (no conversion) misses by 0.6 % to 0.9 % at these strikes, so it does discriminate.
    assert len(errors) >= 10 and errors["strike"].nunique() >= 2, errors
    assert errors["usd"].abs().max() < 0.005 and 0.0 < errors["usd"].median() < 0.003, errors.describe()
    assert errors["unconverted"].abs().min() > 0.005


def test_funding_is_the_hourly_accrual_of_a_continuous_rate(deribit):
    funding = deribit.history("BTC-PERPETUAL", "funding", "2024-03-01", "2024-03-15", "native")
    assert len(funding) == 336 and funding.index[0] == ts("2024-03-01 00:00") and (funding.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    # Eight hourly accruals add up to the venue's own trailing 8-hour figure (observed: correlation 0.9997, median gap 1.4e-6,
    # largest gap 4.5e-5 on a 1.3e-3 reading), and only when aligned on the same hour: shifted by one hour the median gap is 2.7e-5.
    rolling = funding["rate"].rolling(8).sum().dropna()
    eight = funding["interest_8h"].loc[rolling.index]
    gap = (rolling - eight).abs()
    assert np.corrcoef(rolling, eight)[0, 1] > 0.999 and gap.median() < 5e-6 and gap.max() < 0.05 * eight.abs().max()
    assert (funding["rate"].shift(1).rolling(8).sum() - funding["interest_8h"]).abs().median() > 5 * gap.median()
    assert funding["rate"].mean() * 8 == pytest.approx(funding["interest_8h"].mean(), rel=0.01)
    assert funding["rate"].abs().max() < 0.005 / 8 * 1.01 and funding["rate"].mean() > 0             # within the 0.5 %/8h cap; March 2024 longs paid


def test_dvol_was_elevated_in_the_ftx_collapse(deribit):
    crisis = deribit.history("BTC-DVOL", "curve", "2022-10-20", "2022-11-20", "1d")["dvol"]
    calm = deribit.history("BTC-DVOL", "curve", "2023-09-01", "2023-09-11", "1d")["dvol"]
    assert len(crisis) == 31 and len(calm) == 10 and (crisis.index.hour == 0).all()
    before, peak = crisis[:ts("2022-11-05")].mean(), crisis[ts("2022-11-08"):ts("2022-11-14")].max()
    assert 50 < before < 70 and peak > 100 and peak > 1.6 * before and peak > 2.5 * calm.mean()     # FTX halted withdrawals on 8 November 2022
    assert crisis.idxmax() == ts("2022-11-09")
    assert not deribit.instrument("BTC-DVOL").tradable


def test_instruments_come_from_venue_metadata_including_expired_contracts(deribit):
    option = deribit.instrument("BTC-27DEC24-100000-C")
    assert (option.market_type, option.strike, option.option_type, option.expiry, option.underlying) == (MarketType.CRYPTO_OPTION, 100000.0, "call", "2024-12-27T08:00:00Z", "btc_usd")
    assert option.meta["inverse"] and option.meta["settlement_currency"] == "BTC" and option.meta["contract_size"] == 1.0 and option.tick_size == 0.0001
    assert parse_option_name("BTC-27DEC24-100000-C") == ("BTC", ts("2024-12-27 08:00"), 100000.0, "call") and expiry_code("2024-08-09") == "9AUG24"
    old = deribit.instrument("BTC-30JUN17-2200-P")                                        # seven years expired, still served by the history host
    assert (old.strike, old.option_type, old.expiry[:10]) == (2200.0, "put", "2017-06-30")
    future, perp = deribit.instrument("BTC-27DEC24"), deribit.instrument("BTC-PERPETUAL")
    assert future.market_type is MarketType.CRYPTO_FUTURE and future.meta["contract_size"] == 10.0 and future.meta["inverse"] and future.tick_size == 2.5
    assert perp.market_type is MarketType.CRYPTO_PERP and perp.expiry is None and perp.tick_size == 0.5
    linear = deribit.instrument("BTC_USDC-PERPETUAL")
    assert not linear.meta["inverse"] and linear.meta["settlement_currency"] == "USDC"
    expired = deribit.list_instruments(kind="future", currency="BTC", expired=True)
    names = {i.symbol for i in expired}
    assert len(expired) >= 570 and {"BTC-27DEC24", "BTC-27MAR20", "BTC-15JUL16"} <= names
    with pytest.raises(KeyError):
        deribit.instrument("BTC-31FEB24")


def test_cost_model_is_the_published_fee_schedule(deribit):
    option = deribit.instrument("BTC-27DEC24-100000-C")
    cost = deribit.cost_model(option, underlying_price=60_000.0)
    assert cost.fee(3000.0, 1.0) == pytest.approx(18.0)            # 0.03 % of a 60,000 index per BTC of notional
    assert cost.fee(60.0, 2.0) == pytest.approx(15.0)              # cheap option: capped at 12.5 % of its price
    assert cost.fee(0.0, 1.0) == 0.0 and cost.sources[0].startswith("https://support.deribit.com")
    assert cost.execution_frac(price=3000.0) == pytest.approx((0.0001 * 60_000 + 0.025 * 3000) / 3000)     # one tick + 2.5 % of premium (assumption)
    assert cost.execution_frac(price=60.0) > 0.1                   # wings are wide
    assert deribit.cost_model(option).fee(3000.0, 1.0) == pytest.approx(0.0003 * DELIVERY_27DEC24)         # default index: the contract's delivery price
    assert deribit.delivery_fee(option, 5000.0, 95_000.0) == pytest.approx(0.00015 * 95_000) and deribit.delivery_fee(option, 0.0, 95_000.0) == 0.0
    assert deribit.delivery_fee(option, 20.0, 95_000.0) == pytest.approx(2.5)
    future, perp = deribit.instrument("BTC-27DEC24"), deribit.instrument("BTC-PERPETUAL")
    assert deribit.delivery_fee(future, 95_000.0, 95_000.0) == pytest.approx(23.75) and deribit.delivery_fee(perp, 95_000.0, 95_000.0) == 0.0
    perp_cost, future_cost = deribit.cost_model(perp), deribit.cost_model(future)
    assert perp_cost.has_funding and perp_cost.fee_bps == pytest.approx(3.5) and not future_cost.has_funding and future_cost.fee_bps > 0


def test_backtests_charge_fees_and_real_funding_and_settle_the_future(lab, deribit):
    held = lab.backtest("buy_and_hold", ["deribit:BTC-PERPETUAL"], start="2024-01-01", end="2024-04-01", interval="1d")
    assert held.meta["funding_applied"] and held.costs["fees"] > 0 and held.costs["funding"] > 0     # longs paid funding in early 2024
    rate = deribit.history("BTC-PERPETUAL", "funding", "2024-01-01", "2024-04-01", "native")["rate"]
    assert len(rate) == 91 * 24
    # The charge must be the real hourly accruals on the notional actually held (it grew as BTC rallied from 42k to 71k).
    daily = accrue_to_bars(rate, held.equity.index, "1d")
    expected = (daily * held.equity.shift(1) * held.weights["deribit:BTC-PERPETUAL"].shift(1)).sum()
    assert held.costs["funding"] == pytest.approx(expected, rel=0.01) and 0.03 < held.costs["funding"] / 1_000_000.0 < 0.10
    # Long the perpetual, short the dated future, held through delivery: the engine cash-settles the short on the future's last bar.
    ids = ["deribit:BTC-PERPETUAL", "deribit:BTC-27DEC24"]
    closes = lab.panel(ids, "2024-10-01", "2025-01-10", "1d")
    assert closes[ids[1]].last_valid_index() == ts("2024-12-27") and closes[ids[0]].index[-1] == ts("2025-01-09")
    weights = pd.DataFrame({ids[0]: 0.5, ids[1]: -0.5}, index=closes.index)
    models = {i: deribit.cost_model(deribit.instrument(i.split(":", 1)[1])).with_(has_funding=False) for i in ids}
    hedged = run_weights(closes, weights, models, capital=1_000_000.0, periods_per_year=365.0)
    assert hedged.meta["positions_settled_at_series_end"] == 1 and hedged.costs["fees"] > 0
    while_hedged = hedged.returns[:ts("2024-12-27")]
    assert while_hedged.abs().max() < 0.02 < closes[ids[0]].pct_change().abs().max()                # the hedge removes the price risk


def test_live_book_is_two_sided(deribit):
    book = deribit.live_quote("BTC-PERPETUAL")
    assert book["source"] == "book" and 0 < book["bid"] < book["ask"] and book["ask"] / book["bid"] < 1.01
