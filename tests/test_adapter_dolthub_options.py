"""DoltHub option chains against the real SQL API, with independent checks: put-call parity against Yahoo's closes,
implied volatility against Cboe's VIX, no-arbitrage ordering in strike, and settlement arithmetic on expiries of
public record. Nothing is mocked. About 20 requests to DoltHub (each can take 1-50 seconds)."""
import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.dolthub_options import COMMISSION, contract_symbol, intrinsic_value, parse_symbol, select_contract
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights
from mqlab.types import DataKind, MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

WEEK = ("2021-06-14", "2021-06-19")          # snapshots on Tuesday 15, Wednesday 16 and Friday 18 June 2021
CALL, PUT = "SPY 2021-08-20 C 382", "SPY 2021-08-20 P 382"


@pytest.fixture(scope="module")
def opt():
    return adapters.get("dolthub_options")


@pytest.fixture(scope="module")
def verification(opt):
    return opt.verify()                        # fetches the fixed sample with the cache bypassed; later tests reuse those files


@pytest.fixture(scope="module")
def week(opt, verification):
    return opt.history("SPY", "chain", *WEEK)


@pytest.fixture(scope="module")
def spy():
    return adapters.get("yahoo").history("SPY", "bars", "2019-01-01", "2025-06-01")


def day(date):
    return pd.Timestamp(date, tz="UTC")


def pairs(chain):
    """Calls joined to puts of the same snapshot, expiration and strike."""
    keys = ["ts", "expiry", "strike"]
    calls, puts = (chain[chain["option_type"] == side].reset_index() for side in ("call", "put"))
    return calls.merge(puts, on=keys, suffixes=("_c", "_p"), validate="one_to_one")


def test_verify_fetches_a_real_chain_quotes_and_bars(verification):
    assert verification.ok, verification.to_dict()
    chain, quotes, bars = verification.checks
    assert chain["rows"] == 454 and chain["first_ts"].startswith("2021-06-15") and chain["last_ts"].startswith("2021-06-18")
    assert quotes["rows"] == 2 and quotes["first_ts"].startswith("2021-06-15") and quotes["last_ts"].startswith("2021-06-18")
    assert bars["rows"] == 3 and bars["last_ts"].startswith("2021-08-20")          # two quoted days, then the settlement bar


def test_chain_shape_and_what_the_source_really_covers(week):
    assert sorted(set(week.index.strftime("%Y-%m-%d"))) == ["2021-06-15", "2021-06-16", "2021-06-18"]     # no Monday or Thursday snapshot then
    assert {"symbol", "underlying", "expiry", "strike", "option_type", "bid", "ask", "mid", "iv", "delta", "gamma", "theta", "vega", "rho", "dte"} <= set(week.columns)
    assert not week.reset_index().duplicated(["ts", "symbol"]).any() and set(week["option_type"]) == {"call", "put"}
    per_day = week.groupby(level=0)["expiry"].nunique()
    assert (per_day == 3).all()                                                     # three expirations a day, not the full listed chain
    assert week["dte"].min() >= 13 and week["dte"].max() <= 66                      # nothing nearer than two weeks, nothing beyond nine
    friday = week[week.index == day("2021-06-18")]
    assert len(friday) == 160 and sorted(friday["expiry"].unique()) == ["2021-07-02", "2021-07-16", "2021-08-20"]
    assert (week["bid"] <= week["ask"]).all() and (week["bid"] >= 0).all() and (week["ask"] > 0).all()       # bid <= ask everywhere: 0 of 454 violate
    assert week["iv"].between(0.05, 2.0).all() and week.loc[week["option_type"] == "call", "delta"].between(0, 1).all()
    assert week.loc[week["option_type"] == "put", "delta"].between(-1, 0).all()
    # the strike grid is re-centred daily: most contracts are quoted on one day only (386 of 416 here)
    days_quoted = week.groupby("symbol").size()
    assert len(days_quoted) == 416 and (days_quoted == 1).sum() == 386


def test_put_call_parity_against_yahoo_closes(week, spy):
    """Independent check with a second source. For American options on a dividend payer, C - P sits between S - D - K and
    S - K*exp(-rT). Tolerance: |C_mid - P_mid - (S - K)| may exceed the two half-spreads by at most 0.75 % of spot, which
    covers SPY's quarterly dividend (about 0.33 % of spot; ex-date 18 June 2021), carry, the early-exercise premium and
    the unstated snapshot time. Strikes within 10 % of spot. Observed: 0 of 90 pairs violate; largest excess 0.31 %."""
    p = pairs(week)
    p["spot"] = spy["close_raw"].reindex(pd.DatetimeIndex(p["ts"])).to_numpy()
    p = p[(p["strike"] / p["spot"] - 1).abs() <= 0.10]
    deviation = p["mid_c"] - p["mid_p"] - (p["spot"] - p["strike"])
    excess = (deviation.abs() - (p["ask_c"] - p["bid_c"]) / 2 - (p["ask_p"] - p["bid_p"]) / 2).clip(lower=0) / p["spot"]
    assert len(p) == 90 and (excess > 0.0075).mean() == 0.0 and excess.max() < 0.004
    # Before the ex-dividend date calls are worth less by about the $1.38 dividend; on the ex-date itself parity is tight.
    by_day = (deviation / p["spot"]).groupby(p["ts"]).mean()
    assert -0.0040 < by_day[day("2021-06-15")] < -0.0015 and -0.0040 < by_day[day("2021-06-16")] < -0.0015
    assert abs(by_day[day("2021-06-18")]) < 0.001


def test_prices_are_monotone_in_strike(week):
    """No-arbitrage ordering on the sample date: call mids never rise and put mids never fall as the strike rises (0 violations)."""
    friday = week[week.index == day("2021-06-18")]
    for (expiry, option_type), side in friday.groupby(["expiry", "option_type"]):
        steps = np.diff(side.sort_values("strike")["mid"].to_numpy())
        assert len(steps) >= 20
        assert (steps <= 1e-9).all() if option_type == "call" else (steps >= -1e-9).all(), (expiry, option_type)


def test_at_the_money_implied_volatility_tracks_the_vix(opt, spy):
    """Independent check: the at-the-money implied volatility of the expiration nearest 30 days, against Cboe's VIX close of the same
    session, on five dates from calm to crisis. VIX prices the whole smile, so it sits above at-the-money volatility (more so when
    the skew is steep): observed ratios 0.76-0.95."""
    vix = adapters.get("cboe_vx").history("VIX", "bars", "2019-01-01", "2025-06-01")["close"]
    dates = ["2019-02-09", "2020-03-13", "2020-03-16", "2021-06-18", "2025-04-09"]
    chain = opt.chain("SPY", dates)
    assert sorted(set(chain.index.strftime("%Y-%m-%d"))) == dates
    atm_iv, vix_close = [], []
    for ts, snapshot in pairs(chain).groupby("ts"):
        session = spy.index[spy.index <= ts][-1]                 # the 2019 snapshot is stamped Saturday: Friday's close
        spot = spy.at[session, "close_raw"]
        expiry = snapshot.loc[(snapshot["dte_c"] - 30).abs().idxmin(), "expiry"]
        near = snapshot[snapshot["expiry"] == expiry]
        row = near.loc[(near["strike"] - spot).abs().idxmin()]
        assert abs(row["strike"] / spot - 1) < 0.01
        atm_iv.append((row["iv_c"] + row["iv_p"]) / 2 * 100)
        vix_close.append(vix[session])
    ratio = np.array(atm_iv) / np.array(vix_close)
    assert vix_close == pytest.approx([15.72, 57.83, 82.69, 20.70, 33.62])            # public record, incl. the all-time closing high
    assert (ratio > 0.70).all() and (ratio < 1.05).all(), ratio
    assert np.corrcoef(atm_iv, vix_close)[0, 1] > 0.98
    # ... and the snapshot dated D holds the quotes of D's close: parity recovers the same-day close through the crash (+8.5 %, then -10.9 %)
    for date, close in (("2020-03-13", 269.32), ("2020-03-16", 239.85)):
        snap = pairs(chain[chain.index == day(date)])
        snap = snap[snap["dte_c"] < 20]
        row = snap.loc[(snap["mid_c"] - snap["mid_p"]).abs().idxmin()]
        assert row["strike"] + row["mid_c"] - row["mid_p"] == pytest.approx(close, rel=0.006)
        assert spy.at[day(date), "close_raw"] == pytest.approx(close, abs=0.01)


def test_contract_bars_are_honest_and_settle_at_intrinsic_value(opt, verification):
    call = opt.history(CALL, "bars", "2021-06-01", "2021-08-21", "1d")
    put = opt.history(PUT, "bars", "2021-06-01", "2021-08-21", "1d")
    for bars in (call, put):
        assert_canonical_bars(bars, min_rows=3)
        assert bars.attrs["allow_nonpositive"] and list(bars.index) == [day("2021-06-15"), day("2021-06-18"), day("2021-08-20")]
        quoted = bars[~bars["settlement"]]
        assert (quoted["volume"] == 0).all() and (quoted[["open", "high", "low"]].sub(quoted["close"], axis=0) == 0).all().all()    # no invented range
        assert ((quoted["bid"] + quoted["ask"]) / 2 == quoted["close"]).all() and (quoted["bid"] < quoted["ask"]).all()
        assert bars["settlement"].tolist() == [False, False, True]
    assert call.loc[day("2021-06-15"), ["bid", "ask"]].tolist() == [44.07, 44.24]
    # Known expiry: SPY closed at 443.36 on Friday 20 August 2021, so the 382 call settled at 61.36 and the 382 put expired worthless.
    assert call["underlying_close"].iloc[-1] == pytest.approx(443.36) and call["close"].iloc[-1] == pytest.approx(61.36)
    assert put["close"].iloc[-1] == 0.0
    assert intrinsic_value("call", 382, 443.36) == pytest.approx(61.36) and intrinsic_value("put", 382, 443.36) == 0.0
    assert intrinsic_value("put", 450, 443.36) == pytest.approx(6.64) and intrinsic_value("call", 450, 443.36) == 0.0
    quotes = opt.history(CALL, "quotes", "2021-06-01", "2021-08-21", "1d")
    assert len(quotes) == 2 and quotes["dte"].tolist() == [66.0, 63.0] and quotes["delta"].iloc[0] == pytest.approx(0.8645)
    with pytest.raises(ValueError, match="never quoted"):
        opt.fetch("SPY 2021-08-20 C 382.5", DataKind.BARS, None, None, "1d")     # a strike the source never carried: no settlement bar is invented


def test_snapshot_calendar_and_instrument_listing(opt, week):
    june = opt.snapshot_dates("SPY", "2021-06-01", "2021-07-01")
    assert len(june) == 13 and set(week.index) <= set(june) and day("2021-06-14") not in june      # 13 of 22 sessions: Mon/Wed/Fri then
    early = opt.snapshot_dates("SPY", "2019-02-01", "2019-04-01")
    assert len(early) == 8 and early[0] == day("2019-02-09") and (early.day_name() == "Saturday").all()        # weekly, stamped on Saturdays, in 2019
    listed = opt.list_instruments("SPY", "2021-06-18")
    assert len(listed) == 160 and {i.symbol for i in listed} == set(week[week.index == day("2021-06-18")]["symbol"])
    assert all(i.multiplier == 100.0 and i.settlement == "physical" and i.underlying == "SPY" and i.market_type is MarketType.OPTION for i in listed)


def test_latest_snapshot_listing_and_its_real_quote(opt):
    listed = opt.list_instruments()                                          # default: SPY on its most recent snapshot
    assert 100 <= len(listed) <= 400 and len({i.expiry for i in listed}) in (3, 4)
    now = pd.Timestamp.now(tz="UTC")
    assert all(13 <= (day(i.expiry) - now.normalize()).days + 7 and (day(i.expiry) - now).days <= 75 for i in listed)
    quote = opt.live_quote(listed[len(listed) // 2].symbol)
    assert quote["source"] == "eod_snapshot" and 0 <= quote["bid"] <= quote["ask"] and (now - pd.Timestamp(quote["ts"])).days <= 7


def test_paging_past_the_1000_row_limit(opt):
    before = opt.n_queries
    chain = opt.history("SPY", "chain", "2026-11-09", "2026-11-14")          # five daily snapshots: more rows than one query returns
    assert len(chain) > 1000 and chain.index.nunique() == 5
    assert not chain.reset_index().duplicated(["ts", "symbol"]).any()        # pages neither overlap nor skip
    assert (chain.index == day("2026-11-13")).sum() == 210                   # the count measured independently when the source was researched
    assert chain.attrs["manifest"]["cache"] == "hit" or opt.n_queries - before >= 2
    with pytest.raises(ValueError, match="limited to"):
        opt.fetch("SPY", DataKind.CHAIN, day("2021-01-01"), day("2022-01-01"), "1d")    # unbounded pulls are refused, not attempted


def test_strikes_are_in_the_share_units_of_the_quote_date(opt):
    """Apple split 4-for-1 with ex-date 31 August 2020. On Friday 28 August it closed at 499.23 (as traded); Yahoo shows 124.81."""
    assert opt.splits("AAPL")[day("2020-08-31")] == 4.0
    assert opt.underlying_close("AAPL", "2020-08-28")[0] == pytest.approx(499.23, abs=0.01)
    assert opt.underlying_close("AAPL", "2020-08-31")[0] == pytest.approx(129.04, abs=0.01)
    assert opt.underlying_close("AAPL", "2020-08-31", units_as_of="2020-08-28")[0] == pytest.approx(516.16, abs=0.01)   # for a contract last quoted pre-split
    chain = pairs(opt.chain("AAPL", "2020-08-28"))
    row = chain.loc[(chain["mid_c"] - chain["mid_p"]).abs().idxmin()]
    assert 440 < chain["strike"].median() < 560                                        # strikes around 500, not around 125
    assert row["strike"] + row["mid_c"] - row["mid_p"] == pytest.approx(499.23, rel=0.01)    # parity recovers the unadjusted close


def test_instrument_metadata_and_cost_model(opt):
    inst = opt.instrument(CALL)
    assert (inst.market_type, inst.multiplier, inst.expiry, inst.strike, inst.option_type, inst.underlying, inst.settlement, inst.tick_size) == \
           (MarketType.OPTION, 100.0, "2021-08-20", 382.0, "call", "SPY", "physical", 0.01)
    assert inst.meta["exercise"] == "American" and inst.tradable and not opt.instrument("SPY").tradable
    assert parse_symbol(contract_symbol("BRK.B", "2024-03-15", "put", 402.5)) == ("BRK.B", "2024-03-15", "put", 402.5)
    assert contract_symbol("SPY", pd.Timestamp("2021-08-20"), "call", 382.0) == CALL
    for bad in ("SPY 2021-08-20 X 382", "SPY'; DROP TABLE x 2021-08-20 C 1", "spy 2021-08-20 C 382"):
        with pytest.raises(KeyError):
            opt.instrument(bad)
    cost = opt.cost_model(inst)
    assert COMMISSION == 0.65 and cost.fee(5.0, 100.0) == pytest.approx(0.65) and cost.fee(5.0, 1000.0) == pytest.approx(6.50)   # per contract, any premium
    assert cost.sources and "0.65" in cost.notes and cost.half_spread_abs == pytest.approx(0.005)
    quoted = opt.cost_at_quote(inst, 44.07, 44.24)                                    # the real spread of 15 June 2021
    mid = (44.07 + 44.24) / 2
    assert mid * (1 - quoted.execution_frac(price=mid)) == pytest.approx(44.07) and mid * (1 + quoted.execution_frac(price=mid)) == pytest.approx(44.24)


def test_covered_call_cycle_through_the_bar_engine_matches_direct_arithmetic(opt, week, spy):
    """One real cycle. On 18 June 2021 the rule (first expiry >= 21 days out, call nearest 0.30 delta) picks the 16 July 423 call, bid 2.69.
    SPY closed at 431.34 on 16 July, so it was assigned 8.34 in the money: a losing cycle for the option leg."""
    friday = week[week.index == day("2021-06-18")]
    pick = select_contract(friday, "call", 0.30, 21)
    assert (pick["symbol"], pick["bid"], pick["ask"], pick["delta"], pick["dte"]) == ("SPY 2021-07-16 C 423", 2.69, 2.73, 0.2948, 28.0)
    assert select_contract(friday, "call", 0.30, 21, tolerance=0.001) is None        # the sparse grid has no exact 0.30 delta: reported, not forced
    assert select_contract(friday, "put", 0.30, 40)["expiry"] == "2021-08-20" and select_contract(friday, "call", 0.30, 90) is None
    bars = opt.history(pick["symbol"], "bars", "2021-06-01", "2021-07-17", "1d")
    assert list(bars.index) == [day("2021-06-18"), day("2021-07-16")] and bars["close"].tolist() == pytest.approx([2.71, 8.34])   # one quote, then settlement
    assert bars["settlement"].tolist() == [False, True] and bars["underlying_close"].iloc[-1] == pytest.approx(431.34)
    days = spy.index[(spy.index >= day("2021-06-18")) & (spy.index <= day("2021-07-23"))]
    stock, option = "yahoo:SPY", f"dolthub_options:{pick['symbol']}"
    mark = bars["close"].reindex(days)
    mark[(days > day("2021-06-18")) & (days < day("2021-07-16"))] = 2.71              # carried at the entry mid: the source never quotes it again
    prices = pd.DataFrame({stock: spy["close"].reindex(days), option: mark})
    spot = spy.at[day("2021-06-18"), "close_raw"]
    weights = pd.DataFrame(np.nan, index=days, columns=[stock, option])
    weights.loc[day("2021-06-18")] = [1.0, -2.71 / spot]                              # one call per share
    capital = 1_000_000.0
    models = {stock: ZERO, option: opt.cost_at_quote(opt.instrument(pick["symbol"]), 2.69, 2.73)}
    result = run_weights(prices, weights, models, capital=capital, lag=0)
    shares = capital / spot
    assert result.costs["fees"] == pytest.approx(shares / 100 * 0.65, rel=1e-3) and result.costs["fees"] > 15       # $0.65 on each of ~24.1 contracts
    assert result.costs["spread_slippage_impact"] == pytest.approx(shares * 0.02, rel=1e-3)                          # sold at the bid, 2 cents under the mid
    assert result.meta["positions_settled_at_series_end"] == 1
    stock_return = prices[stock].iloc[-1] / prices[stock].iloc[0] - 1
    total = result.equity.iloc[-1] / capital - 1                                      # from the equity curve, so the entry bar's costs are in it
    direct = stock_return + (2.69 - 8.34 - 0.0065) / spot                             # shares kept; premium at the bid in, intrinsic and commission out
    assert total == pytest.approx(direct, abs=2e-5)
    assert total < stock_return - 0.012                                               # the short call gave up about 1.4 % of spot
    free = run_weights(prices, weights, ZERO, capital=capital, lag=0)
    assert free.equity.iloc[-1] / capital - 1 - total == pytest.approx((0.02 + 0.0065) / spot, rel=0.05)    # the spread and the commission, nothing else
