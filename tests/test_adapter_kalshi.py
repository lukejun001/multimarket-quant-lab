"""Kalshi against real history: settled events priced at the real ask, candles, quotes, trades and the fee formula.

Nothing here is mocked. The windows are fixed and historical (served by the API's permanent historical tier).
"""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.kalshi import kalshi_fee
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

EVENTS = ("KXHIGHNY", "events", "2026-03-01", "2026-03-05", "12h")     # identical to verify_spec, so one download serves both
FED_CUT, FED_HOLD = "KXFEDDECISION-25SEP-C25", "KXFEDDECISION-25SEP-H0"
NYC = "KXHIGHNY-26MAR02-B32.5"                                          # "32 to 33 degrees" on 2 March 2026; the high was 33


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("kalshi")


@pytest.fixture(scope="module")
def events(adapter):
    return adapter.history(*EVENTS)


@pytest.fixture(scope="module")
def quotes(adapter, events):
    """Hourly top of book over the whole life of the twelve markets of two event days."""
    two_days = events[events["event_ticker"].isin(["KXHIGHNY-26MAR01", "KXHIGHNY-26MAR02"])]
    assert len(two_days) == 12
    out = {}
    for row in two_days.itertuples():
        day = row.close_ts.floor("D")
        out[row.event_id] = adapter.history(row.event_id, "quotes", day - pd.Timedelta(days=2), day + pd.Timedelta(days=1), "1h")
    return out


def test_verify_fetches_real_events_bars_and_quotes(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    settled, bars, book = result.checks
    assert settled["rows"] == 24                                         # four days x six strike buckets
    assert bars["rows"] == 49 and bars["first_ts"].startswith("2025-08-01") and bars["last_ts"].startswith("2025-09-17T19:01")
    assert book["rows"] == 38 and book["first_ts"].startswith("2026-03-01T16:00") and book["last_ts"].startswith("2026-03-03T05:00")


def test_events_are_priced_at_a_quote_that_existed_at_entry(events, quotes):
    assert len(events) == 24 and events["event_ticker"].nunique() == 4
    assert (events.groupby("event_ticker")["payoff"].sum() == 1.0).all()            # the buckets are mutually exclusive: exactly one pays
    assert set(events["payoff"]) == {0.0, 1.0} and (events["result"].map({"yes": 1.0, "no": 0.0}) == events["payoff"]).all()
    assert (events["entry_ts"] == (events["close_ts"] - pd.Timedelta("12h")).dt.floor("h")).all()
    assert (events["quote_ts"] <= events["entry_ts"]).all() and (events["entry_ts"] < events["close_ts"]).all() and (events["close_ts"] < events["settle_ts"]).all()
    priced = events.dropna(subset=["price"])
    assert len(priced) == 24 and ((priced["price"] > 0) & (priced["price"] < 1)).all() and (priced["price"] == priced["yes_ask"]).all()
    two_sided = events.dropna(subset=["yes_bid", "yes_ask"])
    assert len(two_sided) >= 12 and (two_sided["yes_bid"] < two_sided["yes_ask"]).all()
    assert (two_sided["no_ask"] == 1.0 - two_sided["yes_bid"]).all()
    # Look-ahead guard, checked against the independent full quote history of twelve markets: the entry quote is the
    # last one stamped at or before entry_ts, and the volume / open interest are those known then, not the final ones.
    moved = 0
    for row in events[events["event_id"].isin(list(quotes))].itertuples():
        book = quotes[row.event_id]
        before = book[book.index <= row.entry_ts]
        last = before.iloc[-1]
        assert before.index[-1] == row.quote_ts
        assert last["ask"] == row.price and (last["bid"] == row.yes_bid or (last["bid"] == 0.0 and pd.isna(row.yes_bid)))
        assert row.open_interest == last["open_interest"]
        assert row.volume_24h == pytest.approx(before[before.index > row.entry_ts - pd.Timedelta("24h")]["volume"].sum())
        assert row.volume_24h < row.final_volume
        final = book[book.index <= row.close_ts].iloc[-1]
        moved += int(final["ask"] != last["ask"] or final["bid"] != last["bid"])
    assert moved >= 4                                                     # the book kept moving after entry (6 of 12 here); none of that is in the entry price


def test_quotes_never_cross_and_converge_to_the_settlement_value(events, quotes):
    """Independent check on the bid/ask history: bid <= ask in every candle of every market, a missing candle means an
    unchanged book, and the last quote before the close sits next to the recorded settlement value.
    Measured on 2026-11-20: 12 of 12 markets converged (bid >= 0.90 for the winner, ask <= 0.10 for the losers)."""
    payoff = events.set_index("event_id")["payoff"]
    close = events.set_index("event_id")["close_ts"]
    converged, joins, breaks = 0, 0, 0
    for ticker, book in quotes.items():
        assert len(book) >= 30 and book.index.is_monotonic_increasing
        assert (book["bid"] <= book["ask"]).all() and (book["bid"] >= 0).all() and (book["ask"] <= 1).all()
        assert (book["bid_low"] <= book["bid_high"]).all() and (book["ask_low"] <= book["ask_high"]).all()
        joins += len(book) - 1
        breaks += int(((book["bid_open"].iloc[1:].to_numpy() != book["bid"].iloc[:-1].to_numpy())
                       | (book["ask_open"].iloc[1:].to_numpy() != book["ask"].iloc[:-1].to_numpy())).sum())
        final = book[book.index <= close[ticker]].iloc[-1]
        converged += int(final["bid"] >= 0.90) if payoff[ticker] == 1.0 else int(final["ask"] <= 0.10)
        after = book[book.index > close[ticker]]
        assert len(after) and not after["has_bid"].iloc[-1] and not after["has_ask"].iloc[-1]     # the book is emptied once trading stops
    assert breaks / joins <= 0.01, (breaks, joins)                        # each candle opens where the previous one closed
    assert converged / len(quotes) >= 0.9, f"only {converged} of {len(quotes)} markets converged"


def test_settlements_match_the_public_record(adapter, events):
    # 1. The Federal Reserve cut its target range by 25 bp on 17 September 2025 and held on 30 July 2025.
    cut, hold, july = adapter.instrument(FED_CUT), adapter.instrument(FED_HOLD), adapter.instrument("KXFEDDECISION-25JUL-H0")
    assert (cut.meta["result"], cut.meta["settlement_value"]) == ("yes", 1.0) and cut.expiry.startswith("2025-09-17")
    assert (hold.meta["result"], hold.meta["settlement_value"]) == ("no", 0.0)
    assert (july.meta["result"], july.meta["settlement_value"]) == ("yes", 1.0) and july.expiry.startswith("2025-07-30")
    # 2. New York's daily high: Kalshi's recorded expiration value against NOAA's own Central Park record (ACIS web service).
    days = pd.to_datetime(events["event_ticker"].str.split("-").str[1], format="%y%b%d")
    noaa = http.get_json("https://data.rcc-acis.org/StnData", params={"sid": "NYC", "sdate": str(days.min().date()), "edate": str(days.max().date()),
                                                                     "elems": "maxt", "output": "json"})
    assert noaa["meta"]["name"] == "NY CITY CENTRAL PARK"
    official = {pd.Timestamp(day): float(high) for day, high in noaa["data"]}
    assert len(official) == 4
    for row, day in zip(events.itertuples(), days):
        high = official[day]
        assert float(row.expiration_value) == high, (row.event_id, row.expiration_value, high)
        wins = {"greater": high > row.floor_strike, "less": high < row.cap_strike, "between": row.floor_strike <= high <= row.cap_strike}[row.strike_type]
        assert row.payoff == float(wins), (row.event_id, high)


def test_bars_are_canonical_complete_and_end_at_the_settlement_value(adapter):
    df = adapter.history(FED_CUT, "bars", "2025-08-01", "2025-09-19", "1d")
    assert_canonical_bars(df, min_rows=49)
    traded, last = df[~df["is_settlement"]], df.iloc[-1]
    assert len(traded) == 48 and (traded.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()      # every day 1 Aug - 17 Sep, no gaps
    assert traded.index[0] == pd.Timestamp("2025-08-01", tz="UTC") and traded.index[-1] == pd.Timestamp("2025-09-17", tz="UTC")
    assert (traded["volume"] > 0).all() and ((traded["close"] > 0) & (traded["close"] < 1)).all()
    assert last["is_settlement"] and last["close"] == 1.0 and last["volume"] == 0.0 and df.index[-1] > pd.Timestamp("2025-09-17T17:55", tz="UTC")
    assert traded["close"].iloc[-1] >= 0.9                                # the market had priced the cut before it was announced
    lost = adapter.history(FED_HOLD, "bars", "2025-08-01", "2025-09-19", "1d")
    assert lost["is_settlement"].iloc[-1] and lost["close"].iloc[-1] == 0.0 and lost.attrs.get("allow_nonpositive")
    assert (lost["close"].iloc[:-1] > 0).all() and lost["close"].iloc[-2] <= 0.1


def test_hourly_bars_agree_with_the_trade_tape(adapter):
    """Two different endpoints: a candle's volume and range must equal what the individual trades in that hour add up to."""
    window = ("2026-03-02T14:00", "2026-03-02T19:00")
    bars = adapter.history(NYC, "bars", *window, "1h")
    tape = adapter.history(NYC, "trades", *window, "native")
    assert len(bars) == 5 and (bars.index.to_series().diff().dropna() == pd.Timedelta("1h")).all() and not bars["is_settlement"].any()
    assert tape["fills"].sum() == 792 and (tape["side"].isin(["yes", "no"])).all() and ((tape["price"] > 0) & (tape["price"] < 1)).all()
    hourly = tape.groupby(tape.index.floor("h"))
    assert (hourly["size"].sum() == bars["volume"]).all() and bars["volume"].tolist() == [2109.0, 2369.0, 1112.0, 2117.0, 2750.0]
    assert (hourly["price_max"].max() == bars["high"]).all() and (hourly["price_min"].min() == bars["low"]).all()


def test_instrument_metadata_and_fee_formula(adapter):
    inst = adapter.instrument(NYC)
    assert (inst.market_type.value, inst.settlement, inst.quote, inst.multiplier, inst.tick_size) == ("prediction_market", "binary", "USD", 1.0, 0.01)
    assert inst.strike == 32.0 and inst.expiry == "2026-03-03T04:59:00Z" and inst.underlying == "KXHIGHNY"
    meta = inst.meta
    assert (meta["event_ticker"], meta["series_ticker"], meta["strike_type"], meta["cap_strike"]) == ("KXHIGHNY-26MAR02", "KXHIGHNY", "between", 33)
    assert (meta["result"], meta["settlement_value"], meta["expiration_value"]) == ("yes", 1.0, "33.00")
    assert meta["open_time"] == "2026-03-01T15:00:00Z" and meta["settlement_ts"].startswith("2026-03-03T13:01") and "Will the" in meta["title"]
    assert (meta["fee_type"], meta["fee_multiplier"]) == ("quadratic", 1)
    assert adapter.instrument(FED_CUT).meta["fee_type"] == "quadratic_with_maker_fees"
    cost = adapter.cost_model(inst)
    assert cost.fee_fn and cost.half_spread_bps == 0.0 and 0 < cost.max_participation <= 0.1 and any("kalshi.com" in s for s in cost.sources)
    assert cost.fee(0.5, 100) == 1.75                                     # 0.07 x 100 x 0.25: exactly 175 cents, not 176 from float noise
    assert cost.fee(0.5, 1) == 0.02 and cost.fee(0.9, 100) == 0.63 and cost.fee(0.9, 100) == cost.fee(0.1, 100)
    assert kalshi_fee(0.055, 1, precision=1e-6) == 0.003639               # the worked example on Kalshi's own fee-rounding page
    assert kalshi_fee(0.5, 100, maker_share=0.25) == 0.44                 # maker: a quarter of the taker fee, rounded up


def test_listing_by_event_and_the_live_book(adapter):
    day = adapter.list_instruments(event_ticker="KXHIGHNY-26MAR02", status="settled")
    assert len(day) == 6 and {i.meta["result"] for i in day} == {"yes", "no"} and sum(i.meta["settlement_value"] for i in day) == 1.0
    assert all(i.symbol.startswith("KXHIGHNY-26MAR02-") and i.settlement == "binary" for i in day)
    open_now = adapter.list_instruments(series_ticker="KXHIGHNY", status="open")
    assert open_now and all(i.meta["result"] is None and i.meta["status"] == "active" for i in open_now)
    book = adapter.live_quote(open_now[0].symbol)
    assert book["source"] == "book" and 0.0 <= book["bid"] <= book["ask"] <= 1.0


def test_backtest_on_real_asks_charges_the_real_fee(adapter, events):
    cost = adapter.series_cost_model("KXHIGHNY")
    bets = events[(events["yes_ask"] >= 0.05) & (events["yes_ask"] <= 0.95)].assign(side=1)
    bets = bets.assign(max_stake=cost.max_participation * bets["volume_24h"] * bets["price"])
    net = run_bets(bets, cost, capital=10_000.0, stake_frac=0.01)
    free = run_bets(bets, ZERO, capital=10_000.0, stake_frac=0.01)
    assert net.engine == "event" and net.n_trades == len(bets) >= 8 and net.metrics["n_periods"] > 0
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] == 0.0      # the ask IS the fill: nothing is added on top
    assert net.metrics["final_bankroll"] < free.metrics["final_bankroll"]
    trades = net.trades
    assert (trades["fill"] == trades["price"]).all()
    assert all(t.fee == kalshi_fee(t.fill, t.units) for t in trades.itertuples())
    assert trades["pnl"].sum() == pytest.approx((trades["units"] * (trades["payoff"] - trades["fill"]) - trades["fee"]).sum())
