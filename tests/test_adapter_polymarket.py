"""Polymarket against real public data: built bars, settlement, settled events, fees. Nothing here is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.polymarket import DEFAULT_FEE_RATE, FEE_COEFFICIENTS, fee_model
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.types import DataKind
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

# "Will Donald Trump win the 2024 US Presidential Election?" — he did; the market closed 2024-11-06 15:17:41 UTC.
TRUMP_YES = "21742633143463906290569050155826241533067272736897614950488156847949938836455"
TRUMP_NO = "48331043336612883890938759509493159234755048973500640148014422747788308965732"
ELECTION_EVENTS = ("politics@v20000000", "events", "2024-11-04", "2024-11-06", "1d")
OHLC = ["open", "high", "low", "close"]


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("polymarket")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    daily, hourly, events = result.checks
    assert daily["rows"] == 308 and daily["first_ts"].startswith("2024-01-05") and daily["last_ts"].startswith("2024-11-07")
    assert hourly["rows"] == 137 and hourly["first_ts"].startswith("2024-11-01T00") and hourly["last_ts"].startswith("2024-11-06T16")
    assert events["rows"] == 64 and events["first_ts"].startswith("2024-11-03") and events["last_ts"].startswith("2024-11-04")


def test_daily_bars_are_canonical_complete_and_end_on_the_settlement_bar(adapter):
    df = adapter.history(TRUMP_YES, "bars", "2024-01-01", "2024-11-10", "1d")
    assert_canonical_bars(df, min_rows=300)
    assert df.index[0] == utc("2024-01-05")                                                      # the market's first full day
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()                   # no missing day in ten months
    traded, last = df[~df["settlement"]], df.iloc[-1]
    assert df["settlement"].sum() == 1 and last["settlement"] and last.name == utc("2024-11-07")
    assert last["open"] == last["high"] == last["low"] == last["close"] == 1.0 and last["samples"] == 0
    assert ((traded[OHLC] > 0) & (traded[OHLC] < 1)).all().all()
    assert (df["volume"] == 0.0).all() and traded["samples"].between(16, 25).all() and (traded["samples"] >= 23).mean() > 0.99   # hourly samples
    before = adapter.history(TRUMP_YES, "bars", "2024-10-01", "2024-11-01", "1d")               # end is exclusive; no settlement bar yet
    assert len(before) == 31 and not before["settlement"].any() and before.index[-1] == utc("2024-10-31")


def test_the_2024_election_market_matches_the_known_history(adapter):
    """Independent facts: Trump won; the market had him near 70 % after the 13 July shooting, behind Harris in mid-August,
    about two in three at the end of October and just under 60 % on election eve."""
    close = adapter.history(TRUMP_YES, "bars", "2024-01-01", "2024-11-10", "1d")["close"]
    assert close.iloc[-1] == 1.0
    assert 0.65 < close[utc("2024-07-16")] < 0.75 and 0.40 < close[utc("2024-08-15")] < 0.50
    assert 0.60 < close[utc("2024-10-30")] < 0.70 and 0.54 < close[utc("2024-11-04")] < 0.64
    assert close[utc("2024-11-05")] < 0.70 and close[utc("2024-11-06")] > 0.99                   # decided overnight on 5-6 November
    # The losing token is fetched separately: minute bars, its 0.0 settlement, and YES + NO = 1 minute by minute.
    no = adapter.history(TRUMP_NO, "bars", "2024-11-06", "2024-11-07", "1m")
    yes = adapter.history(TRUMP_YES, "bars", "2024-11-06", "2024-11-07", "1m")
    assert no.attrs["allow_nonpositive"] and no["settlement"].iloc[-1] and no["close"].iloc[-1] == 0.0
    assert no.index[-1] == yes.index[-1] == utc("2024-11-06 15:18")                              # first minute after the 15:17:41 close
    both = pd.concat([yes["close"], no["close"]], axis=1, keys=["yes", "no"], sort=True).dropna().iloc[:-1]
    assert len(both) > 900 and ((both["yes"] + both["no"] - 1.0).abs() < 0.005).all()
    assert (no["samples"].iloc[:-1] == 1).all() and (no["open"] == no["close"]).all()            # a 1m bar is one sample


def test_bars_agree_with_the_venues_other_price_route(adapter):
    """The data host's `/v2/prices-history` is a different service (12-hour buckets). Same token, same instants."""
    raw = adapter.http.get_json("https://data-api.polymarket.com/v2/prices-history", params={"token_id": TRUMP_YES, "interval": "max"})["data"]
    theirs = pd.Series({pd.Timestamp(r["timestamp"], unit="s", tz="UTC"): float(r["price"]) for r in raw})
    assert theirs.iloc[-1] == 1.0                                                                # that route also records the settlement
    ours = adapter.history(TRUMP_YES, "bars", "2024-01-01", "2024-11-10", "1d")
    ours = ours.loc[~ours["settlement"], "open"]                                                 # our open = the sample at 00:00 UTC
    joined = pd.concat([ours, theirs], axis=1, keys=["clob", "data_host"], sort=True).dropna()
    share = float(((joined["clob"] - joined["data_host"]).abs() < 0.01).mean())
    print(f"daily opens within 1c of the data host: {share:.1%} of {len(joined)} days")
    assert len(joined) >= 300 and share > 0.98, joined


def test_last_price_before_resolution_is_on_the_winning_side(adapter):
    """For resolved markets, the last sampled price before the close should already point at the recorded payoff."""
    instruments = adapter.list_instruments(closed=True, start="2025-03-01", end="2025-03-08", min_volume=500_000, limit=None)
    first_tokens = [i for i in instruments[::2] if i.meta["payoff"] in (0.0, 1.0)][:24]
    assert len(first_tokens) == 24 and all(i.settlement == "binary" and i.meta["resolved"] for i in first_tokens)
    agree, checked = 0, 0
    for inst in first_tokens:
        closed = pd.Timestamp(inst.meta["closed_time"])
        bars = adapter.fetch(inst.symbol, DataKind.BARS, closed - pd.Timedelta(hours=3), closed + pd.Timedelta(minutes=5), "1m")
        traded = bars[~bars["settlement"]]
        if traded.empty:
            continue
        assert bars["settlement"].iloc[-1] and bars["close"].iloc[-1] == inst.meta["payoff"] and traded.index[-1] <= closed
        checked += 1
        agree += int((traded["close"].iloc[-1] > 0.5) == (inst.meta["payoff"] == 1.0))
    share = agree / checked
    print(f"last price on the winning side: {agree}/{checked} = {share:.1%}")
    assert checked >= 20 and share >= 0.9


def test_settled_events_have_observable_entry_prices_and_real_payoffs(adapter):
    events = adapter.history(*ELECTION_EVENTS)
    assert len(events) == 64 and events["event_id"].nunique() == 32 and events["symbol"].is_unique
    assert events["price"].between(0, 1, inclusive="neither").all() and events["payoff"].isin([0.0, 1.0]).all()
    # No look-ahead: the price was sampled at entry_ts, at most an hour before (and never after) 24 hours ahead of the schedule.
    lead = events["scheduled_ts"] - events["entry_ts"]
    assert (lead >= pd.Timedelta(hours=24)).all() and (lead <= pd.Timedelta(hours=25)).all() and (events["entry_ts"] < events["settle_ts"]).all()
    pairs = events.groupby("event_id").agg(price=("price", "sum"), payoff=("payoff", "sum"))
    assert ((pairs["price"] - 1.0).abs() < 0.01).all() and (pairs["payoff"] == 1.0).all()        # the two tokens are complements
    trump = events[events["symbol"] == TRUMP_YES].iloc[0]
    assert trump["payoff"] == 1.0 and 0.54 < trump["price"] < 0.64 and trump["outcome"] == "Yes"
    assert trump["entry_ts"] == utc("2024-11-04 11:59:02") and trump["settle_ts"] == utc("2024-11-06 15:17:41")
    assert trump["volume"] > 1.5e9 and trump["max_stake"] == 1000.0 and events.attrs["selection"]["closed_before_entry"] == 2
    # The same price is in the minute bars at that instant.
    minute = adapter.history(TRUMP_YES, "bars", "2024-11-04 11:00", "2024-11-04 12:00", "1m")
    assert minute["close"].iloc[-1] == trump["price"] and len(minute) == 60


def test_instrument_metadata_fees_and_live_book(adapter):
    inst = adapter.instrument(TRUMP_YES)
    assert inst.market_type.value == "prediction_market" and inst.settlement == "binary" and inst.tick_size == 0.001
    assert inst.meta["question"].startswith("Will Donald Trump win the 2024") and inst.meta["outcome"] == "Yes" and inst.meta["payoff"] == 1.0
    assert inst.meta["neg_risk"] and inst.meta["resolved"] and inst.meta["min_order_size"] == 5 and inst.meta["other_token"] == TRUMP_NO
    assert inst.meta["condition_id"] == "0xdd22472e552920b8438158ea7238bfadfa4f736aa4cee91a6b86c39ead110917" and inst.expiry.startswith("2024-11-05")
    cost = adapter.cost_model(inst)                    # resolved before fees existed: today's top coefficient is charged
    assert cost.fee(0.50, 100) == pytest.approx(1.25) and cost.fee(0.30, 100) == pytest.approx(1.05)   # the published 0.05 table
    assert cost.fee(0.70, 100) == cost.fee(0.30, 100) and cost.fee(0.001, 1) == pytest.approx(0.00005)
    assert cost.half_spread_abs == 0.005 and 0 < cost.max_participation <= 0.05 and any("docs.polymarket.com" in s for s in cost.sources)
    assert DEFAULT_FEE_RATE == max(FEE_COEFFICIENTS.values()) and FEE_COEFFICIENTS["geopolitics"] == 0.0
    live = adapter.list_instruments(limit=5)           # the five live binary markets with the most 24-hour volume
    assert len(live) == 10 and all(not i.meta["closed"] and i.meta["payoff"] is None and i.tick_size for i in live)
    rates = {i.meta["fee_rate"] for i in live if i.meta["fee_rate"] is not None}
    assert rates <= set(FEE_COEFFICIENTS.values())     # every live coefficient is one from the published table
    charged = next((i for i in live if i.meta["fee_rate"]), None)
    if charged is not None:
        assert adapter.cost_model(charged).fee(0.5, 100) == pytest.approx(25 * charged.meta["fee_rate"])
    book = adapter.live_quote(live[0].symbol)
    assert book["source"] == "book" and 0 < book["bid"] < book["ask"] < 1


def test_bets_on_real_settled_events_pay_fees_and_spread(adapter):
    events = adapter.history(*ELECTION_EVENTS)
    bets = events[events["price"].between(0.05, 0.95)].assign(side=1).reset_index(drop=True)
    net = run_bets(bets, fee_model(), capital=10_000.0, stake_frac=0.02)
    free = run_bets(bets, ZERO, capital=10_000.0, stake_frac=0.02)
    assert net.n_trades == len(bets) >= 6 and net.metrics["n_periods"] > 0
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0
    assert net.metrics["final_bankroll"] < free.metrics["final_bankroll"]
    trade = net.trades.iloc[0]
    assert trade["fee"] == pytest.approx(round(trade["units"] * 0.05 * trade["fill"] * (1 - trade["fill"]), 5))
    assert trade["fill"] == pytest.approx(trade["price"] * 1.005 + 0.005)                        # half a cent of spread + 0.5 % slippage
    assert set(net.trades["payoff"]) <= {0.0, 1.0} and (net.trades["risk"] <= 200.0 + 1e-9).all()
