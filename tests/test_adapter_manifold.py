"""Manifold Markets (play money) against the real public API. Nothing here is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

MARKET = "jLe53Wo2iIAgqUcSVtkY"                                   # "Will Twitch Prime be Gone in One Year?" — resolved NO on 2024-06-08
BARS = (MARKET, "bars", "2023-06-01", "2024-07-01", "1d")         # same requests as verify_spec, so each is fetched once per run
EVENTS = ("resolved@24+50", "events", "2023-06-01", "2023-06-08")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("manifold")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    bars, events = result.checks
    assert bars["rows"] == 56 and bars["first_ts"].startswith("2023-06-07") and bars["last_ts"].startswith("2024-06-08")
    assert 40 <= events["rows"] <= 60                             # a live listing: a market created that week can still resolve and join


def test_bars_are_the_bet_tape_and_end_at_the_resolution(adapter):
    df = adapter.history(*BARS)
    assert_canonical_bars(df, min_rows=56)
    assert len(df) == 56 and (df.index == df.index.floor("D")).all()
    assert ((df[["open", "high", "low", "close"]] > 0) & (df[["open", "high", "low", "close"]] <= 1)).all().all()   # probabilities
    live = df[~df["settled"]]
    assert (live["bets"] >= 1).all() and (live["volume"] > 0).all() and (live["mana"] > 0).all()                    # no bar without a real bet
    assert df["open"].iloc[0] == 0.5                              # the market opened at 50 %: the first bet's probBefore
    # The price only moves when someone bets, so each bar must open where the previous one closed, however long the gap.
    assert (live["open"].iloc[1:].to_numpy() == pytest.approx(live["close"].iloc[:-1].to_numpy(), abs=1e-9))
    assert df.index.to_series().diff().max() > pd.Timedelta(days=7)                                                 # quiet weeks stay gaps
    last = df.iloc[-1]
    assert last["settled"] and last["settlement_price"] == 0.0 and last["close"] == pytest.approx(1e-4) and not df["settled"].iloc[:-1].any()
    assert df["fees_mana"].iloc[:10].sum() == 0 and df["fees_mana"].sum() > 0     # no fees in 2023; the 2024 taker fee shows up in the tape


def test_bars_agree_with_the_venues_own_market_record(adapter):
    """Independent endpoint: the market object reports total volume, resolution and close; the bet tape must add up to it."""
    market = http.get_json(f"https://api.manifold.markets/v0/market/{MARKET}")
    df = adapter.history(*BARS)
    assert market["resolution"] == "NO" and market["isResolved"] and market["outcomeType"] == "BINARY" and market["token"] == "MANA"
    assert 0.8 < df["mana"].sum() / market["volume"] < 1.05, (df["mana"].sum(), market["volume"])
    assert pd.Timestamp(market["resolutionTime"], unit="ms", tz="UTC").floor("D") == df.index[-1]
    assert df["close"].iloc[-2] == pytest.approx(market["probability"], abs=0.005)        # final pre-resolution probability, about 1.3 %
    inst = adapter.instrument(MARKET)
    assert inst.meta["resolution"] == "NO" and inst.meta["payoff"] == 0.0 and not inst.meta["void"] and inst.meta["play_money"]
    assert inst.settlement == "binary" and inst.quote == "MANA" and inst.expiry.startswith("2024-06-08") and "Twitch Prime" in inst.name
    assert inst.meta["unique_bettors"] == market["uniqueBettorCount"] >= 60 and inst.meta["volume"] == market["volume"]


def test_events_settle_correctly_including_partial_and_cancelled(adapter):
    events = adapter.history(*EVENTS)
    assert {"event_id", "entry_ts", "settle_ts", "price", "payoff"} <= set(events.columns) and events["event_id"].is_unique
    assert ((events["price"] > 0) & (events["price"] < 1)).all() and (events["unique_bettors"] >= 50).all()
    created = pd.to_datetime(events["created_ts"], utc=True)
    assert (created >= pd.Timestamp("2023-06-01", tz="UTC")).all() and (created < pd.Timestamp("2023-06-08", tz="UTC")).all()
    entry, settle, close = (pd.to_datetime(events[c], utc=True) for c in ("entry_ts", "settle_ts", "close_ts"))
    assert ((close - entry) == pd.Timedelta(hours=24)).all() and (settle >= close).all() and (entry > created).all()
    assert (pd.to_datetime(events["price_bet_ts"], utc=True) <= entry).all()               # the price was observable at entry
    yes, no = events[events["resolution"] == "YES"], events[events["resolution"] == "NO"]
    assert len(yes) >= 10 and len(no) >= 10 and (yes["payoff"] == 1.0).all() and (no["payoff"] == 0.0).all()
    partial, void = events[events["resolution"] == "MKT"], events[events["resolution"] == "CANCEL"]
    assert len(partial) >= 1 and (partial["payoff"] == partial["resolution_probability"]).all() and partial["payoff"].between(0, 1).all()
    assert len(void) >= 1 and void["void"].all() and (void["payoff"] == void["price"]).all() and not events.loc[events["resolution"] != "CANCEL", "void"].any()


def test_calibration_sanity(adapter):
    """Independent check: a forecasting market is only real if its prices mean something. Markets priced above 90 % a day
    before close must resolve YES far more often than markets priced below 10 %."""
    events = adapter.history(*EVENTS)
    decided = events[events["resolution"].isin(["YES", "NO"])]
    high, low = decided[decided["price"] > 0.9], decided[decided["price"] < 0.1]
    assert len(high) >= 3 and len(low) >= 10, (len(high), len(low))
    assert high["payoff"].mean() >= 0.8 and low["payoff"].mean() <= 0.2
    assert ((decided["price"] - decided["payoff"]) ** 2).mean() < 0.2                      # Brier score well under the 0.25 of a coin flip


def test_cost_model_listing_and_live_probability(adapter):
    inst = adapter.instrument(MARKET)
    cost = adapter.cost_model(inst)
    assert cost.fee_bps == 0.0 and cost.slippage_bps == 250.0 and cost.execution_frac() == pytest.approx(0.025) and len(cost.sources) >= 3
    assert "play-money" in cost.notes and "ASSUMPTION".lower() in cost.notes.lower()
    y = n = 1000.0                                                # the AMM formula behind the slippage number, p = 0.5
    stake = 0.05 * y
    shares = y + stake - y * n / (n + stake)
    assert stake / shares / 0.5 - 1 == pytest.approx(0.0244, abs=0.001)
    listed = adapter.list_instruments(filter="open", limit=5)
    assert 1 <= len(listed) <= 5 and all(not i.meta["is_resolved"] and i.settlement == "binary" and i.meta["unique_bettors"] for i in listed)
    quote = adapter.live_quote(listed[0].symbol)
    assert quote["source"] == "amm" and 0 < quote["bid"] == quote["ask"] < 1
    with pytest.raises(ValueError, match="resolved"):
        adapter.fetch("everything", "events", None, None, "1d")


def test_bets_on_resolved_markets_are_charged_slippage_and_voids_refund(adapter):
    events = adapter.history(*EVENTS)
    bets = events.assign(side=1)                                  # buy YES in every market, including the cancelled one
    model = adapter.cost_model(adapter.instrument(MARKET))
    net, free = run_bets(bets, model, stake_frac=0.01), run_bets(bets, ZERO, stake_frac=0.01)
    assert net.n_trades == len(events) and net.metrics["n_periods"] > 0
    assert net.costs["spread_slippage_impact"] > 0 and net.costs["fees"] == 0 and net.equity.iloc[-1] < free.equity.iloc[-1]
    assert (net.trades["risk"] <= net.trades["event_id"].map(events.set_index("event_id")["max_stake"]) + 1e-9).all()    # liquidity cap respected
    void_ids = set(events.loc[events["void"], "event_id"])
    refunded = free.trades[free.trades["event_id"].isin(void_ids)]
    assert len(refunded) >= 1 and refunded["pnl"].abs().max() < 1e-9                       # a cancelled market returns the stake
    slipped = net.trades[net.trades["event_id"].isin(void_ids)]
    assert (slipped["pnl"] < 0).all() and (slipped["pnl"] > -0.03 * slipped["risk"]).all()  # ... less the price impact paid getting in
