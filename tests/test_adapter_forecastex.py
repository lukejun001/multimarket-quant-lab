"""ForecastEx event contracts against the exchange's real daily files. Nothing here is mocked."""
import io

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.http import http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

BARS = ("FF_091924_4.875", "bars", "2024-08-19", "2024-09-20", "1d")     # same windows as verify_spec: the day files are
EVENTS = ("FF", "events", "2024-09-01", "2024-11-10")                     # downloaded once per test run


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("forecastex")


def test_verify_fetches_real_files(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    bars, events = result.checks
    assert bars["rows"] == 20 and bars["first_ts"].startswith("2024-08-19") and bars["last_ts"].startswith("2024-09-18")
    assert events["rows"] == 16                                  # 8 priced Fed-funds contracts x 2 sides, September and November 2024


def test_bars_are_canonical_real_trading_days_ending_at_settlement(adapter):
    yes = adapter.history(*BARS)
    assert_canonical_bars(yes, min_rows=20)
    assert len(yes) == 20 and yes.index[0] == pd.Timestamp("2024-08-19", tz="UTC") and yes.index[-1] == pd.Timestamp("2024-09-18", tz="UTC")
    live = yes[~yes["settled"]]
    assert (live["volume"] > 0).all()                            # untraded (carried-forward) days are gaps, never bars
    assert not {pd.Timestamp("2024-08-31", tz="UTC"), pd.Timestamp("2024-09-01", tz="UTC")} & set(yes.index)     # a weekend with no match
    assert ((live[["open", "high", "low", "close"]] * 100).round(6) % 1 == 0).all().all()       # $0.01 price increment
    assert live[["open", "high", "low", "close"]].min().min() >= 0.01 and live[["open", "high", "low", "close"]].max().max() <= 0.99
    last = yes.iloc[-1]
    assert last["settled"] and last["settlement_price"] == 0.0 and last["close"] == pytest.approx(1e-4) and last["open_interest"] == 0


def test_yes_and_no_prices_are_consistent(adapter):
    """YES and NO are separate books. Until 2026-05 every matched pair cost $1.01, so closes sum to 1.01 (one tick over 1)."""
    yes, no = adapter.history(*BARS), adapter.history("FF_091924_4.875-NO", *BARS[1:])
    assert list(yes.index) == list(no.index) and (yes["volume"] == no["volume"]).all() and (yes["open_interest"] == no["open_interest"]).all()
    total = (yes["close"] + no["close"])[~yes["settled"]].round(4)
    assert (total == 1.01).all(), total
    assert ((yes["vwap"] + no["vwap"])[~yes["settled"]].sub(1.01).abs() <= 0.0101).all()       # vwaps are rounded to the cent
    assert no["settlement_price"].iloc[-1] == 1.0 and no["close"].iloc[-1] == 1.0 and yes["settlement_price"].iloc[-1] == 0.0
    events = adapter.history(*EVENTS)
    assert ((events["price"] + events["price_other_side"]).round(4) == 1.01).all()


def test_bar_matches_the_exchanges_matched_pair_tape(adapter):
    """The daily OHLCV must be what the exchange's separate tape of matched pairs says happened that trading day."""
    bar = adapter.history(*BARS).loc[pd.Timestamp("2024-09-17", tz="UTC")]
    tape = pd.read_csv(io.BytesIO(http.get_bytes("https://forecastex-public-data.s3.amazonaws.com/pairs/pairs_20240917.csv")))
    pairs = tape[tape["event_contract"] == "FF_091924_4.875"].sort_values("pair_time")
    assert len(pairs) == 46 and pairs["quantity"].sum() == bar["volume"] == 3858
    assert (pairs["yes_price"].iloc[0], pairs["yes_price"].max(), pairs["yes_price"].min(), pairs["yes_price"].iloc[-1]) == \
        (bar["open"], bar["high"], bar["low"], bar["close"]) == (0.72, 0.74, 0.51, 0.62)
    assert (pairs["yes_price"] * pairs["quantity"]).sum() / pairs["quantity"].sum() == pytest.approx(bar["vwap"], abs=0.005)
    assert ((pairs["yes_price"] + pairs["no_price"]).round(2) == 1.01).all()


def test_fed_funds_contracts_settle_as_the_fed_published(adapter):
    """Independent check. 'Will the Fed funds target rate be set above X at the FOMC meeting?' resolves on the midpoint of
    the target range. The Fed cut to 4.75-5.00 % on 2024-09-18 and to 4.50-4.75 % on 2024-11-07 (FRED DFEDTARU / DFEDTARL)."""
    def fred(series):
        text = http.get_text("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series, "cosd": "2024-09-01", "coed": "2024-11-30"})
        return pd.read_csv(io.StringIO(text), index_col=0).iloc[:, 0]
    upper, lower = fred("DFEDTARU"), fred("DFEDTARL")
    midpoint = {"091924": (upper["2024-09-19"] + lower["2024-09-19"]) / 2, "110824": (upper["2024-11-08"] + lower["2024-11-08"]) / 2}
    assert midpoint == {"091924": 4.875, "110824": 4.625}
    events = adapter.history(*EVENTS)
    yes = events[events["side_name"] == "YES"].set_index("contract")
    assert len(yes) == 8 and set(yes["expiry_code"]) == set(midpoint)
    for contract, row in yes.iterrows():
        expected = 1.0 if midpoint[row["expiry_code"]] > float(row["threshold"]) else 0.0
        assert row["payoff"] == expected, (contract, row["payoff"], expected)
    assert yes.loc["FF_110824_4.375", "payoff"] == 1.0 and yes.loc["FF_110824_4.625", "payoff"] == 0.0
    assert yes.loc["FF_091924_4.875", "payoff"] == 0.0 and yes.loc["FF_091924_4.875", "price"] == 0.89    # the 50 bp cut was a surprise a week out
    no = events[events["side_name"] == "NO"].set_index("contract")
    assert (no["payoff"] == 1.0 - yes["payoff"].reindex(no.index)).all()


def test_events_have_entry_before_settlement_at_the_documented_horizon(adapter):
    events = adapter.history(*EVENTS)
    assert {"event_id", "entry_ts", "settle_ts", "price", "payoff"} <= set(events.columns) and events["event_id"].is_unique
    assert ((events["price"] > 0) & (events["price"] < 1)).all() and events["payoff"].isin([0.0, 1.0]).all()
    assert (events["horizon_days"] == 7).all()
    assert ((pd.to_datetime(events["settle_file"]) - pd.to_datetime(events["entry_file"])).dt.days == 7).all()
    lead = pd.to_datetime(events["settle_ts"], utc=True) - pd.to_datetime(events["entry_ts"], utc=True)
    assert (lead > pd.Timedelta(days=6)).all() and (lead < pd.Timedelta(days=8)).all()
    assert set(events["settle_file"]) == {"2024-09-18", "2024-11-07"}


def test_instrument_metadata_and_cost_model_are_real(adapter):
    inst = adapter.instrument("FF_091924_4.875-NO")
    assert inst.market_type.value == "prediction_market" and inst.settlement == "binary" and inst.tick_size == 0.01
    assert inst.expiry.startswith("2024-09-18T13:00") and inst.strike == 4.875 and inst.underlying == "FF"
    assert inst.meta["side"] == "NO" and inst.meta["settled"] and inst.meta["yes_outcome"] == 0.0 and inst.meta["payoff"] == 1.0
    old = adapter.cost_model(inst)
    assert inst.meta["fee_regime"] == "fee_inside_price" and old.fee_per_unit == 0.0 and old.half_spread_bps > 0 and len(old.sources) >= 3
    listed = adapter.list_instruments()                           # the most-traded contracts in the latest published file
    assert 1 <= len(listed) <= 25 and all(i.settlement == "binary" and i.expiry for i in listed)
    now = adapter.cost_model(listed[0])
    assert listed[0].meta["fee_regime"] == "explicit_fee" and now.fee_per_unit == 0.01 and now.fee(0.5, 100) == pytest.approx(1.0)
    assert 0 < now.max_participation <= 0.1 and "no selling" in now.notes


def test_bets_on_settled_contracts_are_charged_costs(adapter):
    events = adapter.history(*EVENTS)
    bets = events[events["price"] >= 0.80].assign(side=1)
    assert len(bets) == 8
    model = adapter.cost_model(adapter.instrument("FF_091924_4.875"))
    net, free = run_bets(bets, model, stake_frac=0.02), run_bets(bets, ZERO, stake_frac=0.02)
    assert net.n_trades == 8 and net.metrics["n_periods"] > 0 and net.costs["spread_slippage_impact"] > 0
    assert net.equity.iloc[-1] < free.equity.iloc[-1]
    lost = net.trades[net.trades["payoff"] == 0.0]
    assert list(lost["event_id"]) == ["FF_091924_4.875-YES"] and lost["pnl"].iloc[0] == pytest.approx(-lost["risk"].iloc[0])
    current = model.with_(fee_per_unit=0.01)                      # today's explicit $0.01 per contract
    assert run_bets(bets, current, stake_frac=0.02).costs["fees"] > 0
