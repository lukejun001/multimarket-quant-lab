"""Betfair starting prices (ANZ racing, Betfair hub files) against real history. Nothing here is mocked.

The independent checks come from how an exchange works rather than from a second vendor (Betfair's own BSP files
answer 403 from the US): the win book has to sum to about 1, exactly one runner wins unless there is a dead heat,
backing the whole field in proportion returns about nothing, and one famous race is checked against the public result.
"""
import runpy
from pathlib import Path

import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.betfair_bsp import market_base_rate, venue_key
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.types import MarketType

pytestmark = pytest.mark.live

WINDOW = ("2024-11-01", "2024-12-01")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("betfair_bsp")


@pytest.fixture(scope="module")
def win(adapter):
    return adapter.history("ANZ_Thoroughbreds.WIN", "events", *WINDOW, "native")


@pytest.fixture(scope="module")
def place(adapter):
    return adapter.history("ANZ_Thoroughbreds.PLACE", "events", *WINDOW, "native")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    thoroughbred, greyhound, harness_place = result.checks
    assert thoroughbred["rows"] == 4766 and thoroughbred["first_ts"].startswith("2024-11-01") and thoroughbred["last_ts"].startswith("2024-11-07")
    assert greyhound["rows"] >= 2300 and greyhound["first_ts"].startswith("2026-10-01") and greyhound["last_ts"].startswith("2026-10-03")
    assert harness_place["rows"] >= 2100 and harness_place["first_ts"].startswith("2026-10-01") and harness_place["last_ts"].startswith("2026-10-07")


def test_events_are_canonical_and_complete(win):
    assert len(win) == 16995 and win["event_id"].nunique() == 1734
    assert isinstance(win.index, pd.DatetimeIndex) and str(win.index.tz) == "UTC" and win.index.is_monotonic_increasing and win.index.name == "ts"
    assert win.index[0] >= pd.Timestamp(WINDOW[0], tz="UTC") and win.index[-1] < pd.Timestamp(WINDOW[1], tz="UTC")       # start inclusive, end exclusive
    assert (win.index == win["entry_ts"]).all() and (win["settle_ts"] > win["entry_ts"]).all()
    assert ((win["price"] > 0) & (win["price"] < 1)).all() and ((win["payoff"] >= 0) & (win["payoff"] <= 1)).all()
    assert (win["bsp"] > 1.0).all() and ((win["price"] * win["bsp"] - 1).abs() < 1e-12).all()
    assert not win.duplicated(["event_id", "selection_id"]).any()                     # the source's doubled rows are gone
    assert win.attrs["manifest"]["rows"] == len(win) and win.attrs["manifest"]["sha256"]
    # completeness: racing on every day of the month, in every Australian jurisdiction and New Zealand, with real fields
    assert set(pd.date_range("2024-11-01", "2024-11-30").strftime("%Y-%m-%d")) <= set(win["meeting_date"])
    assert set(win["state"]) == {"NSW", "VIC", "QLD", "SA", "WA", "TAS", "NT", "ACT", "NZ"}
    assert win.groupby("event_id")["n_runners"].first().min() >= 2
    # volumes and the pre-off quote are really there, and the stake cap comes from the BSP volume
    assert win["bsp_volume"].notna().all() and (win["bsp_volume"] > 0).mean() > 0.99 and win["best_back_at_off"].notna().mean() > 0.99
    assert ((win["max_stake"] - 0.05 * win["bsp_volume"]).abs() < 1e-9).all()
    assert ((win["max_lay_liability"] - win["max_stake"] * (win["bsp"] - 1)).abs() < 1e-6).all()


def test_times_are_converted_from_sydney_clock_time(win):
    """Perth is 3 h and Auckland 2 h away from Sydney in November: if the conversion were wrong, races would land on the wrong local day."""
    lag = (win["entry_ts"] - win["scheduled_ts"]).dt.total_seconds()
    assert lag.median() == pytest.approx(56, abs=30) and lag.quantile(0.99) < 900 and (lag >= 0).mean() > 0.99
    assert ((lag >= 0) == win["quote_before_off"]).all()
    for state, zone in (("WA", "Australia/Perth"), ("NZ", "Pacific/Auckland"), ("QLD", "Australia/Brisbane")):
        local = win.loc[win["state"] == state, "scheduled_ts"].dt.tz_convert(zone)
        assert len(local) > 1000 and (local.dt.strftime("%Y-%m-%d") == win.loc[win["state"] == state, "meeting_date"]).all()
        assert local.dt.hour.between(10, 22).all(), sorted(local.dt.hour.unique())


def test_win_book_sums_to_one(win):
    """Sum of 1/BSP over the runners of a win market. Observed for the 1,734 markets of November 2024: median 1.004,
    5 %-95 % = 0.963-1.055, min 0.893, max 1.139; 91.9 % within 5 % of 1 and 99.4 % within 10 %."""
    book = win.groupby("event_id")["price"].sum()
    assert ((book - win.groupby("event_id")["book_sum"].first()).abs() < 1e-9).all()
    assert 0.99 < book.median() < 1.02
    assert ((book > 0.95) & (book < 1.05)).mean() > 0.85
    assert ((book > 0.90) & (book < 1.10)).mean() > 0.98
    assert book.between(0.80, 1.25).all(), book[~book.between(0.80, 1.25)]


def test_exactly_one_winner_except_documented_dead_heats(win):
    per_market = win.groupby("event_id").agg(paid=("payoff", "sum"), winners=("payoff", lambda s: int((s > 0).sum())), dead_heat=("dead_heat", "any"))
    assert not win["void"].any()
    assert (per_market["paid"] - 1.0).abs().max() < 1e-12                               # every settled win market pays out exactly one unit
    assert (per_market.loc[~per_market["dead_heat"], "winners"] == 1).all()
    assert per_market["dead_heat"].sum() == 1 and (per_market["winners"] == 1).sum() == 1733
    tie = win[win["event_id"] == "236414351"]                                           # Geelong race 2, 27 November 2024: a dead heat for first
    assert set(tie.loc[tie["dead_heat"], "selection"]) == {"Anthophila", "Reluctantlycharmed"}
    assert (tie.loc[tie["dead_heat"], "payoff"] == 0.5).all() and (tie.loc[~tie["dead_heat"], "payoff"] == 0.0).all()
    assert (tie["track"] == "Geelong").all() and (tie["meeting_date"] == "2024-11-27").all()


def test_backing_the_field_in_proportion_returns_nothing_before_commission(win):
    """Stake 1/BSP on every runner: each market costs its book sum and pays 1. Observed: -0.6 % on 1,734 markets."""
    roi = win["payoff"].sum() / win["price"].sum() - 1.0
    assert abs(roi) < 0.02, roi
    level = (win["payoff"] * win["bsp"] - 1.0).mean()                                   # level stakes are NOT flat: the longshot bias shows
    assert -0.15 < level < 0.10 and level != pytest.approx(roi, abs=1e-6)


def test_melbourne_cup_2024_matches_the_public_result(win, place):
    """3 pm AEDT on Tuesday 5 November 2024, Flemington race 7: Knight's Choice won at about 90/1 from Warp Speed and Okita Soushi."""
    cup = win[(win["track"] == "Flemington") & (win["meeting_date"] == "2024-11-05") & (win["race_no"] == 7)]
    assert len(cup) == 23 and cup["event_id"].nunique() == 1 and (cup["distance_m"] == 3200).all()
    assert (cup["scheduled_ts"] == pd.Timestamp("2024-11-05T04:00:00Z")).all()
    assert (cup["entry_ts"] > pd.Timestamp("2024-11-05T04:00:00Z")).all() and (cup["entry_ts"] < pd.Timestamp("2024-11-05T04:10:00Z")).all()
    winner = cup[cup["payoff"] == 1.0]
    assert list(winner["selection"]) == ["Knights Choice"] and 80 < winner["bsp"].iloc[0] < 400 and winner["best_back_at_off"].iloc[0] > 80
    assert (cup["mbr"] == 0.07).all() and (cup["venue"] == venue_key(0.07)).all()      # Victorian racing before the 2025 rise
    assert 0.9 < cup["price"].sum() < 1.1
    placed = place[(place["win_market_id"] == cup["event_id"].iloc[0]) & (place["payoff"] > 0)]
    assert set(placed["selection"]) == {"Knights Choice", "Warp Speed", "Okita Soushi"} and (placed["payoff"] == 1.0).all()


def test_place_markets_pay_their_number_of_places(place):
    """Place books sum to the number of places (2 or 3). Observed: 99.7 % within 10 % of it; 8 of 1,484 markets had a dead heat."""
    market = place.groupby("event_id").agg(paid=("payoff", "sum"), places=("n_places", "first"), book=("price", "sum"), dead_heat=("dead_heat", "any"))
    assert len(place) == 14307 and len(market) == 1484 and set(market["places"]) == {2, 3}
    relative = market["book"] / market["places"]
    assert ((relative > 0.9) & (relative < 1.1)).mean() > 0.98 and relative.between(0.8, 1.2).all()
    assert (market["paid"] - market["places"]).abs().max() < 1e-9                       # dead heats share the places, never pay more
    assert 1 <= market["dead_heat"].sum() <= 30
    shared = place[place["dead_heat"]]
    assert ((shared["payoff"] > 0) & (shared["payoff"] < 1)).all() and (place.loc[~place["dead_heat"], "payoff"].isin([0.0, 1.0])).all()
    assert abs(place["payoff"].sum() / place["price"].sum() - 1.0) < 0.02


def test_greyhound_file_has_no_in_play_and_the_same_structure(adapter):
    dogs = adapter.history("ANZ_Greyhounds.WIN", "events", "2026-10-01", "2026-10-04", "native")
    assert len(dogs) >= 2300 and not dogs.duplicated(["event_id", "selection_id"]).any()
    assert dogs["inplay_max"].isna().all() and dogs["inplay_volume"].isna().all()       # greyhound markets never trade in-play
    book = dogs.groupby("event_id")["price"].sum()
    assert ((book > 0.9) & (book < 1.1)).mean() > 0.98 and (dogs.groupby("event_id")["payoff"].sum() - 1.0).abs().max() < 1e-12
    assert set(dogs["mbr"]) == {0.08, 0.10} and (dogs.loc[dogs["state"] == "NSW", "mbr"] == 0.10).all()     # after the March 2025 rise


def test_instrument_metadata_and_cost_model_have_real_values(adapter):
    instruments = adapter.list_instruments()
    assert [i.symbol for i in instruments] == ["ANZ_Thoroughbreds.WIN", "ANZ_Thoroughbreds.PLACE", "ANZ_Harness.WIN", "ANZ_Harness.PLACE",
                                               "ANZ_Greyhounds.WIN", "ANZ_Greyhounds.PLACE"]
    inst = adapter.instrument("anz_thoroughbreds.win")
    assert (inst.id, inst.market_type, inst.settlement, inst.quote) == ("betfair_bsp:ANZ_Thoroughbreds.WIN", MarketType.BETTING_EXCHANGE, "binary", "AUD")
    assert inst.meta["market"] == "win" and "thoroughbred" in inst.meta["sport"] and "AU" in inst.meta["country"]
    assert {"bsp", "bsp_volume", "best_back_at_off", "inplay_max"} <= set(inst.meta["fields"]) and inst.min_notional == 1.0
    assert "inplay_max" not in adapter.instrument("ANZ_Greyhounds.WIN").meta["fields"]
    assert "best_back_at_off" not in adapter.instrument("ANZ_Harness.PLACE").meta["fields"]
    with pytest.raises(KeyError):
        adapter.instrument("UK_Thoroughbreds.WIN")
    cost = adapter.cost_model(inst)
    assert cost.profit_fee_frac == 0.08 and cost.fee_bps == 0 and cost.half_spread_bps == 0 and cost.slippage_bps == 0
    assert len(cost.sources) >= 2 and "per market" in cost.notes and "reconciles" in cost.notes
    assert market_base_rate("NSW", pd.Timestamp("2024-11-05")) == 0.10 and market_base_rate("ACT", pd.Timestamp("2026-01-01")) == 0.10
    assert market_base_rate("VIC", pd.Timestamp("2025-03-24T00:00", tz="Australia/Sydney")) == 0.07
    assert market_base_rate("VIC", pd.Timestamp("2025-03-25T00:00", tz="Australia/Sydney")) == 0.08
    assert (market_base_rate("NZ", pd.Timestamp("2024-11-05")), market_base_rate("NZ", pd.Timestamp("2026-10-01"))) == (0.05, 0.06)
    models = adapter.cost_models()
    assert {k: m.profit_fee_frac for k, m in models.items()} == {venue_key(r): r for r in (0.05, 0.06, 0.07, 0.08, 0.10)}
    assert adapter.limitations[MarketType.BETTING_EXCHANGE] and adapter.kinds[0].value == "events" and adapter.fidelity == "settlement"


def test_bets_at_bsp_run_through_the_event_engine_and_pay_commission(adapter, win):
    """Lay the pre-off favourite of every race at BSP: commission must be exactly the state's rate on each winning lay."""
    known = win[win["quote_before_off"] & win["best_back_at_off"].notna() & (win["max_stake"] >= 1.0)]
    favourite = known.sort_values(["best_back_at_off", "tab_number"], kind="stable").groupby("event_id", sort=False).head(1)
    bets = favourite.assign(side=-1, max_stake=favourite["max_lay_liability"])
    net = run_bets(bets, adapter.cost_models(), capital=100_000.0, stake_frac=0.0001)
    free = run_bets(bets, ZERO, capital=100_000.0, stake_frac=0.0001)
    assert net.n_trades == len(bets) == 1732 and net.metrics["n_periods"] == 30 and net.metrics["skipped_no_cash"] == 0
    assert net.costs["profit_commission"] > 0 and net.costs["fees"] == 0 and net.costs["spread_slippage_impact"] == 0      # BSP is the fill
    assert free.costs["profit_commission"] == 0 and net.metrics["final_bankroll"] < free.metrics["final_bankroll"]
    trades = net.trades.merge(bets[["event_id", "mbr", "max_stake"]], on="event_id", validate="one_to_one")
    gross = trades["pnl"] + trades["commission"]
    assert ((trades["commission"] - trades["mbr"] * gross.clip(lower=0)).abs() < 1e-9).all()
    assert (trades.loc[gross <= 0, "commission"] == 0).all() and set(trades["mbr"]) == {0.05, 0.07, 0.10}
    assert (trades["risk"] <= trades["max_stake"] + 1e-9).all() and (trades["fill"] == trades["price"]).all()
    assert 0.5 < (gross > 0).mean() < 0.8                                                # favourites lose roughly two races in three


def test_example_reports_the_bias_before_and_after_commission():
    out = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "betfair_bsp.py"))["main"]()
    assert out["market"] == "betting_exchange" and out["engines"] == ["event"] and out["rows"] == 16995 and out["n_trades"] > 10_000
    bands = out["back_by_band_of_price_at_scheduled_off"]
    assert set(bands) == {"under_3", "3_to_10", "over_10"} and sum(b["n_bets"] for b in bands.values()) == out["back_every_runner"]["n_bets"]
    for report in [*bands.values(), out["lay_the_favourite"], out["back_every_runner"]]:
        assert report["roi_after_commission_engine"] <= report["roi_after_commission_netted_per_market"] <= report["roi_before_commission"]
        assert report["commission_engine"] > 0
    assert out["costs"]["profit_commission"] > 0 and out["metrics"]["n_periods"] == 30
