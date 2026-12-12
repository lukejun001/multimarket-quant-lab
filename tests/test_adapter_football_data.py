"""football-data.co.uk against the real archive and the public record. Nothing here is mocked."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.football_data import (AGGREGATES, EXCHANGE, odds_sources, overround, parse_symbol, remove_margin, selection_table,
                                          to_bets)
from mqlab.costs import ZERO
from mqlab.engines.event import run_bets
from mqlab.http import http
from mqlab.types import MarketType

pytestmark = pytest.mark.live

# The same fixed windows as the adapter's verify_spec, so one cached file serves verify and the tests.
EPL_2324 = ("E0/2324", "events", "2023-08-01", "2024-06-01", "native")
BUNDESLIGA_1213 = ("D1/1213", "events", "2012-08-01", "2013-06-01", "native")
LA_LIGA_2425 = ("SP1/2425", "events", "2024-08-01", "2025-06-01", "native")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("football_data")


@pytest.fixture(scope="module")
def epl(adapter):
    return adapter.history(*EPL_2324)


@pytest.fixture(scope="module")
def la_liga(adapter):
    return adapter.history(*LA_LIGA_2425)


def matches(events):
    return events[events["market"] == "1x2"].drop_duplicates("event_id")


def league_table(events):
    """Points, wins, draws, losses, goals for and against per team, computed here from the raw results."""
    rows = {}
    for m in matches(events).itertuples():
        for team, scored, conceded in ((m.home, m.fthg, m.ftag), (m.away, m.ftag, m.fthg)):
            t = rows.setdefault(team, dict(pts=0, w=0, d=0, l=0, gf=0, ga=0))
            t["pts"] += 3 if scored > conceded else 1 if scored == conceded else 0
            t["w"], t["d"], t["l"] = t["w"] + (scored > conceded), t["d"] + (scored == conceded), t["l"] + (scored < conceded)
            t["gf"], t["ga"] = t["gf"] + scored, t["ga"] + conceded
    return pd.DataFrame(rows).T.astype(int).sort_values(["pts", "gf"], ascending=False)


def test_verify_fetches_three_real_league_seasons(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    epl, bundesliga, la_liga = result.checks
    assert epl["rows"] == 380 * 7 and epl["first_ts"].startswith("2023-08-11T19:00") and epl["last_ts"].startswith("2024-05-19T15:00")
    assert bundesliga["rows"] == 306 * 5 and bundesliga["first_ts"].startswith("2012-08-24") and bundesliga["last_ts"].startswith("2013-05-18")
    assert la_liga["rows"] == 380 * 7 and la_liga["first_ts"].startswith("2024-08-15T17:00") and la_liga["last_ts"].startswith("2025-05-25")


def test_events_are_one_settled_row_per_selection(epl):
    assert epl.attrs["manifest"]["rows"] == len(epl) == 2660 and epl.attrs["manifest"]["sha256"]
    assert isinstance(epl.index, pd.DatetimeIndex) and str(epl.index.tz) == "UTC" and epl.index.is_monotonic_increasing and epl.index.name == "ts"
    assert {"event_id", "selection", "entry_ts", "settle_ts", "result", "payoff", "price", "odds_pinnacle_close", "odds_bet365_close",
            "odds_max_close", "odds_avg_close"} <= set(epl.columns)
    assert epl.groupby("market").size().to_dict() == {"1x2": 1140, "ou25": 760, "ah": 760}
    x = epl[epl["market"] == "1x2"]
    assert x["event_id"].nunique() == 380 and (x.groupby("event_id")["selection"].apply(sorted).map(tuple) == ("away", "draw", "home")).all()
    assert set(x["payoff"]) == {0.0, 1.0} and (x.groupby("event_id")["payoff"].sum() == 1.0).all()      # exactly one winning selection a match
    winner = x[x["payoff"] == 1.0].set_index("event_id")
    assert (winner["selection"].map({"home": "H", "draw": "D", "away": "A"}) == winner["result"]).all()
    assert (np.sign(winner["fthg"] - winner["ftag"]).map({1: "H", 0: "D", -1: "A"}) == winner["result"]).all()
    assert x["price"].between(0.01, 0.99).all() and (x["price_source"] == "pinnacle_close").all()
    assert np.allclose(x["price"], 1.0 / x["odds_pinnacle_close"])
    assert x["kickoff_known"].all() and (x["settle_ts"] - x["entry_ts"] == pd.Timedelta(hours=2)).all()
    assert (epl.index == epl["entry_ts"]).all()
    odds = epl[[c for c in epl.columns if c.startswith("odds_")]].to_numpy()
    assert np.isfinite(odds).sum() > 25_000 and (odds[np.isfinite(odds)] > 1.0).all()                  # decimal odds; a missing quote stays NaN


def test_premier_league_2023_24_matches_the_public_record(epl):
    """380 matches, a record 1,246 goals; Manchester City champions on 91 points, Arsenal 89, Liverpool 82; Sheffield United
    bottom on 16 points having conceded a record 104. (Everton and Nottingham Forest's deductions are not results.)"""
    table = league_table(epl)
    assert len(matches(epl)) == 380 and len(table) == 20 and (table[["w", "d", "l"]].sum(axis=1) == 38).all()
    assert int(matches(epl)[["fthg", "ftag"]].sum().sum()) == 1246
    assert table.index[0] == "Man City" and table.iloc[0].to_dict() == dict(pts=91, w=28, d=7, l=3, gf=96, ga=34)
    assert table.loc["Arsenal"].to_dict() == dict(pts=89, w=28, d=5, l=5, gf=91, ga=29) and table.loc["Liverpool", "pts"] == 82
    assert table.index[-1] == "Sheffield United" and table.iloc[-1]["pts"] == 16 and table.iloc[-1]["ga"] == 104


def test_results_agree_with_an_independent_source(epl):
    """openfootball's public-domain 2023/24 Premier League file: every date and score, and the whole league table, must match."""
    theirs = http.get_json("https://raw.githubusercontent.com/openfootball/football.json/master/2023-24/en.1.json")["matches"]
    m = matches(epl)
    local = m["entry_ts"].dt.tz_convert("Europe/London")
    ours = sorted(zip(local.dt.strftime("%Y-%m-%d"), m["fthg"], m["ftag"]))
    assert len(theirs) == 380 and ours == sorted((t["date"], t["score"]["ft"][0], t["score"]["ft"][1]) for t in theirs)
    points = {}
    for t in theirs:
        (a, b), home, away = t["score"]["ft"], points.setdefault(t["team1"], [0, 0, 0]), points.setdefault(t["team2"], [0, 0, 0])
        home[0], away[0] = home[0] + (3 if a > b else 1 if a == b else 0), away[0] + (3 if b > a else 1 if a == b else 0)
        home[1], home[2], away[1], away[2] = home[1] + a, home[2] + b, away[1] + b, away[2] + a
    assert sorted(map(tuple, points.values())) == sorted(map(tuple, league_table(epl)[["pts", "gf", "ga"]].to_numpy().tolist()))
    kickoffs = set(zip(local.dt.strftime("%Y-%m-%d %H:%M"), m["fthg"], m["ftag"]))
    same = sum((f"{t['date']} {t.get('time')}", t["score"]["ft"][0], t["score"]["ft"][1]) in kickoffs for t in theirs)
    assert same >= 375, same       # the file carries scheduled kick-offs; a late-delayed start (Arsenal v Forest, 12 Aug) may differ


def test_kickoff_is_uk_local_time_converted_to_utc(epl, la_liga):
    def kickoff(events, name):
        return matches(events).set_index("event_id").loc[name, "entry_ts"]
    assert kickoff(epl, "E0/2324:20230811:Burnley v Man City") == pd.Timestamp("2023-08-11 19:00", tz="UTC")           # 20:00 BST
    assert kickoff(epl, "E0/2324:20231226:Newcastle v Nott'm Forest") == pd.Timestamp("2023-12-26 12:30", tz="UTC")    # 12:30 GMT
    # Kicked off at 19:00 CEST in Bilbao = 17:00 UTC. The file says 18:00, so its Time column is UK time, not venue time.
    assert kickoff(la_liga, "SP1/2425:20240815:Ath Bilbao v Getafe") == pd.Timestamp("2024-08-15 17:00", tz="UTC")


@pytest.mark.parametrize("fixture", ["epl", "la_liga"])
def test_every_book_is_over_100_percent_and_pinnacle_is_sharper_than_the_market_average(fixture, request):
    events = request.getfixturevalue(fixture)
    mean = {}
    for source in odds_sources(events):
        table = selection_table(events, source)
        if table.empty:
            continue
        book = overround(table)
        mean[source] = float(book.mean())
        if source.startswith(EXCHANGE):
            assert book.min() > -0.001 and book.max() < 0.25, (source, book.min(), book.max())     # back prices: a book of ~100 %
        elif source.split("_")[0] == "max":
            assert -0.2 < book.min() and book.max() < 0.05                                          # best-of-market CAN sum below 100 %
        else:
            assert len(table) >= 190 and book.min() > 0.0 and book.max() < 0.16, (source, book.min(), book.max())   # every bookmaker, every match
    bookmakers = [s for s in mean if s.endswith("_close") and s.split("_")[0] not in AGGREGATES and not s.startswith(EXCHANGE)]
    assert len(bookmakers) >= 5 and {"pinnacle_close", "bet365_close"} <= set(bookmakers)
    assert 0.015 < mean["pinnacle_close"] < 0.04 < mean["bet365_close"] < 0.07
    assert mean["pinnacle_close"] < mean["avg_close"] and mean["pinnacle_pre"] < mean["avg_pre"]
    assert mean["max_close"] < mean["pinnacle_close"]
    one = events[events["market"] == "1x2"]
    assert (one["odds_max_close"] >= one[["odds_pinnacle_close", "odds_bet365_close", "odds_avg_close"]].max(axis=1) - 1e-9).all()
    if fixture == "la_liga":
        assert 0.0 < mean["betfair_ex_close"] < 0.01 < mean["pinnacle_close"]                       # the exchange book is ~100.5 % before commission


def test_remove_margin_gives_fair_probabilities(epl):
    p = remove_margin([1.8, 3.6, 4.5])                                  # implied 0.5556 + 0.2778 + 0.2222 = 1.0556
    assert p == pytest.approx([10 / 19, 5 / 19, 4 / 19]) and overround([1.8, 3.6, 4.5]) == pytest.approx(1 / 18)
    table = selection_table(epl, "pinnacle_close")
    fair, power = remove_margin(table), remove_margin(table, "power")
    assert list(fair.columns) == ["home", "draw", "away"] and len(fair) == 380
    assert np.allclose(fair.sum(axis=1), 1.0) and np.allclose(power.sum(axis=1), 1.0)
    assert ((1.0 / fair) > table).all().all()                           # fair odds are longer than the quoted odds on every selection
    longshot = table.to_numpy().argmax(axis=1)
    rows = np.arange(len(table))
    assert (power.to_numpy()[rows, longshot] <= fair.to_numpy()[rows, longshot] + 1e-12).all()   # the power method shrinks longshots more
    assert np.isnan(remove_margin([[2.0, np.nan, 4.0]], "power")).all()
    with pytest.raises(ValueError):
        remove_margin([2.0, 2.0], "shin")


def test_asian_handicap_and_totals_settle_correctly(epl):
    def settle(margin, line):            # an independent scalar version: a quarter line is two half-stake bets on the neighbouring lines
        parts = [line] if (line * 4) % 2 == 0 else [line - 0.25, line + 0.25]
        return (sum(margin + p > 0 for p in parts) / len(parts), sum(margin + p == 0 for p in parts) / len(parts))
    ah = epl[epl["market"] == "ah"]
    assert len(ah) == 760 and {0.25, 0.75} & set((ah["line"].abs() % 1).round(2))             # quarter lines are present
    for r in ah.itertuples():
        margin = (r.fthg - r.ftag) if r.selection == "home" else (r.ftag - r.fthg)
        assert (r.win_frac, r.void_frac) == pytest.approx(settle(margin, r.line)), r.event_id
    both = ah.pivot(index="event_id", columns="selection", values=["win_frac", "void_frac", "line"])
    assert np.allclose(both["win_frac"].sum(axis=1) + both["void_frac"]["home"], 1.0) and np.allclose(both["line"].sum(axis=1), 0.0)
    city = ah[ah["event_id"] == "E0/2324:20230811:Burnley v Man City"].set_index("selection")    # Burnley +1.5 lost 0-3
    assert city.loc["home", "line"] == 1.5 and city.loc["home", "win_frac"] == 0.0 and city.loc["away", "win_frac"] == 1.0
    refund = to_bets(epl, "pinnacle_close", "ah").query("void_frac == 1.0")
    assert len(refund) > 20 and np.allclose(refund["payoff"], refund["price"])                 # a push returns the stake
    half = to_bets(epl, "pinnacle_close", "ah").query("void_frac == 0.5 and win_frac == 0.5")
    assert len(half) > 5 and np.allclose(half["payoff"], 0.5 + 0.5 * half["price"])            # half the stake wins, half is returned
    ou = epl[epl["market"] == "ou25"]
    assert ((ou["fthg"] + ou["ftag"] >= 3) == (ou["win_frac"] == np.where(ou["selection"] == "over", 1.0, 0.0))).all()
    assert 0.02 < float(overround(selection_table(epl, "pinnacle_close", "ah")).mean()) < 0.03


def test_old_and_new_file_layouts_are_read_without_inventing_columns(adapter):
    old = adapter.history(*BUNDESLIGA_1213)                             # dd/mm/yy dates, no Time column, BetBrain aggregates, Pinnacle closing only
    table = league_table(old)
    assert len(matches(old)) == 306 and table.index[0] == "Bayern Munich" and table.iloc[0][["pts", "gf", "ga"]].tolist() == [91, 98, 18]
    assert not old["kickoff_known"].any() and (old["entry_ts"] == old["entry_ts"].dt.floor("D")).all()
    assert (old["settle_ts"] - old["entry_ts"] == pd.Timedelta(days=1)).all()
    assert set(old["market"]) == {"1x2", "ou25"}                        # no closing Asian handicap before 2019/20, so no such rows
    sources = set(odds_sources(old))
    assert {"pinnacle_close", "pinnacle_pre", "bet365_pre", "max_pre", "avg_pre"} <= sources
    assert not {"bet365_close", "max_close", "avg_close", "betfair_ex_close"} & sources
    inst = adapter.instrument("D1/1213")
    assert inst.meta["matches"] == 306 and inst.meta["default_odds_source"] == "pinnacle_close" and not inst.meta["has_kickoff_time"]
    assert inst.meta["odds_sets"]["1x2"]["pinnacle_close"] == 306 and inst.meta["odds_sets"]["ah"] == {} and not inst.meta["has_exchange_odds"]

    new = adapter.history("E0/2627", "events", "2026-08-01", "2026-11-15", "native")     # Pinnacle columns are gone from this file
    assert len(matches(new)) == 100 and not [s for s in odds_sources(new) if s.startswith("pinnacle")]
    assert (new["price_source"] == "bet365_close").all() and new["price"].notna().all()
    assert {"betfair_ex_close", "skybet_close", "paddy_power_close"} <= set(odds_sources(new))


def test_instruments_and_both_cost_models(adapter, la_liga):
    inst = adapter.instrument("SP1/2425")
    assert (inst.id, inst.market_type, inst.settlement, inst.expiry) == ("football_data:SP1/2425", MarketType.SPORTSBOOK, "binary", "2025-05-25")
    assert inst.meta["matches"] == 380 and inst.meta["has_exchange_odds"] and inst.meta["has_kickoff_time"] and inst.meta["complete"]
    assert inst.meta["odds_sets"]["1x2"]["betfair_ex_close"] == 380 and inst.meta["odds_sets"]["ah"]["pinnacle_close"] == 380
    book = adapter.cost_model(inst)
    assert book.fee_bps == 0.0 and book.profit_fee_frac == 0.0 and book.sources
    assert "margin" in book.notes and "limit" in book.notes and "GBP 500" in book.notes       # zero commission is stated, with the caveats
    exchange = adapter.cost_model(inst, source="betfair_ex_close")
    assert exchange.profit_fee_frac == 0.05 and exchange.sources and "NET WINNINGS" in exchange.notes
    assert adapter.cost_model(replace(inst, market_type=MarketType.BETTING_EXCHANGE)) == exchange
    assert adapter.cost_model(inst, source="pinnacle_close") == book and adapter.cost_models(inst) == {"sportsbook": book, "betfair_exchange": exchange}

    listed = adapter.list_instruments()                                  # makes no requests
    assert len(listed) >= 11 * 15 and {i.meta["tier"] for i in listed} == {1} and listed[0].symbol == "E0/1213"
    assert len(adapter.list_instruments(all=True, first_season="2324", last_season="2324")) == 22
    assert [i.symbol for i in adapter.list_instruments(divisions=["E0"], first_season="9900", last_season="0001")] == ["E0/9900", "E0/0001"]
    assert parse_symbol("SC0/9900") == ("SC0", "9900")
    for bad in ("E0/2325", "XX/2324", "E0-2324", "E0/../2324", "E0/9293"):
        with pytest.raises(KeyError):
            parse_symbol(bad)
    with pytest.raises(adapters.AdapterUnavailable):
        adapter.live_quote("E0/2324")


def test_backtest_pays_the_bookmaker_margin_in_the_price_and_exchange_commission_on_winnings(adapter, la_liga):
    costs = adapter.cost_models()
    everything = to_bets(la_liga, "bet365_close")                        # back all three results of every match at one bookmaker
    assert len(everything) == 1140 and (everything["venue"] == "sportsbook").all() and (everything["max_stake"] == 500.0).all()
    book = run_bets(everything, costs, capital=100_000.0, stake_frac=0.0005)
    assert book.n_trades == 1140 and book.costs == {"fees": 0.0, "spread_slippage_impact": 0.0, "profit_commission": 0.0}
    direct = float((everything["payoff"] / everything["price"] - 1.0).mean())
    assert book.metrics["roi_on_stakes"] == pytest.approx(direct, abs=0.01) and -0.2 < direct < -0.02    # no fee, yet the margin is lost
    # Staking each selection in proportion to its price returns exactly 1 / (1 + overround): the margin IS the cost.
    dutch = everything.assign(w=everything["price"]).groupby("event_id").apply(lambda g: (g["w"] * g["payoff"] / g["price"]).sum() / g["w"].sum())
    assert np.allclose(dutch, 1.0 / (1.0 + overround(selection_table(la_liga, "bet365_close")).reindex(dutch.index)))

    home = to_bets(la_liga, "betfair_ex_close").query("selection == 'home'")
    assert len(home) == 380 and (home["venue"] == "betfair_exchange").all()
    net = run_bets(home, costs, capital=100_000.0, stake_frac=0.001)
    free = run_bets(home, ZERO, capital=100_000.0, stake_frac=0.001)
    won = net.trades[net.trades["payoff"] == 1.0]
    assert net.n_trades == 380 and net.costs["profit_commission"] > 0 and net.costs["fees"] == 0.0
    assert net.costs["profit_commission"] == pytest.approx(0.05 * (won["units"] - won["risk"]).sum())
    assert net.metrics["final_bankroll"] < free.metrics["final_bankroll"] and free.costs["profit_commission"] == 0.0
    assert (net.trades["settle_ts"] - net.trades["entry_ts"] == pd.Timedelta(hours=2)).all()               # stakes locked kick-off to full time
    capped = run_bets(to_bets(la_liga, "betfair_ex_close", max_stake=25.0).query("selection == 'home'"), costs, capital=100_000.0, stake_frac=0.001)
    assert capped.trades["risk"].max() == pytest.approx(25.0)
    with pytest.raises(KeyError):
        to_bets(la_liga, "betfair_ex_close_typo")
