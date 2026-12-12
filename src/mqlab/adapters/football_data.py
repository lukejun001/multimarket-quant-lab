"""football-data.co.uk — association-football results with bookmaker and Betfair Exchange match odds. No key.

Source: the free CSV archive at https://www.football-data.co.uk/data.php, one file per division and season
(`/mmz4281/<season>/<division>.csv`, e.g. `/mmz4281/2324/E0.csv`); column key: https://www.football-data.co.uk/notes.txt.
One instrument is one league-season file; its symbol is `<division>/<season>`, e.g. `E0/2324`.

What the files hold, and how it is mapped (`DataKind.EVENTS`, one row per match SELECTION):

  * Result columns (FTHG, FTAG, FTR) settle every selection. `win_frac` is the fraction of the stake that wins and
    `void_frac` the fraction refunded (non-zero only for Asian handicaps); `payoff = win_frac + void_frac * price`.
  * Odds columns become `odds_<source>_<pre|close>`, decimal odds for THAT ROW'S selection:
      - `<book>H/D/A` are the site's "pre-closing" odds, a single snapshot "collected Friday afternoons, and on Tuesday
        afternoons for midweek games" (notes.txt) — often loosely called opening odds; they are not the true opener.
      - `<book>CH/CD/CA` are closing odds. Pinnacle closing (PSCH/PSCD/PSCA) exists from 2012/13; every other
        closing column from 2019/20. Before 2012/13 a file has pre-closing odds only, and the 1990s files checked have no odds.
      - `max` / `avg` are the market maximum and average: `Max*`/`Avg*` from 2019/20, and the BetBrain aggregates
        `BbMx*`/`BbAv*` (pre-closing only) in 2005/06-2018/19. The set of bookmakers behind them is not published per row;
        in the files checked the maximum is never below Pinnacle or Bet365 but is often below the Betfair Exchange price,
        so it does not include the exchange. The maximum book frequently sums to less than 100 %.
      - `betfair_ex` is the Betfair Exchange (`BFE*`, from 2024/25). `BFH/BFD/BFA` is plain "Betfair" in notes.txt and is
        kept apart as `betfair_sb` (taken to be the fixed-odds sportsbook, since the exchange has its own columns);
        `BFD*` + H/D/A is Betfred. `SKB*` (2026/27) is not in notes.txt and is assumed to be Sky Bet.
    Odds that are missing, non-numeric or <= 1.0 are NaN; nothing is filled from another bookmaker or another date.
  * Markets: `1x2` (selections home / draw / away) for every match; `ou25` (over / under 2.5 goals) where the file has
    such odds; `ah` (Asian handicap home / away, CLOSING line `AHCh` and closing odds only, 2019/20+). Pre-closing
    Asian handicap odds refer to a different line (`AHh`) and are deliberately not served.
  * `price = 1 / odds` of one documented default source per file (`Instrument.meta["default_odds_source"]`, repeated in
    the `price_source` column): the first of Pinnacle closing, Bet365 closing, market-average closing, Bet365
    pre-closing, market-average pre-closing, then any other book, that quotes at least 90 % of the file's matches.
    A row the default source does not quote has a NaN `price` — use `to_bets(events, source)` to price from any source.

Time: `Date` is dd/mm/yy (dd/mm/yyyy in later files). `Time` exists from 2019/20 and is UK local time (Europe/London)
for every division, not the venue's local time — checked against the public record (La Liga, Athletic Club v Getafe,
15 Aug 2024: 19:00 CEST in Bilbao, 18:00 in the file). With a kick-off time, `entry_ts` is the kick-off in UTC and
`settle_ts = entry_ts + 2 h` (an assumption covering 90 minutes, half-time and stoppage). Without one (before 2019/20),
`entry_ts` is 00:00 UTC on the match date and `settle_ts` 00:00 UTC the next day: a bracket that is never later than
the real kick-off and never earlier than the real final whistle. `kickoff_known` says which case a row is.

What is knowable when: closing odds are only known at kick-off. A rule that reads a `*_close` column is betting at
the close, and one that compares two closing columns assumes both prices were on offer at the same instant, which a
snapshot file cannot confirm. Pre-closing odds were on offer a day or more before the match.
"""
from __future__ import annotations

import csv
import io
import re
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType

BASE = "https://www.football-data.co.uk"
NOTES_URL = f"{BASE}/notes.txt"
LOCAL_TZ = "Europe/London"                     # the Time column is UK local time for every division
MATCH_DURATION = pd.Timedelta(hours=2)         # assumption: kick-off to a known result
FIRST_SEASON, FIRST_PINNACLE_CLOSE, FIRST_FULL_CLOSE, FIRST_EXCHANGE = "9394", "1213", "1920", "2425"

#: division code -> (country, competition, tier)
DIVISIONS: dict[str, tuple[str, str, int]] = {
    "E0": ("England", "Premier League", 1), "E1": ("England", "Championship", 2), "E2": ("England", "League One", 3),
    "E3": ("England", "League Two", 4), "EC": ("England", "National League", 5),
    "SC0": ("Scotland", "Premiership", 1), "SC1": ("Scotland", "Championship", 2), "SC2": ("Scotland", "League One", 3),
    "SC3": ("Scotland", "League Two", 4),
    "D1": ("Germany", "Bundesliga", 1), "D2": ("Germany", "2. Bundesliga", 2),
    "I1": ("Italy", "Serie A", 1), "I2": ("Italy", "Serie B", 2),
    "SP1": ("Spain", "La Liga", 1), "SP2": ("Spain", "Segunda Division", 2),
    "F1": ("France", "Ligue 1", 1), "F2": ("France", "Ligue 2", 2),
    "N1": ("Netherlands", "Eredivisie", 1), "B1": ("Belgium", "First Division A", 1), "P1": ("Portugal", "Primeira Liga", 1),
    "T1": ("Turkey", "Super Lig", 1), "G1": ("Greece", "Super League", 1),
}
MAIN_DIVISIONS = tuple(code for code, (_, _, tier) in DIVISIONS.items() if tier == 1)

#: column prefix in the CSV -> source key (notes.txt, except SKB which is undocumented and assumed to be Sky Bet)
BOOKMAKERS: dict[str, str] = {
    "PS": "pinnacle", "P": "pinnacle", "B365": "bet365", "Max": "max", "Avg": "avg", "BFE": "betfair_ex",
    "1XB": "1xbet", "BF": "betfair_sb", "BFD": "betfred", "BMGM": "betmgm", "BV": "betvictor", "BS": "blue_square", "BW": "bwin",
    "CL": "coral", "GB": "gamebookers", "IW": "interwetten", "LB": "ladbrokes", "PP": "paddy_power", "SK": "skybet",
    "SKB": "skybet", "SO": "sporting_odds", "SB": "sportingbet", "SJ": "stan_james", "SY": "stanleybet", "VC": "vcbet",
    "WH": "william_hill",
}
_BETBRAIN = {"BbMx": "max", "BbAv": "avg"}     # 2005/06-2018/19 aggregates: pre-closing only
_TOTALS_PREFIXES = {"B365": "bet365", "P": "pinnacle", "Max": "max", "Avg": "avg", "BFE": "betfair_ex", "GB": "gamebookers"}
_HANDICAP_PREFIXES = {"B365": "bet365", "P": "pinnacle", "Max": "max", "Avg": "avg", "BFE": "betfair_ex"}
#: sources that are aggregates or an exchange rather than one bookmaker's own book
AGGREGATES, EXCHANGE = ("max", "avg"), "betfair_ex"
_DEFAULT_PRIORITY = ("pinnacle_close", "bet365_close", "avg_close", "bet365_pre", "avg_pre")
_DEFAULT_MIN_COVERAGE = 0.9
SELECTIONS = {"1x2": ("home", "draw", "away"), "ou25": ("over", "under"), "ah": ("home", "away")}

VENUE_SPORTSBOOK, VENUE_EXCHANGE = "sportsbook", "betfair_exchange"
#: ASSUMED largest stake one account gets on at the recorded price, in GBP. Neither bookmaker limits nor exchange
#: liquidity are in the data, so these are round-figure assumptions, not measurements: top divisions / lower divisions.
MAX_STAKE_TOP, MAX_STAKE_LOWER = 500.0, 100.0
BETFAIR_BASE_RATE = 0.05                       # commission on net winnings, default "Rewards" package (UK and Ireland)
_FEE_SOURCES = ("https://www.sportinglife.com/free-bets/guides/betfair-exchange-education/how-does-commission-work",
                "https://www.betfair.com/aboutUs/Betfair.Charges/")
_SYMBOL = re.compile(r"^([A-Z]{1,2}\d?)/(\d{2})(\d{2})$")
_EVENT_COLUMNS = ["event_id", "division", "season", "match_date", "home", "away", "market", "selection", "line", "entry_ts",
                  "settle_ts", "kickoff_known", "fthg", "ftag", "result", "win_frac", "void_frac", "payoff", "price", "price_source"]


# ---- helpers the example and tests use ------------------------------------------------------------------------
def overround(odds: Any) -> Any:
    """Bookmaker margin of each row of decimal odds over an exhaustive set of selections: sum(1 / odds) - 1."""
    arr = np.asarray(odds, dtype=float)
    out = (1.0 / np.atleast_2d(arr)).sum(axis=1) - 1.0
    if isinstance(odds, pd.DataFrame):
        return pd.Series(out, index=odds.index, name="overround")
    return float(out[0]) if arr.ndim == 1 else out


def remove_margin(odds: Any, method: str = "proportional") -> Any:
    """Margin-free ("fair") probabilities from decimal odds over one market's exhaustive selections (one row per market).

    method="proportional" (also called multiplicative or basic normalisation): p_i = (1/o_i) / sum_j(1/o_j). Every
        selection carries the same relative margin. Simple and standard, but it ignores the favourite-longshot
        bias, so it tends to leave longshot probabilities a little too high.
    method="power": p_i = (1/o_i) ** k with the one k per row that makes the probabilities sum to 1 (bisection). It
        takes proportionally more margin off longshots.
    Rows containing a missing quote come back NaN. Fair decimal odds are `1 / p`.
    """
    arr = np.asarray(odds, dtype=float)
    raw = 1.0 / np.atleast_2d(arr)
    if method == "proportional":
        p = raw / raw.sum(axis=1, keepdims=True)
    elif method == "power":
        ok = np.isfinite(raw).all(axis=1) & (raw > 0).all(axis=1) & (raw < 1).all(axis=1)
        lo, hi = np.full(len(raw), 0.01), np.full(len(raw), 20.0)      # sum(raw ** k) falls as k rises
        safe = np.where(ok[:, None], raw, 0.5)
        for _ in range(60):
            mid = (lo + hi) / 2.0
            above = (safe ** mid[:, None]).sum(axis=1) > 1.0
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        p = np.where(ok[:, None], safe ** ((lo + hi) / 2.0)[:, None], np.nan)
        p = p / p.sum(axis=1, keepdims=True)                           # remove the last 1e-15 of bisection error
    else:
        raise ValueError("method must be 'proportional' or 'power'")
    if isinstance(odds, pd.DataFrame):
        return pd.DataFrame(p, index=odds.index, columns=odds.columns)
    return p[0] if arr.ndim == 1 else p


def odds_sources(events: pd.DataFrame) -> list[str]:
    """Source keys (`pinnacle_close`, `max_pre`, ...) that have an odds column in this frame."""
    return [c[len("odds_"):] for c in events.columns if c.startswith("odds_")]


def selection_table(events: pd.DataFrame, source: str, market: str = "1x2") -> pd.DataFrame:
    """One row per match (indexed by `event_id`) with that source's decimal odds per selection, in the market's
    natural column order (home, draw, away). Matches the source does not fully quote are dropped."""
    rows = events[events["market"] == market]
    wide = rows.pivot(index="event_id", columns="selection", values=f"odds_{source}")
    return wide.reindex(columns=list(SELECTIONS[market])).dropna()


def venue_for(source: str) -> str:
    """Which cost model an odds source needs: the exchange model for `betfair_ex_*`, the sportsbook model otherwise."""
    return VENUE_EXCHANGE if source.startswith(EXCHANGE) else VENUE_SPORTSBOOK


def assumed_max_stake(division: str) -> float:
    """The stated per-bet stake-limit ASSUMPTION for a division (see `MAX_STAKE_TOP`)."""
    return MAX_STAKE_TOP if DIVISIONS.get(division, ("", "", 9))[2] == 1 else MAX_STAKE_LOWER


def to_bets(events: pd.DataFrame, source: str, market: str | None = "1x2", max_stake: float | None = None) -> pd.DataFrame:
    """Candidate BACK bets priced from one odds source, in the shape `mqlab.engines.event.run_bets` takes.

    Adds `odds`, `price = 1/odds`, `payoff` (recomputed for this price, which matters for Asian-handicap refunds),
    `side = +1`, `source`, `venue` (key into `adapter.cost_models()`) and `max_stake` (the stated assumption unless
    given). Rows the source does not quote are dropped. Only prices to back are recorded, so there are no lay bets.
    The caller chooses WHICH rows to bet; `entry_ts` is the kick-off, which is when a closing price is known.
    """
    column = f"odds_{source}"
    if column not in events.columns:
        raise KeyError(f"no odds from {source!r} here; available: {odds_sources(events)}")
    rows = events if market is None else events[events["market"] == market]
    rows = rows[rows[column].notna()]
    bets = rows[["event_id", "division", "season", "home", "away", "market", "selection", "line", "entry_ts", "settle_ts",
                 "result", "win_frac", "void_frac"]].reset_index(drop=True)
    bets["odds"] = rows[column].to_numpy(dtype=float)
    bets["price"] = 1.0 / bets["odds"]
    bets["payoff"] = bets["win_frac"] + bets["void_frac"] * bets["price"]
    bets["side"], bets["source"], bets["venue"] = 1, source, venue_for(source)
    bets["max_stake"] = float(max_stake) if max_stake is not None else bets["division"].map(assumed_max_stake).astype(float)
    return bets


# ---- parsing --------------------------------------------------------------------------------------------------
def parse_symbol(symbol: str) -> tuple[str, str]:
    """`E0/2324` -> ("E0", "2324"). The season is two consecutive two-digit years."""
    m = _SYMBOL.match(symbol)
    if not m or m.group(1) not in DIVISIONS or (int(m.group(2)) + 1) % 100 != int(m.group(3)):
        raise KeyError(f"football_data symbol must be '<division>/<season>' such as 'E0/2324' with a division in {sorted(DIVISIONS)}; got {symbol!r}")
    season = m.group(2) + m.group(3)
    if season_start_year(season) > pd.Timestamp.now(tz="UTC").year:       # "9293" would read as 2092: the archive starts in 1993/94
        raise KeyError(f"football_data has no season {season!r}; the archive runs from 9394 to the season in progress")
    return m.group(1), season


def season_start_year(season: str) -> int:
    yy = int(season[:2])
    return (1900 if yy >= 93 else 2000) + yy


def _season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def _read_csv(raw: bytes) -> pd.DataFrame:
    """The file as strings. Tolerates a BOM, Windows-1252 text, blank rows, unnamed columns and ragged row lengths."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    header = [h.strip() for h in rows[0]] if rows else []
    keep = [i for i, h in enumerate(header) if h and h not in header[:i]]
    body = [[(r[i].strip() if i < len(r) else "") for i in keep] for r in rows[1:] if any(c.strip() for c in r)]
    return pd.DataFrame(body, columns=[header[i] for i in keep], dtype=object)


def _first(frame: pd.DataFrame, *names: str) -> pd.Series | None:
    return next((frame[n] for n in names if n in frame.columns), None)


def _odds(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values) & (values > 1.0), values, np.nan)


def _quote_columns(columns: set[str]) -> dict[str, dict[str, dict[str, str]]]:
    """{market: {source: {selection: csv column}}} for every complete set of odds columns the file has."""
    found: dict[str, dict[str, dict[str, str]]] = {"1x2": {}, "ou25": {}, "ah": {}}

    def add(market: str, source: str, names: tuple[str, ...]) -> None:
        if all(n in columns for n in names):
            found[market].setdefault(source, dict(zip(SELECTIONS[market], names)))     # the first prefix for a book wins (PS before P)

    for prefix, book in BOOKMAKERS.items():
        add("1x2", f"{book}_pre", (f"{prefix}H", f"{prefix}D", f"{prefix}A"))
        add("1x2", f"{book}_close", (f"{prefix}CH", f"{prefix}CD", f"{prefix}CA"))
    for prefix, book in _BETBRAIN.items():
        add("1x2", f"{book}_pre", (f"{prefix}H", f"{prefix}D", f"{prefix}A"))
        add("ou25", f"{book}_pre", (f"{prefix}>2.5", f"{prefix}<2.5"))
    for prefix, book in _TOTALS_PREFIXES.items():
        add("ou25", f"{book}_pre", (f"{prefix}>2.5", f"{prefix}<2.5"))
        add("ou25", f"{book}_close", (f"{prefix}C>2.5", f"{prefix}C<2.5"))
    if "AHCh" in columns:
        for prefix, book in _HANDICAP_PREFIXES.items():
            add("ah", f"{book}_close", (f"{prefix}CAHH", f"{prefix}CAHA"))
    return found


def _source_order(sources: set[str]) -> list[str]:
    head = [f"{b}_{w}" for w in ("close", "pre") for b in ("pinnacle", "bet365", "max", "avg", "betfair_ex")]
    return [s for s in head if s in sources] + sorted(sources - set(head))


def parse_file(raw: bytes, division: str, season: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One league-season CSV -> (events frame, summary of what the file really contains)."""
    table = _read_csv(raw)
    home, away = _first(table, "HomeTeam", "Home"), _first(table, "AwayTeam", "Away")
    hg, ag, res, date = _first(table, "FTHG", "HG"), _first(table, "FTAG", "AG"), _first(table, "FTR", "Res"), _first(table, "Date")
    if any(x is None for x in (home, away, hg, ag, res, date)):
        raise ValueError(f"{division}/{season}: not a football-data.co.uk results file (columns: {list(table.columns)[:12]})")
    hg, ag = pd.to_numeric(hg, errors="coerce"), pd.to_numeric(ag, errors="coerce")
    played = (home != "") & (away != "") & res.isin(["H", "D", "A"]) & hg.notna() & ag.notna() & (date != "")
    table, home, away, hg, ag, res, date = (x[played].reset_index(drop=True) for x in (table, home, away, hg, ag, res, date))
    n = len(table)
    if n and ((np.sign(hg - ag) != res.map({"H": 1, "D": 0, "A": -1})).any()):
        raise ValueError(f"{division}/{season}: FTR disagrees with the goals columns")

    year4 = date.str.len() == 10
    day = pd.Series(pd.NaT, index=date.index, dtype="datetime64[ns]")
    day[year4] = pd.to_datetime(date[year4], format="%d/%m/%Y")
    day[~year4] = pd.to_datetime(date[~year4], format="%d/%m/%y")
    first_year = season_start_year(season)
    if n and not day.between(pd.Timestamp(first_year, 6, 1), pd.Timestamp(first_year + 1, 9, 30)).all():
        raise ValueError(f"{division}/{season}: match dates outside the season ({day.min()} .. {day.max()})")
    clock = _first(table, "Time")
    clock = clock.where(clock.str.fullmatch(r"\d{1,2}:\d{2}"), None) if clock is not None else pd.Series(None, index=date.index, dtype=object)
    known = clock.notna()
    local = pd.to_datetime(day.dt.strftime("%Y-%m-%d") + " " + clock.fillna("00:00"), format="%Y-%m-%d %H:%M")
    kickoff = local.dt.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    known &= kickoff.notna()
    midnight = day.dt.tz_localize("UTC")
    entry = kickoff.where(known, midnight)
    settle = (kickoff + MATCH_DURATION).where(known, midnight + pd.Timedelta(days=1))

    quotes = _quote_columns(set(table.columns))
    numeric = {col: _odds(table, col) for market in quotes.values() for cols in market.values() for col in cols.values()}
    coverage = {market: {src: int(np.isfinite(np.column_stack([numeric[c] for c in cols.values()])).all(axis=1).sum()) if n else 0
                         for src, cols in sources.items()} for market, sources in quotes.items()}
    coverage = {market: {s: c for s, c in counts.items() if c > 0} for market, counts in coverage.items()}
    quotes = {market: {s: cols for s, cols in sources.items() if s in coverage[market]} for market, sources in quotes.items()}
    ranked = [s for s in _DEFAULT_PRIORITY if s in coverage["1x2"]] + sorted(coverage["1x2"], key=lambda s: -coverage["1x2"][s])
    default = next((s for s in ranked if coverage["1x2"][s] >= _DEFAULT_MIN_COVERAGE * n), ranked[0] if ranked else None)
    sources = _source_order({s for market in quotes.values() for s in market})

    goal_diff, total = (hg - ag).to_numpy(dtype=float), (hg + ag).to_numpy(dtype=float)
    line = pd.to_numeric(table["AHCh"], errors="coerce").to_numpy(dtype=float) if quotes["ah"] else np.full(n, np.nan)
    quarter = np.where(np.isclose((line * 4.0) % 2.0, 1.0), 0.25, 0.0)       # -0.75 is half the stake on -0.5 and half on -1.0
    base = pd.DataFrame({
        "event_id": [f"{division}/{season}:{d:%Y%m%d}:{h} v {a}" for d, h, a in zip(day, home, away)],
        "division": division, "season": season, "match_date": day.dt.strftime("%Y-%m-%d"), "home": home.astype(str), "away": away.astype(str),
        "entry_ts": entry, "settle_ts": settle, "kickoff_known": known.to_numpy(dtype=bool),
        "fthg": hg.astype(int), "ftag": ag.astype(int), "result": res.astype(str)})

    def settle_handicap(margin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        upper, lower = margin + quarter, margin - quarter
        return ((upper > 1e-9).astype(float) + (lower > 1e-9)) / 2.0, ((np.abs(upper) < 1e-9).astype(float) + (np.abs(lower) < 1e-9)) / 2.0

    zeros = np.zeros(n)
    outcomes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, Any, np.ndarray]] = {
        ("1x2", "home"): ((res == "H").to_numpy(dtype=float), zeros, np.nan, np.ones(n, dtype=bool)),
        ("1x2", "draw"): ((res == "D").to_numpy(dtype=float), zeros, np.nan, np.ones(n, dtype=bool)),
        ("1x2", "away"): ((res == "A").to_numpy(dtype=float), zeros, np.nan, np.ones(n, dtype=bool))}
    if quotes["ou25"]:
        quoted = np.isfinite(np.column_stack([numeric[c] for cols in quotes["ou25"].values() for c in cols.values()])).any(axis=1)
        outcomes[("ou25", "over")] = ((total > 2.5).astype(float), zeros, 2.5, quoted)
        outcomes[("ou25", "under")] = ((total < 2.5).astype(float), zeros, 2.5, quoted)
    if quotes["ah"]:
        quoted = np.isfinite(line) & np.isfinite(np.column_stack([numeric[c] for cols in quotes["ah"].values() for c in cols.values()])).any(axis=1)
        outcomes[("ah", "home")] = (*settle_handicap(goal_diff + line), line, quoted)
        outcomes[("ah", "away")] = (*settle_handicap(-(goal_diff + line)), 0.0 - line, quoted)  # the away side's own handicap

    parts = []
    for order, ((market, selection), (win, void, handicap, mask)) in enumerate(outcomes.items()):
        part = base.assign(market=market, selection=selection, line=handicap, win_frac=win, void_frac=void, _order=order)
        for source in sources:
            cols = quotes[market].get(source)
            part[f"odds_{source}"] = numeric[cols[selection]] if cols else np.nan
        parts.append(part[mask])
    events = pd.concat(parts, ignore_index=True) if parts else base.assign(market="", selection="", line=np.nan, win_frac=np.nan, void_frac=np.nan, _order=0)
    events["price"] = 1.0 / events[f"odds_{default}"] if default else np.nan
    events["price_source"] = np.where(events["price"].notna(), default, None)
    events["payoff"] = events["win_frac"] + np.where(events["void_frac"] > 0, events["void_frac"] * events["price"], 0.0)
    events = events.sort_values(["entry_ts", "event_id", "_order"], kind="stable").reset_index(drop=True)
    events = events[_EVENT_COLUMNS + [f"odds_{s}" for s in sources]]
    summary = {"matches": n, "first_match": str(day.min().date()) if n else None, "last_match": str(day.max().date()) if n else None,
               "has_kickoff_time": bool(known.any()), "matches_with_kickoff_time": int(known.sum()), "odds_sets": coverage,
               "default_odds_source": default, "has_exchange_odds": any(s.startswith(EXCHANGE) for m in coverage.values() for s in m),
               "csv_columns": int(table.shape[1])}
    return events, summary


# ---- the adapter ----------------------------------------------------------------------------------------------
@register
class FootballData(MarketAdapter):
    id = "football_data"
    name = "football-data.co.uk match odds (bookmakers and Betfair Exchange)"
    market_types = (MarketType.SPORTSBOOK, MarketType.BETTING_EXCHANGE)
    source_url = f"{BASE}/data.php"
    access = "keyless"
    kinds = (DataKind.EVENTS,)
    intervals = ("native",)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {
        MarketType.SPORTSBOOK: "one pre-closing and one closing odds snapshot per match and bookmaker - no odds time series; closing odds exist only "
                               "from 2012/13 (Pinnacle) and 2019/20 (other books), Pinnacle thins out in 2025/26 and is absent in 2026/27; no stake "
                               "limits, bet delays or account restrictions in the data (the stake cap is a stated assumption); main European "
                               "leagues only",
        MarketType.BETTING_EXCHANGE: "exchange closing odds only: one pre-closing and one closing Betfair Exchange back-price snapshot per selection, "
                                     "from 2024/25 - no order book, no lay prices, no matched volume, no price path, so fills and liquidity "
                                     "cannot be simulated beyond a stated stake-cap assumption",
    }
    verify_spec = (
        {"symbol": "E0/2324", "kind": "events", "interval": "native", "start": "2023-08-01", "end": "2024-06-01", "min_rows": 2600},
        {"symbol": "D1/1213", "kind": "events", "interval": "native", "start": "2012-08-01", "end": "2013-06-01", "min_rows": 1500},
        {"symbol": "SP1/2425", "kind": "events", "interval": "native", "start": "2024-08-01", "end": "2025-06-01", "min_rows": 2600},
    )
    research_universes = {
        "big5_closing": {"symbols": [f"{d}/{_season_code(y)}" for d in ("E0", "SP1", "D1", "I1", "F1") for y in range(2019, 2025)],
                         "interval": "native", "start": "2019-08-01", "end": "2025-07-01"},
        "epl_pinnacle_close": {"symbols": [f"E0/{_season_code(y)}" for y in range(2012, 2025)], "interval": "native", "start": "2012-08-01", "end": "2025-07-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0)                # static files on a small site: one request a second at most
        self._summaries: dict[str, dict[str, Any]] = {}

    # ---- instruments --------------------------------------------------------------------------------------
    @staticmethod
    def url(symbol: str) -> str:
        division, season = parse_symbol(symbol)
        return f"{BASE}/mmz4281/{season}/{division}.csv"

    def _load(self, symbol: str) -> pd.DataFrame:
        division, season = parse_symbol(symbol)
        events, summary = parse_file(self.http.get_bytes(self.url(symbol)), division, season)
        self._summaries[symbol] = summary
        return events

    def _instrument(self, symbol: str, summary: dict[str, Any] | None) -> Instrument:
        division, season = parse_symbol(symbol)
        country, league, tier = DIVISIONS[division]
        start = season_start_year(season)
        meta = {"division": division, "country": country, "league": league, "tier": tier, "season": season, "season_start_year": start,
                "url": self.url(symbol), "complete": bool(pd.Timestamp.now(tz="UTC") >= pd.Timestamp(start + 1, 7, 1, tz="UTC")),
                "time_zone": f"Time column is {LOCAL_TZ} local time; entry_ts/settle_ts are UTC", "probed": summary is not None,
                "assumed_max_stake": assumed_max_stake(division), "odds_sets": None, **(summary or {})}
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.SPORTSBOOK, name=f"{league} {start}/{(start + 1) % 100:02d} ({country})",
                          base=division, quote="GBP", settlement="binary", expiry=(summary or {}).get("last_match"), meta=meta)

    def instrument(self, symbol: str) -> Instrument:
        """Metadata for one league-season. Downloads the file (once per process) so `meta["odds_sets"]` is what the
        file really has: {market: {source: matches fully quoted}}, plus `matches`, `default_odds_source`,
        `has_exchange_odds` and `has_kickoff_time`. The instrument's type is SPORTSBOOK; the exchange odds are the
        `betfair_ex_*` columns of the same file and take the exchange cost model (`cost_model(inst, source=...)`)."""
        if symbol not in self._summaries:
            self._load(symbol)
        return self._instrument(symbol, self._summaries[symbol])

    def list_instruments(self, all: bool = False, divisions: tuple[str, ...] | list[str] | None = None, first_season: str = FIRST_PINNACLE_CLOSE,
                         last_season: str | None = None, detail: bool = False, **_: Any) -> list[Instrument]:
        """A curated set by default: the eleven top divisions from 2012/13 (the first season with Pinnacle closing
        odds) to the season now in progress (`meta["complete"]` is False for that one). `all=True` adds the eleven
        lower divisions; `divisions` / `first_season` / `last_season` (codes such as "0506") choose another range
        back to 1993/94. The default makes NO requests, so `meta["odds_sets"]` is None and `meta["probed"]` False;
        `detail=True` downloads every listed file (one request each, be sparing) to fill in what each really has."""
        now = pd.Timestamp.now(tz="UTC")
        last = season_start_year(last_season) if last_season else (now.year if now.month >= 8 else now.year - 1)
        codes = list(divisions) if divisions else list(DIVISIONS if all else MAIN_DIVISIONS)
        symbols = [f"{d}/{_season_code(y)}" for d in codes for y in range(season_start_year(first_season), last + 1)]
        return [self.instrument(s) if detail else self._instrument(s, self._summaries.get(s)) for s in symbols]

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Settled selections of one league-season with `entry_ts` in [start, end). `interval` is ignored (events
        are not bars). The index is `entry_ts` (UTC, named "ts", repeated across a match's selections)."""
        if kind is not DataKind.EVENTS:
            raise ValueError(f"{self.id} serves events only, not {kind.value}")
        events = self._load(symbol)
        keep = pd.Series(True, index=events.index)
        if start is not None:
            keep &= events["entry_ts"] >= start
        if end is not None:
            keep &= events["entry_ts"] < end
        events = events[keep]
        events.index = pd.DatetimeIndex(events["entry_ts"], name="ts")
        return events

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable(f"{self.id}: a historical archive of settled matches; it has no live odds")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_models(self, instrument: Instrument | None = None) -> dict[str, CostModel]:
        """Both models, keyed by the `venue` column `to_bets` writes — pass the mapping straight to `run_bets`."""
        cap = assumed_max_stake(instrument.meta.get("division", instrument.base)) if instrument is not None else MAX_STAKE_TOP
        sportsbook = CostModel(
            fee_bps=0.0, profit_fee_frac=0.0,               # explicit: a bookmaker charges no commission; its margin is inside the odds
            settlement="at full time (90 minutes plus stoppage; extra time does not count)",
            notes="Fixed-odds bookmaker: commission is ZERO because the bookmaker's margin (overround, about 2-3 % at Pinnacle and 5-6 % at "
                  "high-street books on 1X2) is already in the recorded odds, so the cost is paid through the price. Fact: the odds are the "
                  "site's recorded snapshots. Assumptions: the recorded price could be taken with no slippage, and a stake cap of "
                  f"GBP {cap:.0f} per bet (`max_stake` from `to_bets`; GBP {MAX_STAKE_TOP:.0f} in top divisions, GBP {MAX_STAKE_LOWER:.0f} below) - real limits are not in "
                  "the data. NOT modelled and not modellable by the engine: bookmakers limit or close winning accounts within weeks, void "
                  "obvious errors and delay bets, and the `max` column is the best price across many books at one instant, obtainable only "
                  "with funded, unrestricted accounts at all of them. Treat any profit found at soft-book or market-maximum odds as an upper bound.",
            sources=(f"{BASE}/notes.txt", f"{BASE}/data.php"))
        exchange = CostModel(
            profit_fee_frac=BETFAIR_BASE_RATE,
            settlement="at full time (90 minutes plus stoppage)",
            notes="Betfair Exchange: commission on NET WINNINGS only, at the 5 % rate of the default 'Rewards' package for UK and Ireland customers "
                  "(published; the alternatives are 'Basic' 2 % and 'Rewards+' 8 %, and the Expert Fee on large long-run profits is not included). "
                  "Betfair nets winnings per market; the engine charges per bet, which is identical for one bet per match market and "
                  "overstates commission when several selections of one market are backed. Assumptions: the recorded closing back price "
                  f"could be matched for up to GBP {cap:.0f} with no slippage - the file has no order book, lay prices or matched volume. "
                  "Betfair's own charges page is geo-blocked from the US, so the rate is cited from a UK guide that quotes it.",
            sources=_FEE_SOURCES)
        return {VENUE_SPORTSBOOK: sportsbook, VENUE_EXCHANGE: exchange}

    def cost_model(self, instrument: Instrument, source: str | None = None) -> CostModel:
        """The sportsbook model by default. The Betfair Exchange model when `source` is a `betfair_ex_*` odds source, or
        when the instrument's `market_type` is BETTING_EXCHANGE (`dataclasses.replace(inst, market_type=...)`)."""
        exchange = source.startswith(EXCHANGE) if source else instrument.market_type is MarketType.BETTING_EXCHANGE
        return self.cost_models(instrument)[VENUE_EXCHANGE if exchange else VENUE_SPORTSBOOK]
