"""Betfair Exchange starting prices (BSP) for Australian and New Zealand racing — official hub files, no key.

Source: the Betfair Australia & New Zealand "Data Scientists" hub, https://betfair-datascientists.github.io/data/dataListing/
(static files on GitHub Pages, published by Betfair itself; the only condition on the page is a no-warranty
disclaimer). Verified reachable from the US on 2026-11-20. Everything on betfair.com proper (the BSP "promo" files,
the historical data service, the API, the developer docs) answers 403 "Betfair Restricted ... Region: US" from this
machine and is NOT used. A third-party Kaggle mirror of the promo files (`eonsky/betfair-sp`) also answers
anonymously, but it is an unofficial copy with licence "Other", so this adapter does not touch it.

What the hub publishes for racing: one CSV per month and racing code (thoroughbred, harness, greyhound), packed into
one zip per year for past years (2020 onwards), with one row per runner per race: the win and place BSP, the
volume matched at BSP, pre-play and in-play traded price ranges and volumes, the best available back and lay
price at the scheduled off, and the result.

SYMBOLS are `<dataset>.<market>`: `ANZ_Thoroughbreds.WIN`, `ANZ_Thoroughbreds.PLACE`, `ANZ_Harness.WIN`,
`ANZ_Harness.PLACE`, `ANZ_Greyhounds.WIN`, `ANZ_Greyhounds.PLACE`. One instrument is every market of that type in
that dataset; `start`/`end` (UTC, on the off time) choose the window and the adapter downloads the monthly files
that cover it. `interval` is always "native". With `start=None` the window is the 31 days before `end`.

`DataKind.EVENTS`, one row per runner per market, indexed by `ts` (= `entry_ts`):
  event_id          Betfair market id as published in the file (the API writes it "1.<id>"); `market_id` repeats it so that
                    `run_bets` nets commission across all bets placed in the same market
  selection(_id)    runner name and Betfair selection id; `tab_number` is the saddle-cloth / box number
  entry_ts          the actual off (when the market turned in-play or was suspended at the jump): BSP is struck
                    there. `scheduled_ts` is the advertised off. `quote_before_off` is False for the ~0.5 % of
                    markets whose recorded off precedes the scheduled time (their "at scheduled off" quotes are
                    not pre-off information).
  settle_ts         entry_ts + 15 minutes. ASSUMPTION: the files carry no settlement time.
  bsp, price        BSP in decimal odds and price = 1 / bsp
  payoff            1.0 winner, 0.0 loser. Dead heat: each of k dead-heating winners of an n-place market pays
                    n / k (Betfair's rule: the stake is cut to n/k and paid at full odds; the rest loses), which
                    in a win market is exactly 1/k. In PLACE markets the files do not say WHICH placed runners
                    tied, so n/k is applied to every placed runner of that market — exact in total, approximate
                    per runner (flag `dead_heat`). A runner with a BSP but a result other than WINNER/LOSER, and
                    every runner of a market that has no winner at all, is treated as void: payoff = price (flag `void`).
  n_places          1 for win markets; for place markets the sum of 1/BSP rounded (2 or 3): the file does not
                    state the number of places and this is where an exchange book has to sum.
  book_sum, n_runners, n_winners   per market, over the rows kept
  bsp_volume, preplay_volume, ...  matched volume at BSP and before the off; `max_stake` = 5 % of `bsp_volume`
                    (for a back; `max_lay_liability` = max_stake x (bsp - 1) is the same cap for a lay)
  best_back_at_off, best_lay_at_off, back_pct_at_off, lay_pct_at_off   win market, at the SCHEDULED off (WIN only)
  inplay_max, inplay_min, inplay_wap, inplay_volume                    win market in-play (not greyhounds)
  mbr, venue        the Market Base Rate that applied (see `market_base_rate`) and the key into `cost_models()`

Things in the files that the adapter handles:
  * Some markets appear twice (once joined to a stale place-market id with empty place columns). Rows are
    de-duplicated on (win market, selection); for PLACE the copy that has place data is kept.
  * Non-runners are simply absent, and removed runners never have a BSP: bets at BSP on them are void and
    never happen, so there is nothing to simulate. Rows without a finite BSP > 1 are dropped (New Zealand harness
    markets had no win or place BSP at all in the October 2026 file).
  * Times of day are Sydney/Melbourne wall-clock time for every track (checked against the 2024 Melbourne Cup,
    15:00 AEDT; converted to Perth and Auckland time, every race falls on its meeting date); `LOCAL_MEETING_DATE` is the meeting's date, so
    late Western Australian races that fall after midnight Sydney time get the next calendar day.
  * A book sum far below 1 means a runner left the market after BSP was struck. Betfair then cuts winning BSP
    bets by a reduction factor that the files do not carry: filter on `book_sum` if that matters.

BSP-fill research only. No pre-off price ladder, no order-book replay, no in-play trading. Betfair does not accept
customers from the United States: this is data research, never a trading connection.
"""
from __future__ import annotations

import io
import re
import zipfile
from typing import Any

import numpy as np
import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType

HUB = "https://betfair-datascientists.github.io"
LISTING = f"{HUB}/data/dataListing/"
ASSETS = f"{HUB}/data/assets"
TZ = "Australia/Sydney"
SETTLE_DELAY = pd.Timedelta(minutes=15)       # assumption: races are short and markets settle soon after the result
BSP_PARTICIPATION = 0.05                      # assumption: a BSP bet above 5 % of the BSP pool would move the BSP itself
MIN_STAKE_AUD = 1.0                           # general exchange minimum; NOT verifiable from the US (betfair.com.au help is blocked)
_MBR_CHANGE = pd.Timestamp("2025-03-25", tz=TZ)
_MAX_MEMBER_BYTES = 200 * 1024 * 1024         # refuse absurd zip members instead of inflating them

_DATASETS: dict[str, dict[str, Any]] = {
    "ANZ_Thoroughbreds": {"sport": "horse racing (thoroughbred)", "in_play": True},
    "ANZ_Harness": {"sport": "horse racing (harness)", "in_play": True},
    "ANZ_Greyhounds": {"sport": "greyhound racing", "in_play": False},
}
_MARKETS = ("WIN", "PLACE")
_BY_UPPER = {name.upper(): name for name in _DATASETS}
_REQUIRED = ("LOCAL_MEETING_DATE", "SCHEDULED_RACE_TIME", "ACTUAL_OFF_TIME", "TRACK", "STATE_CODE", "RACE_NO", "WIN_MARKET_ID", "WIN_MARKET_NAME",
             "PLACE_MARKET_ID", "SELECTION_ID", "TAB_NUMBER", "SELECTION_NAME", "WIN_RESULT", "WIN_BSP", "PLACE_RESULT", "PLACE_BSP",
             "WIN_BSP_VOLUME", "PLACE_BSP_VOLUME")
_WIN_EXTRA = {"WIN_PREPLAY_VOLUME": "preplay_volume", "WIN_PREPLAY_WEIGHTED_AVERAGE_PRICE_TAKEN": "preplay_wap",
              "WIN_PREPLAY_LAST_PRICE_TAKEN": "preplay_last", "WIN_PREPLAY_MAX_PRICE_TAKEN": "preplay_max", "WIN_PREPLAY_MIN_PRICE_TAKEN": "preplay_min",
              "BEST_AVAIL_BACK_AT_SCHEDULED_OFF": "best_back_at_off", "BEST_AVAIL_LAY_AT_SCHEDULED_OFF": "best_lay_at_off",
              "BACK_MARKET_PERCENTAGE_AT_SCHEDULED_OFF": "back_pct_at_off", "LAY_MARKET_PERCENTAGE_AT_SCHEDULED_OFF": "lay_pct_at_off",
              "WIN_INPLAY_MAX_PRICE_TAKEN": "inplay_max", "WIN_INPLAY_MIN_PRICE_TAKEN": "inplay_min",
              "WIN_INPLAY_WEIGHTED_AVERAGE_PRICE_TAKEN": "inplay_wap", "WIN_INPLAY_VOLUME": "inplay_volume"}
_PLACE_EXTRA = {"PLACE_PREPLAY_VOLUME": "preplay_volume", "PLACE_WEIGHTED_AVERAGE_PRICE_TAKEN": "preplay_wap", "PLACE_LAST_PRICE_TAKEN": "preplay_last",
                "PLACE_MAX_PRICE_TAKEN": "preplay_max", "PLACE_MIN_PRICE_TAKEN": "preplay_min"}
_FIELDS = {"WIN": ["bsp", "bsp_volume", *_WIN_EXTRA.values()], "PLACE": ["bsp", "bsp_volume", *_PLACE_EXTRA.values()]}
_RATES = (0.05, 0.06, 0.07, 0.08, 0.10)


def venue_key(rate: float) -> str:
    """The `venue` value (and `cost_models()` key) for a Market Base Rate: 0.08 -> "betfair_au_mbr08"."""
    return f"betfair_au_mbr{int(round(rate * 100)):02d}"


def market_base_rate(state: str, when: pd.Timestamp) -> float:
    """Betfair Australia's Market Base Rate (commission on net market winnings) for a racing market.

    Published: NSW and ACT racing 10 %; all other Australian racing 8 % from 2025-03-25 (7 % before); racing outside
    Australia (New Zealand here) 6 % (5 % before). Sources: Betfair's hub commission page ("8% - 10% depending on
    the state and racing code", "International Racing ... 6%", read 2026-11-20) and The Straight, 2025-03-04, which
    reported the change. ASSUMPTIONS: the New Zealand rise took effect on the same day as the Australian one, and
    the pre-change rates are used back to 2020 (some states were cheaper in earlier years)."""
    when = when.tz_localize("UTC") if when.tzinfo is None else when
    after = when >= _MBR_CHANGE
    if state in ("NSW", "ACT"):
        return 0.10
    if state == "NZ":
        return 0.06 if after else 0.05
    return 0.08 if after else 0.07


def _parse_symbol(symbol: str) -> tuple[str, str]:
    dataset, _, market = symbol.partition(".")
    if dataset.upper() not in _BY_UPPER or market.upper() not in _MARKETS:
        raise KeyError(f"betfair_bsp symbols look like 'ANZ_Thoroughbreds.WIN'; datasets {list(_DATASETS)}, markets {list(_MARKETS)}; got {symbol!r}")
    return _BY_UPPER[dataset.upper()], market.upper()


def _to_utc(date: pd.Series, clock: pd.Series) -> pd.Series:
    """Meeting date + Sydney wall-clock time -> UTC. Times before 06:00 belong to the next calendar day."""
    local = pd.to_datetime(date.astype(str) + " " + clock.astype(str), errors="coerce")
    local = local + pd.to_timedelta((local.dt.hour < 6).astype(int), unit="D")
    return local.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def normalise(raw: pd.DataFrame, market: str) -> pd.DataFrame:
    """One hub racing CSV -> canonical event rows for the WIN or the PLACE markets (see the module docstring)."""
    missing = [c for c in _REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"hub racing file is missing columns {missing}; got {list(raw.columns)}")
    bsp_col, result_col, extra = f"{market}_BSP", f"{market}_RESULT", _WIN_EXTRA if market == "WIN" else _PLACE_EXTRA
    d = raw
    if market == "PLACE":      # of duplicated rows keep the copy that carries place data
        d = d.assign(_has=d["PLACE_BSP"].notna()).sort_values("_has", ascending=False, kind="stable")
    d = d.drop_duplicates(["WIN_MARKET_ID", "SELECTION_ID"]).sort_index()
    market_id = d["WIN_MARKET_ID"] if market == "WIN" else d["PLACE_MARKET_ID"]
    d = d[market_id.notna()]
    market_id = market_id[market_id.notna()].astype("int64")
    result = d[result_col].astype("string").str.upper().fillna("")
    n_winners = (result == "WINNER").groupby(market_id).transform("sum")        # counted before unpriced rows are dropped
    bsp = pd.to_numeric(d[bsp_col], errors="coerce")
    keep = np.isfinite(bsp) & (bsp > 1.0)
    d, market_id, result, n_winners, bsp = d[keep], market_id[keep], result[keep], n_winners[keep], bsp[keep]
    price = 1.0 / bsp
    book = price.groupby(market_id).transform("sum")
    n_places = pd.Series(1, index=d.index) if market == "WIN" else book.round().clip(lower=1).astype("int64")
    won, lost = result == "WINNER", result == "LOSER"
    void = ~(won | lost) | (n_winners == 0)
    payoff = np.where(won, np.minimum(1.0, n_places / n_winners.clip(lower=1)), 0.0)
    payoff = np.where(void, price, payoff)
    scheduled = _to_utc(d["LOCAL_MEETING_DATE"], d["SCHEDULED_RACE_TIME"])
    actual = _to_utc(d["LOCAL_MEETING_DATE"], d["ACTUAL_OFF_TIME"])
    entry = actual.fillna(scheduled)
    when_local = entry.dt.tz_convert(TZ)
    state = d["STATE_CODE"].astype("string").fillna("")
    after = (when_local >= _MBR_CHANGE).to_numpy()
    mbr = np.select([state.isin(["NSW", "ACT"]).to_numpy(), (state == "NZ").to_numpy()], [0.10, np.where(after, 0.06, 0.05)], np.where(after, 0.08, 0.07))
    volume = pd.to_numeric(d[f"{market}_BSP_VOLUME"], errors="coerce")
    max_stake = (BSP_PARTICIPATION * volume).fillna(0.0)                      # no recorded BSP volume: do not assume a fill
    out = pd.DataFrame({
        "event_id": market_id.astype(str), "market_id": market_id.astype(str), "selection": d["SELECTION_NAME"].astype(str), "selection_id": d["SELECTION_ID"].astype("int64"),
        "tab_number": pd.to_numeric(d["TAB_NUMBER"], errors="coerce"), "entry_ts": entry, "scheduled_ts": scheduled, "settle_ts": entry + SETTLE_DELAY,
        "quote_before_off": (scheduled <= entry).to_numpy(dtype=bool), "bsp": bsp.astype(float), "price": price.astype(float), "payoff": payoff.astype(float),
        "result": result.astype(str), "dead_heat": (won & (n_winners > n_places) & ~void).to_numpy(dtype=bool), "void": void.to_numpy(dtype=bool),
        "n_places": n_places, "n_winners": n_winners.astype("int64"), "n_runners": price.groupby(market_id).transform("size").astype("int64"),
        "book_sum": book.astype(float), "bsp_volume": volume, "max_stake": max_stake, "max_lay_liability": max_stake * (bsp - 1.0),
        "mbr": mbr, "venue": [venue_key(r) for r in mbr], "market": market,
        "track": d["TRACK"].astype(str), "state": state.astype(str), "race_no": pd.to_numeric(d["RACE_NO"], errors="coerce"),
        "market_name": d["WIN_MARKET_NAME"].astype(str), "meeting_date": d["LOCAL_MEETING_DATE"].astype(str),
        "win_market_id": d["WIN_MARKET_ID"].astype("int64").astype(str),
    }, index=d.index)
    for src, name in extra.items():
        out[name] = pd.to_numeric(d[src], errors="coerce") if src in d.columns else np.nan
    for src, name in (("RACING_TYPE", "racing_type"), ("RACE_TYPE", "race_type")):
        out[name] = d[src].astype(str) if src in d.columns else ""
    out["distance_m"] = pd.to_numeric(d["DISTANCE"], errors="coerce") if "DISTANCE" in d.columns else np.nan
    return out[out["entry_ts"].notna()]


@register
class BetfairBsp(MarketAdapter):
    id = "betfair_bsp"
    name = "Betfair Exchange starting prices, ANZ racing (Betfair hub files)"
    market_types = (MarketType.BETTING_EXCHANGE,)
    source_url = LISTING
    access = "keyless"
    kinds = (DataKind.EVENTS,)
    intervals = ("native",)
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "settlement"
    limitations = {MarketType.BETTING_EXCHANGE: (
        "BSP-fill research only: one reconciled starting price, summary volumes and the result per runner. No pre-off price ladder, no "
        "order-book replay, no in-play trading, no reduction factors for late withdrawals, and place-market dead heats are approximate. "
        "Coverage is Australian and New Zealand thoroughbred, harness and greyhound win/place markets from 2020 (New Zealand harness has no "
        "BSP); nothing from the UK, Ireland or other sports, because betfair.com's own files answer 403 'Betfair Restricted, Region: US' "
        "from this machine. Betfair does not accept US residents: data research only.")}
    verify_spec = (
        {"symbol": "ANZ_Thoroughbreds.WIN", "kind": "events", "interval": "native", "start": "2024-11-01", "end": "2024-11-08", "min_rows": 4500},
        {"symbol": "ANZ_Greyhounds.WIN", "kind": "events", "interval": "native", "start": "2026-10-01", "end": "2026-10-04", "min_rows": 2300},
        {"symbol": "ANZ_Harness.PLACE", "kind": "events", "interval": "native", "start": "2026-10-01", "end": "2026-10-08", "min_rows": 2100},
    )
    research_universes = {
        "anz_thoroughbred_win": {"symbols": ["ANZ_Thoroughbreds.WIN"], "interval": "native", "start": "2024-01-01", "end": "2025-01-01"},
        "anz_racing_win": {"symbols": ["ANZ_Thoroughbreds.WIN", "ANZ_Harness.WIN", "ANZ_Greyhounds.WIN"], "interval": "native",
                           "start": "2026-07-01", "end": "2026-10-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=1.0, timeout_s=120.0)     # static files of 3-22 MB each: slow and few
        self._files: set[str] | None = None

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        dataset, market = _parse_symbol(symbol)
        info = _DATASETS[dataset]
        fields = [f for f in _FIELDS[market] if info["in_play"] or not f.startswith("inplay")]
        return Instrument(
            adapter=self.id, symbol=f"{dataset}.{market}", market_type=MarketType.BETTING_EXCHANGE,
            name=f"Betfair {info['sport']} {market.lower()} markets, Australia & New Zealand, filled at BSP", base="runner", quote="AUD",
            multiplier=1.0, tick_size=0.01, min_notional=MIN_STAKE_AUD, settlement="binary",
            meta={"sport": info["sport"], "country": "AU, NZ", "market": market.lower(), "fill": "Betfair Starting Price", "fields": fields,
                  "history_from": "2020-01", "unit": "every market of this type in the dataset; start/end select the window by off time",
                  "in_play_fields": bool(info["in_play"] and market == "WIN"), "min_stake_verified": False,
                  "currency_note": "volumes are in the file's unstated currency, taken to be AUD (Betfair Australia)"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """All six instruments (three racing codes x win/place). The list is fixed; no request is made."""
        return [self.instrument(f"{dataset}.{market}") for dataset in _DATASETS for market in _MARKETS]

    def available_files(self, refresh: bool = False) -> set[str]:
        """File names the hub's listing page links to right now (one request, remembered for this instance)."""
        if self._files is None or refresh:
            page = self.http.get_text(LISTING)
            self._files = set(re.findall(r'href="[^"]*?/assets/([^"/]+\.(?:csv|zip))"', page))
            if not self._files:
                raise AdapterUnavailable(f"{self.id}: the hub listing at {LISTING} links to no data files")
        return self._files

    # ---- data ---------------------------------------------------------------------------------------------
    def _month_csv(self, dataset: str, year: int, month: int, zips: dict[str, zipfile.ZipFile]) -> bytes | None:
        """The raw CSV for one month: a stand-alone file for the current year, a member of the year's zip for past years."""
        files, name, archive = self.available_files(), f"{dataset}_{year}_{month:02d}.csv", f"{dataset}_{year}.zip"
        if name in files:
            return self.http.get_bytes(f"{ASSETS}/{name}")
        if archive not in files:
            return None                                             # not published (yet): the gap stays a gap
        if archive not in zips:
            zips[archive] = zipfile.ZipFile(io.BytesIO(self.http.get_bytes(f"{ASSETS}/{archive}")))
        for member in zips[archive].infolist():
            if member.filename.rsplit("/", 1)[-1] == name:
                if member.file_size > _MAX_MEMBER_BYTES:
                    raise ValueError(f"{archive}:{member.filename} claims {member.file_size} bytes; refusing to inflate it")
                return zips[archive].read(member)                   # read in memory, never extracted to disk
        return None

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Settled runners whose off time is in [start, end). `start=None` means the 31 days before `end`."""
        if kind is not DataKind.EVENTS:
            raise ValueError(f"{self.id} serves events only")
        if interval != "native":
            raise ValueError("interval must be 'native' (one row per runner per market)")
        dataset, market = _parse_symbol(symbol)
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now) if end is not None else now
        start = start if start is not None else end - pd.Timedelta(days=31)
        shift = pd.Timedelta(hours=6)                                # a meeting's date runs 06:00-06:00 Sydney time
        first = (start.tz_convert(TZ) - shift).tz_localize(None).to_period("M")
        last = ((end - pd.Timedelta(seconds=1)).tz_convert(TZ) - shift).tz_localize(None).to_period("M")
        if not any(f.startswith(dataset + "_") for f in self.available_files()):
            raise AdapterUnavailable(f"{self.id}: the hub listing no longer links to any {dataset} file")
        zips: dict[str, zipfile.ZipFile] = {}
        frames = []
        for period in pd.period_range(first, last, freq="M"):
            raw = self._month_csv(dataset, period.year, period.month, zips)
            if raw is not None:
                frames.append(normalise(pd.read_csv(io.BytesIO(raw), low_memory=False), market))
        if not frames:
            return pd.DataFrame({"event_id": pd.Series(dtype=str), "entry_ts": pd.Series(dtype="datetime64[ns, UTC]"),
                                 "settle_ts": pd.Series(dtype="datetime64[ns, UTC]"), "price": pd.Series(dtype=float), "payoff": pd.Series(dtype=float)},
                                index=pd.DatetimeIndex([], tz="UTC", name="ts"))
        out = pd.concat(frames, ignore_index=True)
        out = out[(out["entry_ts"] >= start) & (out["entry_ts"] < end)]
        out = out.drop_duplicates(["event_id", "selection_id"]).sort_values(["entry_ts", "event_id", "tab_number"], kind="stable")
        out.index = pd.DatetimeIndex(out["entry_ts"], name="ts")
        return out

    def live_quote(self, symbol: str) -> dict[str, Any]:
        raise AdapterUnavailable(f"{self.id}: historical settled markets only; Betfair's live API answers 403 from the US and needs an account")

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument, rate: float = 0.08) -> CostModel:
        """Commission at one Market Base Rate (default 8 %: Australian racing outside NSW/ACT since 2025-03-25).

        The rate depends on the state and the date, so a backtest across states should pass `cost_models()` to
        `run_bets` — the events' `venue` column selects the right model for every bet."""
        return CostModel(
            profit_fee_frac=float(rate),
            settlement=f"binary; market settles after the race (modelled as off + {int(SETTLE_DELAY.total_seconds() // 60)} min)",
            notes=(
                f"Commission {rate:.0%} of net winnings (Betfair Australia Market Base Rate). PUBLISHED: NSW and ACT racing 10 %; other "
                "Australian racing 8 % from 2025-03-25 (7 % before); racing outside Australia, incl. New Zealand, 6 % (5 % before) - Betfair hub "
                "commission page read 2026-11-20 and The Straight 2025-03-04. No spread or slippage is added: BSP is not a quote but the single "
                "price at which Betfair reconciles all starting-price backers and layers (plus unmatched exchange offers) at the off, and every "
                "SP order is matched at exactly that price, so a small BSP bet really receives it. ASSUMPTIONS: stakes are capped by the "
                f"events' max_stake = {BSP_PARTICIPATION:.0%} of the volume matched at BSP (a larger order would move the BSP; the files do not say "
                f"whether volume is counted once or twice); minimum stake AUD {MIN_STAKE_AUD:.0f} (not verifiable from the US); the New Zealand rate "
                "changed on the same day as the Australian one; pre-2025 rates are applied back to 2020. Betfair charges commission once per "
                "market on the NET winnings of all bets in it; the events carry `market_id`, so the event engine nets them the same way. "
                "NOT modelled: the Betfair Australia turnover charge, the premium charge / "
                "expert fee on very profitable accounts, loyalty discounts, and reduction factors after late withdrawals."),
            sources=(f"{HUB}/gettingStarted/commission/",
                     "https://thestraight.com.au/betfairs-commission-creep-increases-pressure-on-punters-and-turnover", LISTING))

    def cost_models(self, instrument: Instrument | None = None) -> dict[str, CostModel]:
        """One model per Market Base Rate, keyed like the events' `venue` column (pass this mapping to `run_bets`)."""
        instrument = instrument or self.instrument("ANZ_Thoroughbreds.WIN")
        return {venue_key(rate): self.cost_model(instrument, rate) for rate in _RATES}
