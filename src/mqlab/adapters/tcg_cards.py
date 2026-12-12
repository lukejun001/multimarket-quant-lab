"""Trading-card singles and sealed product — TCGplayer prices via TCGCSV's daily archive, plus MTGJSON dealer quotes. No key.

SOURCES
* TCGCSV (https://tcgcsv.com) republishes TCGplayer's catalogue and price guide once a day (about 20:00 UTC).
  Live JSON: `/tcgplayer/categories`, `/tcgplayer/{category}/groups`, `/tcgplayer/{category}/{group}/products|prices`.
  History: one archive per day since 2024-02-08, `/archive/tcgplayer/prices-YYYY-MM-DD.ppmd.7z` (2-4 MB, about 85 MB
  unpacked, one `YYYY-MM-DD/{category}/{group}/prices` JSON member per set). A price row is
  `{productId, subTypeName, lowPrice, midPrice, highPrice, marketPrice, directLowPrice}`.
* MTGJSON (https://mtgjson.com) `AllPrices.json.xz`: a rolling ~90 days of daily prices per Magic card and finish from
  several vendors, including Card Kingdom's BUYLIST — the price a dealer pays for the card today, i.e. a real bid.

SYMBOLS  `category/group/product` in TCGplayer's own ids, optionally `/SubType` (`Normal`, `Foil`, `Holofoil`,
`1st Edition`, ...). Without it: `Normal` if the product has one, else its only printing, else an error.

BARS (`DataKind.BARS`) — INDICATIVE, BUILT FROM A DAILY PRICE GUIDE, NOT FROM TRADES. The source has one snapshot
per day and no open, no traded range and no volume. A bar is therefore built exactly like this:
  * close = `marketPrice` (TCGplayer's average of recent completed sales) in that day's archive; no market price, no bar;
  * open  = close (there is no earlier observation inside the bar);
  * low   = `lowPrice`  (cheapest active listing, any condition) when it is at or below the close, else the close;
  * high  = `highPrice` (dearest active listing — often an absurd ask) when it is at or above the close, else the close;
  * volume = 0.0 (unknown; the engines then apply no liquidity constraint).
  So low/high are LISTING EXTREMES, not a traded range: do not feed them to range or volatility estimators. The raw
  fields are kept in `low_listing`, `mid_listing`, `high_listing`, `direct_low`; `asof` is the archive date used.
  Intervals: `1d` (one archive per day), `1w` (stamped Monday; built from ONE archive, the week's Sunday) and `1M`
  (stamped the 1st; built from ONE archive, the month's last day). If that archive does not exist the one or two
  days before it are tried. A weekly or monthly bar is thus a single period-end snapshot, not an aggregate.

DOWNLOAD BUDGET AND THE SOURCE'S RULES  TCGCSV answers HTTP 429 with "The archive should only be downloaded once. Do
not download the archives for the same dates repeatedly. Limit requests to 1 request every 5 seconds." to clients that
do otherwise (it did so to this adapter's first draft). So:
  * every request to tcgcsv.com is spaced 5.5 s apart, and archive requests are never retried;
  * an archive is downloaded AT MOST ONCE, ever. It is kept under `<cache>/tcg_cards/_archives/` (2-4 MB a day, oldest
    files dropped beyond `ARCHIVE_STORE_MAX_BYTES`), and the price rows of the curated sets plus every set asked for
    so far are kept in a small per-day Parquet file under `<cache>/tcg_cards/_days/` (about 150 kB a day). A set not
    yet extracted for a stored day is read from the stored archive; if that archive has been dropped the adapter
    raises rather than download the day again;
  * a window costs one archive per bar, and one fetch refuses to start more than `MAX_DOWNLOADS_PER_FETCH` downloads:
    use `1w` / `1M` or a shorter window;
  * `history(refresh=True)` — and therefore `verify()` — does NOT re-download archives. It makes one real request
    (the source's `last-updated.txt`) to prove the source is reachable, downloads only days never fetched before, and
    rebuilds the bars from the stored rows of the real archives. The catalogue pages are cached on disk for a week.
Reading PPMd-compressed 7z needs an external reader, because no pure-Python one (py7zr) is installed: 7-Zip (`7z`) is
used when found, else bsdtar (libarchive; Windows 10+ ships it as `System32\\tar.exe`). bsdtar 3.8.9 FAILS to decode
some archives part-way ("Failed to decode PPMd") that 7-Zip reads without error — measured: 2 of the 7 archives for
2024-09-20..26 — and with it those days are gaps. With neither program `available()` says so and `verify()` records it.

QUOTES (`DataKind.QUOTES`, Magic singles only, last ~90 days): bid = Card Kingdom buylist, ask = Card Kingdom retail
for the same printing and day (one dealer's two-sided quote), with TCGplayer's market price in `tcg_market`.
"""
from __future__ import annotations

import json
import lzma
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http, HttpError
from mqlab.paths import cache_dir
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

TCGCSV = "https://tcgcsv.com"
LIVE = f"{TCGCSV}/tcgplayer"
ARCHIVE = TCGCSV + "/archive/tcgplayer/prices-{day}.ppmd.7z"
MTGJSON = "https://mtgjson.com/api/v5"
FIRST_ARCHIVE = pd.Timestamp("2024-02-08", tz="UTC")
MAX_DOWNLOADS_PER_FETCH = 100
ARCHIVE_STORE_MAX_BYTES = 100 * 1024 * 1024
REQUEST_SPACING_S = 5.5
CATALOGUE_TTL_S = 7 * 86400
_ROW_COLUMNS = ["cat", "grp", "product", "subtype", "low", "mid", "high", "market", "direct_low"]
_BAR_COLUMNS = ["open", "high", "low", "close", "volume", "low_listing", "mid_listing", "high_listing", "direct_low", "asof"]

#: TCGplayer Marketplace seller fees (Level 1-4 sellers), as published on the fees help page and in the seller-blog notice
#: of the change effective 2026-02-10 (10.25 % -> 10.75 %, per-item cap 50 -> 75 USD). Read on 2026-11-20 through a web
#: search, because help.tcgplayer.com answers HTTP 403 to non-browser clients.
COMMISSION_FRAC, COMMISSION_CAP_USD = 0.1075, 75.0
PROCESSING_FRAC, PROCESSING_FIXED_USD = 0.025, 0.30
#: ASSUMPTIONS (not published prices): what shipping costs each way, and the price above which a single must be tracked.
SHIP_SINGLE_PLAIN_USD, SHIP_SINGLE_TRACKED_USD, TRACKING_FROM_USD, SHIP_SEALED_USD = 1.00, 5.00, 50.0, 12.00
#: ASSUMPTION where no dealer bid is measured: a buylist pays 60 % of the TCGplayer market price.
ASSUMED_BUYLIST_RATIO = 0.60
HALF_SPREAD_BPS = 200.0

#: The default set: well-known, actively listed singles and sealed boxes in three games. `buylist` is MEASURED:
#: the median of (Card Kingdom buylist / TCGplayer market price) over 2026-08-22..2026-11-20 from MTGJSON AllPrices.
_CURATED: dict[str, dict[str, Any]] = {
    "1/2708/226669": {"sub": "Normal", "sealed": False, "uuid": "10008e9d-123f-5892-898d-31393dd8762f", "buylist": 0.606},   # Jeweled Lotus
    "1/2655/214835": {"sub": "Normal", "sealed": False, "uuid": "583bf60c-cbde-52b0-8051-977206ef497b", "buylist": 0.589},   # Mana Crypt (2XM)
    "1/2809/239857": {"sub": "Normal", "sealed": False, "uuid": "03245f9c-8df0-5763-89fe-9fdfd55acfa0", "buylist": 0.683},   # Ragavan
    "1/3102/282800": {"sub": "Normal", "sealed": False, "uuid": "9408edd9-f629-5231-b827-1ea1211d1d90", "buylist": 0.733},   # Sheoldred
    "1/23019/487805": {"sub": "Normal", "sealed": False, "uuid": "78a27b2c-c2ae-5e62-a5a1-af239e8b4c4a", "buylist": 0.671},  # The One Ring
    "1/2809/236354": {"sub": "Normal", "sealed": True},       # Modern Horizons 2 draft booster box
    "1/3102/275403": {"sub": "Normal", "sealed": True},       # Dominaria United draft booster box
    "3/604/42382": {"sub": "Holofoil", "sealed": False},      # Charizard, Base Set (unlimited)
    "3/2848/246723": {"sub": "Holofoil", "sealed": False},    # Umbreon VMAX alternate art, Evolving Skies
    "3/23237/517045": {"sub": "Holofoil", "sealed": False},   # Charizard ex 199/165, Scarlet & Violet 151
    "3/2848/242436": {"sub": "Normal", "sealed": True},       # Evolving Skies booster box
    "3/23237/503313": {"sub": "Normal", "sealed": True},      # 151 Elite Trainer Box
    "3/17688/453470": {"sub": "Normal", "sealed": True},      # Crown Zenith Elite Trainer Box
    "2/23233/501748": {"sub": "Normal", "sealed": True},      # Yu-Gi-Oh! 25th Anniversary Rarity Collection booster box
    "2/330/21792": {"sub": "Unlimited", "sealed": False},     # Blue-Eyes White Dragon, LOB-001
}
_CURATED_GROUPS = sorted({tuple(int(x) for x in s.split("/")[:2]) for s in _CURATED})


def _parse(symbol: str) -> tuple[int, int, int, str | None]:
    parts = symbol.split("/")
    if len(parts) not in (3, 4) or not all(p.isdigit() for p in parts[:3]):
        raise KeyError(f"tcg_cards symbol must be 'category/group/product[/SubType]' in TCGplayer ids, got {symbol!r}")
    return int(parts[0]), int(parts[1]), int(parts[2]), (parts[3] if len(parts) == 4 else None)


def round_trip_cost_usd(price: float, sealed: bool, buylist_ratio: float | None = None) -> dict[str, float]:
    """What buying one item at the market price and selling it again at that price costs, in USD, by exit route.
    `ship_in`: postage paid when buying. `exit_marketplace`: commission (capped per item) + payment processing + postage
    out. `exit_buylist`: the dealer's discount to market, (1 - buylist ratio) x price, + postage out; no fees."""
    if sealed:
        ship_in = ship_out = SHIP_SEALED_USD
    else:
        ship_in, ship_out = SHIP_SINGLE_PLAIN_USD, (SHIP_SINGLE_TRACKED_USD if price >= TRACKING_FROM_USD else SHIP_SINGLE_PLAIN_USD)
    exit_marketplace = min(COMMISSION_FRAC * price, COMMISSION_CAP_USD) + PROCESSING_FRAC * price + PROCESSING_FIXED_USD + ship_out
    exit_buylist = (1.0 - (ASSUMED_BUYLIST_RATIO if buylist_ratio is None else buylist_ratio)) * price + ship_out
    return {"ship_in": ship_in, "exit_marketplace": exit_marketplace, "exit_buylist": exit_buylist, "marketplace": ship_in + exit_marketplace,
            "buylist": ship_in + exit_buylist, "cheapest": ship_in + min(exit_marketplace, exit_buylist)}


@register
class TcgCards(MarketAdapter):
    id = "tcg_cards"
    name = "Trading cards: TCGplayer price guide (TCGCSV daily archive) and MTGJSON dealer quotes"
    market_types = (MarketType.COLLECTIBLE,)
    source_url = TCGCSV
    access = "keyless"
    kinds = (DataKind.BARS, DataKind.QUOTES)
    intervals = ("1d", "1w", "1M")
    trading_days = 365.0
    session_hours = 24.0
    fidelity = "bars"
    limitations = {MarketType.COLLECTIBLE: (
        "listing-derived indicative prices (TCGplayer's market price = average of recent sales; low/high = listing extremes), not "
        "transaction prints; no volume, so no liquidity constraint and no capacity estimate; one snapshot per day and history only "
        "from 2024-02-08; weekly/monthly bars are single period-end snapshots; condition, edition and seller differences are averaged "
        "away; dealer bid/ask quotes exist only for Magic singles and only for the last ~90 days; physical items with shipping "
        "delays, grading risk and sales tax that are not modelled; reading the archive needs 7-Zip (or bsdtar, which cannot decode some days); "
        "the source allows each daily archive to be downloaded once, so a refresh re-reads stored archives instead of the network")}
    verify_spec = (
        {"symbol": "1/2708/226669", "kind": "bars", "interval": "1d", "start": "2024-09-20", "end": "2024-09-27", "min_rows": 6},
        {"symbol": "3/2848/242436", "kind": "bars", "interval": "1M", "start": "2024-03-01", "end": "2024-07-01", "min_rows": 4},
    )
    research_universes = {
        "liquid_cards_and_boxes": {"symbols": list(_CURATED), "interval": "1M", "start": "2024-02-01", "end": "2026-11-01"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=REQUEST_SPACING_S, timeout_s=120.0)
        self.archive_http = Http(min_interval_s=REQUEST_SPACING_S, timeout_s=180.0, retries=0)      # a refused archive is never asked for again
        self.archive_http._last, self.archive_http._lock = self.http._last, self.http._lock       # one shared 5.5 s spacing per host
        self._refresh = False
        self._memo: dict[str, Any] = {}
        self.downloads = 0                      # archives downloaded by this instance (tests assert the budget with it)

    # ---- availability -------------------------------------------------------------------------------------
    @staticmethod
    def _find_reader() -> tuple[str, str] | None:
        """("7z", path) or ("bsdtar", path): a program that can read 7z/PPMd. 7-Zip is preferred: libarchive 3.8.9's PPMd
        decoder fails part-way through some of these archives (2 of the 7 for 2024-09-20..26) that 7-Zip reads without error."""
        roots = [os.environ.get(k, "") for k in ("ProgramFiles", "ProgramFiles(x86)")]
        seven = [shutil.which(n) or "" for n in ("7z", "7zz", "7za", "7zr")] + [os.path.join(r, "7-Zip", "7z.exe") for r in roots if r]
        seven.append(os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "chocolatey", "tools", "7z.exe"))
        tars = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe"), shutil.which("bsdtar") or "", shutil.which("tar") or ""]
        for kind, candidates, args, marks in (("7z", seven, ["i"], ("7-Zip", "PPMD")), ("bsdtar", tars, ["--version"], ("bsdtar", "libarchive"))):
            for exe in candidates:
                if not exe or not os.path.isfile(exe):
                    continue
                try:
                    banner = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30).stdout
                except (OSError, subprocess.SubprocessError):
                    continue
                if all(m in banner for m in marks):
                    return kind, exe
        return None

    def _reader(self) -> tuple[str, str] | None:
        if "reader" not in self._memo:
            self._memo["reader"] = self._find_reader()
        return self._memo["reader"]

    def available(self) -> tuple[bool, str]:
        if not self._reader():
            return False, "no 7-Zip or bsdtar (libarchive) found to read TCGCSV's PPMd-compressed .7z archives, and py7zr is not installed"
        return super().available()

    def history(self, symbol: str, kind: DataKind | str = DataKind.BARS, start: Any = None, end: Any = None,
                interval: str = "1d", refresh: bool = False) -> pd.DataFrame:
        """As the base class. `refresh=True` rebuilds the frame and checks the source is reachable, but never downloads
        an archive a second time: TCGCSV forbids that (see the module docstring)."""
        self._refresh = bool(refresh)
        try:
            return super().history(symbol, kind, start, end, interval, refresh)
        finally:
            self._refresh = False

    # ---- catalogue (live) ---------------------------------------------------------------------------------
    def _live(self, path: str) -> list[dict[str, Any]]:
        if path not in self._memo:
            store = cache_dir() / self.id / "_catalogue" / (path.replace("/", "_") + ".json")
            fresh = store.is_file() and time.time() - store.stat().st_mtime < CATALOGUE_TTL_S and not path.endswith("prices")
            if fresh:
                self._memo[path] = json.loads(store.read_text(encoding="utf-8"))
            else:
                self._memo[path] = self.http.get_json(f"{LIVE}/{path}")["results"]
                if not path.endswith("prices"):
                    store.parent.mkdir(parents=True, exist_ok=True)
                    store.write_text(json.dumps(self._memo[path]), encoding="utf-8")
        return self._memo[path]

    def list_sets(self, category: int) -> list[dict[str, Any]]:
        """Every set (TCGplayer "group") of a game: groupId, name, abbreviation, publishedOn. Categories: 1 Magic, 2 Yu-Gi-Oh!, 3 Pokemon."""
        return self._live(f"{category}/groups")

    def _subtypes(self, cat: int, grp: int, product: int) -> list[str]:
        return sorted({p["subTypeName"] for p in self._live(f"{cat}/{grp}/prices") if p["productId"] == product})

    def _subtype(self, symbol: str) -> str:
        cat, grp, product, explicit = _parse(symbol)
        if explicit:
            return explicit
        if symbol in _CURATED:
            return _CURATED[symbol]["sub"]
        subtypes = self._subtypes(cat, grp, product)
        if "Normal" in subtypes or len(subtypes) == 1:
            return "Normal" if "Normal" in subtypes else subtypes[0]
        raise KeyError(f"{symbol}: product has printings {subtypes}; append one to the symbol, e.g. {symbol}/{subtypes[0] if subtypes else 'Normal'}")

    def instrument(self, symbol: str) -> Instrument:
        cat, grp, product, _ = _parse(symbol)
        subtype = self._subtype(symbol)
        found = [p for p in self._live(f"{cat}/{grp}/products") if p["productId"] == product]
        if not found:
            raise KeyError(f"{symbol}: no product {product} in TCGplayer group {cat}/{grp}")
        info = found[0]
        extended = {e["name"]: e["value"] for e in info.get("extendedData", [])}
        game = next((c for c in self._live("categories") if c["categoryId"] == cat), {})
        group = next((g for g in self.list_sets(cat) if g["groupId"] == grp), {})
        curated = _CURATED.get("/".join(symbol.split("/")[:3]), {})
        sealed = bool(curated.get("sealed", "Rarity" not in extended and "Number" not in extended))
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.COLLECTIBLE, name=f"{info['name']} [{group.get('name', grp)}] ({subtype})",
            base=info["name"], quote="USD", multiplier=1.0, tick_size=0.01, lot_size=1.0, settlement="physical",
            meta={"game": game.get("displayName") or game.get("name"), "category_id": cat, "set": group.get("name"), "group_id": grp,
                  "set_code": group.get("abbreviation"), "set_released": (group.get("publishedOn") or "")[:10], "product_id": product,
                  "card_name": info.get("cleanName") or info["name"], "number": extended.get("Number"), "rarity": extended.get("Rarity"),
                  "printing": subtype, "foil": subtype.lower() not in ("normal", "unlimited", "1st edition"), "sealed": sealed,
                  "url": info.get("url"), "mtgjson_uuid": curated.get("uuid"), "buylist_ratio_measured": curated.get("buylist"),
                  "bar_construction": "close=open=TCGplayer market price; low/high=cheapest/dearest active listing where they bound it; volume unknown (0)",
                  "adjusted": False})

    def list_instruments(self, category: int | None = None, group: int | None = None, **_: Any) -> list[Instrument]:
        """By default a curated set of 15 well-known singles and sealed boxes across Magic, Pokemon and Yu-Gi-Oh!.
        `category=` and `group=` together list every priced product and printing of one set (see `list_sets`)."""
        if category is None or group is None:
            return [self.instrument(s) for s in _CURATED]
        priced = sorted({(p["productId"], p["subTypeName"]) for p in self._live(f"{category}/{group}/prices") if p.get("marketPrice")})
        return [self.instrument(f"{category}/{group}/{product}/{subtype}") for product, subtype in priced]

    # ---- the per-day archive cache ------------------------------------------------------------------------
    def _days_dir(self) -> Path:
        path = cache_dir() / self.id / "_days"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _day_meta(self, day: str) -> dict[str, Any] | None:
        path = self._days_dir() / f"{day}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _is_cached(self, day: str, cat: int, grp: int) -> bool:
        meta = self._day_meta(day)
        if not meta:
            return False
        stuck = (self._reader() or ("", ""))[0] == meta.get("reader", "bsdtar")      # a better reader may get past a decode failure
        return meta["status"] == "missing" or f"{cat}/{grp}" in meta["groups"] or (stuck and f"{cat}/{grp}" in meta.get("unreadable", []))

    def _extract(self, archive: Path, day: str, groups: list[tuple[int, int]]) -> tuple[pd.DataFrame, set[tuple[int, int]], str]:
        """(price rows, the sets that were read, decode error or "") for `groups` from one day's stored archive. 7-Zip or bsdtar
        parses the archive and writes the requested members to a pipe: members are read in memory, nothing is unpacked to
        disk. A PPMd stream that fails part-way yields the members before the failure."""
        reader = self._reader()
        if not reader:
            raise AdapterUnavailable(f"{self.id}: no 7-Zip or bsdtar found to read .7z archives")
        kind, exe = reader
        members = [f"{day}/{c}/{g}/prices" for c, g in groups]
        if kind == "7z":      # members come out in archive order with no names, so read that order from the listing first
            listing = subprocess.run([exe, "l", "-ba", "-slt", str(archive)], capture_output=True, timeout=300)
            order = [ln[7:].strip().replace("\\", "/") for ln in listing.stdout.decode("utf-8", "replace").splitlines() if ln.startswith("Path = ")]
            if listing.returncode != 0 or not order:
                raise RuntimeError(f"{self.id}: archive {day} is not a readable 7z file: {listing.stderr.decode('utf-8', 'replace').strip()[-200:]}")
            names = [n for n in order if n in set(members)]
            proc = subprocess.run([exe, "x", "-so", str(archive), *names], capture_output=True, timeout=300) if names else None
            stderr = proc.stderr.decode("utf-8", "replace") if proc else ""
            error = "" if proc is None or proc.returncode == 0 else (stderr.strip()[-200:] or f"7z exit {proc.returncode}")
        else:
            proc = subprocess.run([exe, "-xOvf", str(archive), *members], capture_output=True, timeout=300)
            stderr = proc.stderr.decode("utf-8", "replace")
            if "Error opening archive" in stderr:
                raise RuntimeError(f"{self.id}: archive {day} is not a readable 7z file: {stderr.strip()[-200:]}")
            error = next((ln.strip() for ln in stderr.splitlines() if "Failed to decode" in ln), "")
            names = [m.group(1) for ln in stderr.splitlines() if (m := re.fullmatch(r"x (\S+/prices)", ln.strip()))]
        text, decoder, pos, documents = (proc.stdout.decode("utf-8", "replace") if proc else ""), json.JSONDecoder(), 0, []
        while pos < len(text):
            try:
                document, pos = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                error = error or "truncated member output"
                break
            documents.append(document)
            while pos < len(text) and text[pos].isspace():
                pos += 1
        if not error and len(names) != len(documents):
            raise RuntimeError(f"{self.id}: could not read archive {day}: {len(names)} members named, {len(documents)} parsed; {stderr[-300:]}")
        rows, read = [], set()
        for name, document in zip(names, documents):
            _, cat, grp, _ = name.split("/")
            read.add((int(cat), int(grp)))
            for r in document.get("results", []):
                rows.append((int(cat), int(grp), int(r["productId"]), str(r.get("subTypeName")), r.get("lowPrice"), r.get("midPrice"),
                             r.get("highPrice"), r.get("marketPrice"), r.get("directLowPrice")))
        frame = pd.DataFrame(rows, columns=_ROW_COLUMNS)
        frame[_ROW_COLUMNS[4:]] = frame[_ROW_COLUMNS[4:]].astype("float64")
        return frame, read, error

    def _archive_path(self, day: str) -> Path:
        path = cache_dir() / self.id / "_archives"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{day}.7z"

    def _trim_archives(self) -> None:
        files = sorted(self._archive_path("x").parent.glob("*.7z"), key=lambda f: f.stat().st_mtime)
        total = sum(f.stat().st_size for f in files)
        while files and total > ARCHIVE_STORE_MAX_BYTES:
            oldest = files.pop(0)
            total -= oldest.stat().st_size
            oldest.unlink()

    def _day(self, day: str, cat: int, grp: int) -> pd.DataFrame | None:
        """Rows of one set on one day (possibly empty), or None when no archive exists for that day or the set's member
        cannot be decoded (seen only with the bsdtar fallback, whose PPMd decoder fails part-way through some archives,
        e.g. 2024-09-20, that 7-Zip reads cleanly: the day is recorded as unreadable for that set and becomes a gap).
        Downloads the day's archive only if it has never been downloaded."""
        directory, key = self._days_dir(), f"{cat}/{grp}"
        meta = self._day_meta(day)
        if self._is_cached(day, cat, grp):
            if meta["status"] == "missing" or key in meta.get("unreadable", []):
                return None
            rows = pd.read_parquet(directory / f"{day}.parquet")
            return rows[(rows["cat"] == cat) & (rows["grp"] == grp)]
        stored = self._archive_path(day)
        if not stored.is_file():
            if meta and meta["status"] == "ok":
                raise ValueError(f"{self.id}: the archive for {day} was already downloaded once without set {key} and is no longer stored; "
                                 "TCGCSV asks that an archive be downloaded only once, so it is not fetched again")
            try:
                archive = self.archive_http.get_bytes(ARCHIVE.format(day=day))
            except HttpError as exc:
                if exc.status != 404:
                    raise
                if pd.Timestamp(day, tz="UTC") < pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3):     # an old day that will never appear
                    (directory / f"{day}.json").write_text(json.dumps({"status": "missing", "groups": []}), encoding="utf-8")
                return None
            self.downloads += 1
            partial = stored.with_suffix(".part")
            partial.write_bytes(archive)
            partial.replace(stored)
        groups = sorted({*_CURATED_GROUPS, (cat, grp), *(tuple(int(x) for x in g.split("/")) for g in (meta or {}).get("groups", []))})
        try:
            rows, read, error = self._extract(stored, day, groups)
        except RuntimeError as exc:
            if "not a readable 7z file" in str(exc):    # a truncated or error-page download: it does not count as downloaded
                stored.unlink(missing_ok=True)
            raise
        unreadable = [g for g in groups if g not in read] if error else []           # after a decode failure "not found" means nothing
        tmp = directory / f"{day}.parquet.tmp"
        rows.to_parquet(tmp)
        tmp.replace(directory / f"{day}.parquet")
        (directory / f"{day}.json").write_text(json.dumps({
            "status": "ok", "groups": [f"{c}/{g}" for c, g in groups if (c, g) not in unreadable], "unreadable": [f"{c}/{g}" for c, g in unreadable],
            "error": error, "reader": (self._reader() or ("", ""))[0], "archive_bytes": stored.stat().st_size, "source": ARCHIVE.format(day=day),
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stored.stat().st_mtime))}), encoding="utf-8")
        self._trim_archives()
        if (cat, grp) in unreadable:
            return None
        return rows[(rows["cat"] == cat) & (rows["grp"] == grp)]

    @staticmethod
    def _periods(start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> list[tuple[pd.Timestamp, list[pd.Timestamp]]]:
        """(bar stamp, archive days to try in order) for every COMPLETED bar stamped in [start, end)."""
        today = pd.Timestamp.now(tz="UTC").normalize()
        lo = max(start.normalize() + (pd.Timedelta(days=1) if start != start.normalize() else pd.Timedelta(0)), FIRST_ARCHIVE) if start is not None else FIRST_ARCHIVE
        hi = min(end, today) if end is not None else today
        day = pd.Timedelta(days=1)
        if interval == "1d":
            return [(d, [d]) for d in pd.date_range(lo, hi - pd.Timedelta(nanoseconds=1), freq="D")] if hi > lo else []
        if interval == "1w":
            first = (start.normalize() if start is not None else FIRST_ARCHIVE)
            stamps = [s for s in pd.date_range(first - 7 * day, hi, freq="W-MON") if (start is None or s >= start) and s + 7 * day <= today and (end is None or s < end)]
            return [(s, [d for d in (s + 6 * day, s + 5 * day, s + 4 * day) if d >= FIRST_ARCHIVE]) for s in stamps if s + 6 * day >= FIRST_ARCHIVE]
        if interval == "1M":
            first = (start.normalize() if start is not None else FIRST_ARCHIVE).replace(day=1)
            out = []
            for s in pd.date_range(first, hi, freq="MS"):
                nxt = s + pd.offsets.MonthBegin(1)
                if (start is not None and s < start) or (end is not None and s >= end) or nxt > today or nxt - day < FIRST_ARCHIVE:
                    continue
                out.append((s, [d for d in (nxt - day, nxt - 2 * day, nxt - 3 * day) if d >= FIRST_ARCHIVE]))
            return out
        raise ValueError("tcg_cards serves intervals 1d, 1w and 1M")

    # ---- data ---------------------------------------------------------------------------------------------
    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Bars: one archive per bar, see the module docstring for how a bar is built. Quotes: MTGJSON, daily."""
        if DataKind(kind) is DataKind.QUOTES:
            return self._quotes(symbol, start, end)
        cat, grp, product, _ = _parse(symbol)
        subtype = self._subtype(symbol)
        periods = self._periods(start, end, interval)
        if self._refresh:           # the one real request a refresh always makes; stored archives are never downloaded again
            self.http.get_text(f"{TCGCSV}/last-updated.txt")
        new = sum(1 for _, days in periods if not self._is_cached(f"{days[0]:%Y-%m-%d}", cat, grp))
        if new > MAX_DOWNLOADS_PER_FETCH:
            raise ValueError(f"{self.id}: this window needs {new} archive downloads (2-4 MB each); the limit per fetch is "
                             f"{MAX_DOWNLOADS_PER_FETCH}. Use interval '1w' or '1M', or a shorter window.")
        records = []
        for stamp, days in periods:
            for d in days:
                rows = self._day(f"{d:%Y-%m-%d}", cat, grp)
                if rows is None:
                    continue                       # no archive, or an undecodable one, for that day: try the day before (period bars only)
                row = rows[(rows["product"] == product) & (rows["subtype"] == subtype)]
                market = float(row["market"].iloc[0]) if len(row) else float("nan")
                if market > 0:
                    low, high = float(row["low"].iloc[0]), float(row["high"].iloc[0])
                    records.append({"ts": stamp, "open": market, "high": high if high >= market else market,
                                    "low": low if 0 < low <= market else market, "close": market, "volume": 0.0, "low_listing": low,
                                    "mid_listing": float(row["mid"].iloc[0]), "high_listing": high, "direct_low": float(row["direct_low"].iloc[0]),
                                    "asof": f"{d:%Y-%m-%d}"})
                break                              # the archive existed: a product without a market price that day has no bar
        if not records:
            return pd.DataFrame(columns=_BAR_COLUMNS, index=to_utc_index([]))
        frame = pd.DataFrame.from_records(records)
        frame.index = to_utc_index(frame.pop("ts"))
        return frame[_BAR_COLUMNS]

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """Indicative: TCGplayer's current market price widened by the assumed half-spread. One small request, no archive."""
        cat, grp, product, _ = _parse(symbol)
        subtype = self._subtype(symbol)
        self._memo.pop(f"{cat}/{grp}/prices", None)
        row = next((p for p in self._live(f"{cat}/{grp}/prices") if p["productId"] == product and p["subTypeName"] == subtype and p.get("marketPrice")), None)
        if row is None:
            raise AdapterUnavailable(f"{self.id}: no current market price for {symbol}")
        half = HALF_SPREAD_BPS / 1e4
        return {"bid": row["marketPrice"] * (1 - half), "ask": row["marketPrice"] * (1 + half), "ts": pd.Timestamp.now(tz="UTC").isoformat(),
                "source": "last_bar", "market": row["marketPrice"], "low_listing": row.get("lowPrice")}

    # ---- dealer quotes (MTGJSON) --------------------------------------------------------------------------
    def _mtgjson_uuid(self, symbol: str) -> str:
        cat, grp, product, _ = _parse(symbol)
        if cat != 1:
            raise ValueError(f"{self.id}: dealer quotes exist only for Magic singles (category 1); {symbol} is category {cat}")
        base = "/".join(symbol.split("/")[:3])
        if _CURATED.get(base, {}).get("uuid"):
            return _CURATED[base]["uuid"]
        if _CURATED.get(base, {}).get("sealed"):
            raise ValueError(f"{self.id}: no dealer quotes for sealed product {symbol}")
        code = next((g.get("abbreviation") for g in self.list_sets(1) if g["groupId"] == grp), None)
        if not code:
            raise ValueError(f"{self.id}: TCGplayer group {grp} has no set code to look up in MTGJSON")
        cards = json.loads(lzma.decompress(self.http.get_bytes(f"{MTGJSON}/{code}.json.xz")))["data"]["cards"]
        for card in cards:
            ids = card.get("identifiers", {})
            if str(product) in (ids.get("tcgplayerProductId"), ids.get("tcgplayerEtchedProductId")):
                return card["uuid"]
        raise ValueError(f"{self.id}: MTGJSON set {code} has no card with TCGplayer product id {product}")

    def _mtgjson_prices(self, uuid: str) -> dict[str, Any]:
        """The `paper` price block of one card from AllPrices.json.xz. The 48 MB file is stream-decompressed and scanned
        for the wanted card keys (never held whole, never written to disk); what was found is cached for the UTC day (a refresh does not re-read it)."""
        path = cache_dir() / self.id / "_mtgjson" / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}.json"
        cached = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if uuid in cached:
            return cached[uuid]
        wanted = {u: f'"{u}":'.encode() for u in {uuid, *cached, *(c["uuid"] for c in _CURATED.values() if c.get("uuid"))}}
        found: dict[str, Any] = {}
        decompressor, buffer, decoder = lzma.LZMADecompressor(), b"", json.JSONDecoder()
        response = self.http.request("GET", f"{MTGJSON}/AllPrices.json.xz", stream=True)
        try:
            for chunk in response.iter_content(1 << 20):
                buffer += decompressor.decompress(chunk)
                while len(found) < len(wanted):
                    hits = sorted((buffer.find(k), u) for u, k in wanted.items() if u not in found and k in buffer)
                    if not hits:
                        buffer = buffer[-64:]      # keep a tail in case a key straddles two chunks
                        break
                    position, u = hits[0]
                    body = buffer[position + len(wanted[u]):]
                    try:
                        found[u], _ = decoder.raw_decode(body.decode("utf-8", "ignore").lstrip())
                    except json.JSONDecodeError:
                        buffer = buffer[position:]  # the object is not complete yet: read more
                        break
                    buffer = body
                if len(found) == len(wanted):
                    break
        finally:
            response.close()
        merged = {**cached, **{u: (v.get("paper") or {}) for u, v in found.items()}}
        merged.setdefault(uuid, {})                # a card MTGJSON does not price: remembered, so the file is not re-read today
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged), encoding="utf-8")
        return merged[uuid]

    def _quotes(self, symbol: str, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        finish = "foil" if "foil" in self._subtype(symbol).lower() else "normal"
        paper = self._mtgjson_prices(self._mtgjson_uuid(symbol))
        dealer = paper.get("cardkingdom", {})
        series = {"bid": dealer.get("buylist", {}).get(finish, {}), "ask": dealer.get("retail", {}).get(finish, {}),
                  "tcg_market": paper.get("tcgplayer", {}).get("retail", {}).get(finish, {})}
        frame = pd.DataFrame({k: pd.Series(v, dtype="float64") for k, v in series.items()})
        frame.index = to_utc_index(frame.index)
        frame = frame.dropna(subset=["bid", "ask"]).sort_index()
        frame = frame[(frame["bid"] > 0) & (frame["ask"] >= frame["bid"])]
        if start is not None:
            frame = frame[frame.index >= start]
        if end is not None:
            frame = frame[frame.index < end]
        return frame

    # ---- frictions ----------------------------------------------------------------------------------------
    def cost_model(self, instrument: Instrument) -> CostModel:
        sealed, ratio = bool(instrument.meta.get("sealed")), instrument.meta.get("buylist_ratio_measured")

        def half_round_trip(price: float, quantity: float) -> float:
            return 0.5 * round_trip_cost_usd(price, sealed, ratio)["cheapest"] * abs(quantity)

        measured = (f"MEASURED for this card: Card Kingdom's buylist paid a median {ratio:.1%} of TCGplayer's market price over "
                    "2026-08-22..2026-11-20 (MTGJSON)" if ratio else
                    f"ASSUMED for this product (no dealer bid measured): a buylist pays {ASSUMED_BUYLIST_RATIO:.0%} of market")
        return CostModel(
            fee_fn=half_round_trip, half_spread_bps=HALF_SPREAD_BPS, max_participation=1.0,
            settlement="physical, by post: days to weeks between paying and holding, and between selling and being paid",
            notes=("The 'market price' is what buyers recently paid, not what a holder can sell for. Two exits are costed and the CHEAPER "
                   "is charged: (a) list on TCGplayer — PUBLISHED seller fees for Level 1-4 marketplace sellers since 2026-02-10: "
                   f"{COMMISSION_FRAC:.2%} commission capped at {COMMISSION_CAP_USD:.0f} USD per item plus {PROCESSING_FRAC:.1%} + "
                   f"{PROCESSING_FIXED_USD:.2f} USD payment processing (the lower pre-2026 rate of 10.25 % is NOT applied to earlier "
                   "years) — plus shipping; (b) sell to a dealer's buylist at its bid, no fees. " + measured + ". ASSUMPTIONS: shipping "
                   f"{SHIP_SINGLE_PLAIN_USD:.2f} USD per single each way ({SHIP_SINGLE_TRACKED_USD:.2f} tracked when the sale is "
                   f"{TRACKING_FROM_USD:.0f} USD or more), {SHIP_SEALED_USD:.2f} USD per sealed box each way; a further "
                   f"{HALF_SPREAD_BPS / 100:.0f} % per side for condition and for undercutting to sell (measured context: the cheapest "
                   "listing sits about 4 % under the market price for the curated products). The engines charge both sides alike, so "
                   "HALF of the round-trip cost is charged on the buy and half on the sell: the round-trip total is right, a position "
                   "never sold has paid only half. NOT MODELLED: sales tax, time to sell, returns, lost mail, grading."),
            sources=("https://help.tcgplayer.com/hc/en-us/articles/201357836-Fees",
                     "https://seller.tcgplayer.com/blog/important-changes-to-tcgplayer-direct-minimum-pricing-and-marketplace-fees",
                     f"{MTGJSON}/AllPrices.json.xz"))
