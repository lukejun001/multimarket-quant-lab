"""Argentine peso per US dollar — official, parallel ("blue") and financial (CCL, MEP) rates, with real buy and sell quotes.

Sources (public, keyless, community-run aggregators; verified reachable from this machine on 2026-11-20):
  * ArgentinaDatos API (`api.argentinadatos.com/v1/cotizaciones/dolares/<casa>`): official retail, blue, contado con
    liquidación (CCL), bolsa (MEP) and wholesale rates, `compra` (buy) and `venta` (sell) per calendar day. Primary.
  * Bluelytics API (`api.bluelytics.com.ar/v2/evolution.json`): official and blue, `value_buy` / `value_sell`.
    Served as the `..._BLUELYTICS` symbols so the two can be compared.

WHAT A QUOTE MEANS. `bid` = the source's BUY quote (pesos a dealer pays you for one dollar); `ask` = its SELL quote
(pesos you pay for one dollar). Buying dollars and selling them back costs the whole spread. The quotes are what news
sites and aggregators collected from dealers ("cuevas"), banks and bond prices; they are NOT exchange prints, there is
no volume, and the blue market is informal.

WHO MAY TRANSACT (capital controls, the "cepo"): 2011-10-31 to 2015-12-16 and 2019-09-01 to 2025-04-14 individuals'
access to the OFFICIAL rate was rationed (USD 200 a month from 2019-10-28, and a 30 % "PAIS" tax plus income-tax
withholding on top from 2019-12-23), which is why the parallel rates trade at a premium (the "brecha"). The BLUE
dollar is an informal cash market that is not legal for most purposes. CCL and MEP are legal but done by buying a
bond for pesos and selling it for dollars at an Argentine broker (residents; minimum holding periods and per-person
restrictions have applied at times). The WHOLESALE rate (BCRA Communication A 3500) is the interbank market for
banks, importers and exporters only. None of these rates is freely accessible to a foreign individual.

WHAT THE HISTORY REALLY CONTAINS (measured on 2026-11-20; `quality()` recomputes it):
  * Before about 2018 both sources publish the official and blue rates ROUNDED TO WHOLE PESOS — a grid of 7-25 % at
    prices of 4-15 pesos — usually with buy equal to sell, and on some dozens of days per series in 2012-2014 with buy
    ABOVE sell (a rounding artefact). The 2011-2017 rows are therefore coarse levels, not real two-sided quotes.
    The wholesale series has cent precision from 2011, but ArgentinaDatos' copy is STALE from 2023-12-13 to 2024-01-10
    (it repeats 365.45/366.45 through the December 2023 devaluation, which the official retail series shows on the day).
  * CCL (from 2013-01-02) and MEP (from 2018-10-29) are a single value (buy = sell) until 2023-09-08; real two-sided
    quotes exist only after that.
  * The two sources are IDENTICAL to the peso for 2011-2022 (one evidently back-filled from the other or from the
    same origin), so they are independent evidence only from 2023 onward, where they differ by under 1 % on most days.
  * ArgentinaDatos carries a row for every calendar day (weekends and holidays repeat the last quote).

WHAT THIS ADAPTER DOES WITH THAT (and nothing more):
  * Saturday and Sunday rows are dropped (carried values, not quotes). Weekday public holidays cannot be told apart
    from a quiet day and remain as the source gives them.
  * Rows with buy above sell are dropped: a crossed pair is not a two-sided quote. Rows with buy equal to sell are
    KEPT and flagged `two_sided = False`; a cost measured from them would be zero, which is wrong, so cost estimates
    use `two_sided` rows only.
  * The current Buenos Aires day is never returned (its quote can still change).
  * `DataKind.QUOTES` (interval `1d`): `bid`, `ask`, `mid`, `spread_bps` (= (ask - bid) / mid x 10,000), `two_sided`.
  * `DataKind.BARS` (interval `1d`): ONE observation a day exists, so open = high = low = close = the mid quote, with
    `bid` and `ask` alongside and `volume` 0.0 (none is published). A bar is stamped 00:00Z on the Argentine date.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from mqlab.adapters.base import AdapterUnavailable, MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

ARGENTINADATOS = "https://api.argentinadatos.com/v1/cotizaciones/dolares"
BLUELYTICS = "https://api.bluelytics.com.ar/v2/evolution.json"
LOCAL_TZ = "America/Argentina/Buenos_Aires"
#: The fixed window over which `cost_model()` measures the buy/sell spread (so the number is reproducible).
COST_WINDOW = ("2011-01-01", "2026-11-01")

_CEPO = "capital controls 2011-10-31 to 2015-12-16 and 2019-09-01 to 2025-04-14"
#: symbol -> source, source key, name, who may transact, assumed commission (bp per side) on top of the measured spread
_SERIES: dict[str, dict[str, Any]] = {
    "USDARS_OFFICIAL": dict(src="argentinadatos", key="oficial", name="USD/ARS official retail rate (bank counter)", inception="2011-01-03", fee_bps=0.0,
                            access=f"Argentine residents at banks; rationed under {_CEPO} (USD 200 a month from 2019-10-28; 30 % PAIS tax plus "
                                   "income-tax withholding on purchases from 2019-12-23 to 2024-12-22, not included in the quote)"),
    "USDARS_BLUE": dict(src="argentinadatos", key="blue", name="USD/ARS parallel ('blue') cash rate", inception="2011-01-03", fee_bps=0.0,
                        access="informal cash market at street dealers (cuevas); not legal for most purposes; no size, counterparty or settlement guarantees"),
    "USDARS_CCL": dict(src="argentinadatos", key="contadoconliqui", name="USD/ARS contado con liquidación (bond-implied, dollars delivered abroad)", inception="2013-01-02", fee_bps=50.0,
                       access="legal; executed by buying a bond for pesos and selling it for dollars abroad through an Argentine broker; residents and local "
                              "companies, subject to holding periods and cross-restrictions with the official market that changed many times"),
    "USDARS_MEP": dict(src="argentinadatos", key="bolsa", name="USD/ARS MEP / dólar bolsa (bond-implied, dollars delivered in Argentina)", inception="2018-10-29", fee_bps=50.0,
                       access="legal; executed by buying a bond for pesos and selling it for dollars locally through an Argentine broker; residents with a "
                              "local brokerage and dollar bank account, subject to a minimum holding period ('parking') at times"),
    "USDARS_WHOLESALE": dict(src="argentinadatos", key="mayorista", name="USD/ARS wholesale interbank rate (BCRA Com. A 3500 reference)", inception="2011-01-03", fee_bps=0.0,
                             access="banks, importers and exporters in the regulated interbank market (MAE/MLC); not available to individuals"),
    "USDARS_OFFICIAL_BLUELYTICS": dict(src="bluelytics", key="Oficial", name="USD/ARS official retail rate (Bluelytics)", inception="2011-01-03", fee_bps=0.0,
                                       access="as USDARS_OFFICIAL; second source"),
    "USDARS_BLUE_BLUELYTICS": dict(src="bluelytics", key="Blue", name="USD/ARS parallel ('blue') cash rate (Bluelytics)", inception="2011-01-03", fee_bps=0.0,
                                   access="as USDARS_BLUE; second source"),
}
_MAIN = ("USDARS_OFFICIAL", "USDARS_BLUE", "USDARS_CCL", "USDARS_MEP")
_FEE_SOURCES = ("https://argentinadatos.com/docs/operations/get-cotizaciones-dolares-casa", "https://bluelytics.com.ar/#!/api",
                "https://www.bcra.gob.ar/PublicacionesEstadisticas/Tipos_de_cambios.asp")


@register
class ArgentinaFx(MarketAdapter):
    id = "argentina_fx"
    name = "Argentina: official vs blue vs CCL/MEP dollar (ArgentinaDatos, Bluelytics)"
    market_types = (MarketType.FX,)
    source_url = ARGENTINADATOS
    access = "keyless"
    kinds = (DataKind.QUOTES, DataKind.BARS)
    intervals = ("1d",)
    trading_days = 245.0          # weekdays with a quote, less roughly 15 Argentine public holidays
    session_hours = 6.0
    fidelity = "quotes"           # one dealer-quote pair a day, as collected by aggregator sites
    limitations = {MarketType.FX: "Informal and bond-implied quotes collected by aggregator sites, one buy/sell pair a day: not exchange prints, no "
                                  "volume, no intraday data. Access to every rate is restricted by Argentine regulation (the blue market is informal). "
                                  "Before about 2018 the official and blue quotes are rounded to whole pesos with buy = sell, and CCL/MEP have no "
                                  "two-sided quote before 2023-09-08; the two sources are identical for 2011-2022, so they cross-check each other "
                                  "only from 2023."}
    verify_spec = (
        {"symbol": "USDARS_BLUE", "kind": "quotes", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 250},
        {"symbol": "USDARS_OFFICIAL", "kind": "bars", "interval": "1d", "start": "2023-11-01", "end": "2024-01-01", "min_rows": 40},
        {"symbol": "USDARS_BLUE_BLUELYTICS", "kind": "quotes", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 235},
    )
    research_universes = {
        "usdars_parallel": {"symbols": ["USDARS_BLUE", "USDARS_OFFICIAL"], "interval": "1d", "start": "2018-06-01", "end": "2026-11-01",
                            "note": "restricted, informal market; quotes before 2018 are rounded to whole pesos and are left out"},
    }

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.5, timeout_s=60.0)

    # ---- instruments --------------------------------------------------------------------------------------
    def instrument(self, symbol: str) -> Instrument:
        if symbol not in _SERIES:
            raise KeyError(f"argentina_fx has no series {symbol!r}; available: {sorted(_SERIES)}")
        s = _SERIES[symbol]
        return Instrument(
            adapter=self.id, symbol=symbol, market_type=MarketType.FX, name=s["name"], base="USD", quote="ARS", settlement="physical",
            meta={"source": s["src"], "source_series": s["key"], "inception": s["inception"], "access": s["access"],
                  "quote_convention": "pesos per US dollar; bid = the source's buy quote, ask = its sell quote",
                  "volume": "none published", "data_quality": "see the adapter docstring and quality(); whole-peso rounding before about 2018"})

    def list_instruments(self, all: bool = False, **_: Any) -> list[Instrument]:
        """Official, blue, CCL and MEP from ArgentinaDatos by default; `all=True` adds the wholesale rate and the two Bluelytics series."""
        return [self.instrument(s) for s in (_SERIES if all else _MAIN)]

    # ---- data ---------------------------------------------------------------------------------------------
    def raw_quotes(self, symbol: str) -> pd.DataFrame:
        """Every row the source has for this series, untouched: `bid` (buy) and `ask` (sell) per calendar date. One request."""
        s = _SERIES[self.instrument(symbol).symbol]
        if s["src"] == "argentinadatos":
            rows = self.http.get_json(f"{ARGENTINADATOS}/{s['key']}")
            frame = pd.DataFrame({"bid": [r.get("compra") for r in rows], "ask": [r.get("venta") for r in rows]}, index=to_utc_index([r["fecha"] for r in rows]))
        else:
            rows = [r for r in self.http.get_json(BLUELYTICS) if r.get("source") == s["key"]]
            frame = pd.DataFrame({"bid": [r.get("value_buy") for r in rows], "ask": [r.get("value_sell") for r in rows]}, index=to_utc_index([r["date"] for r in rows]))
        frame = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    @staticmethod
    def _flags(raw: pd.DataFrame) -> pd.DataFrame:
        today = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).normalize().tz_localize("UTC")
        return pd.DataFrame({
            "weekend": raw.index.day_of_week >= 5, "unfinished": raw.index >= today,
            "invalid": raw["bid"].isna() | raw["ask"].isna() | (raw["bid"] <= 0) | (raw["ask"] <= 0),
            "crossed": raw["bid"] > raw["ask"], "one_sided": raw["bid"] == raw["ask"]}, index=raw.index)

    def _clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        flags = self._flags(raw)
        quotes = raw[~(flags["weekend"] | flags["unfinished"] | flags["invalid"] | flags["crossed"])].copy()
        quotes["mid"] = (quotes["bid"] + quotes["ask"]) / 2.0
        quotes["spread_bps"] = (quotes["ask"] - quotes["bid"]) / quotes["mid"] * 1e4
        quotes["two_sided"] = quotes["ask"] > quotes["bid"]
        return quotes

    def quality(self, symbol: str) -> dict[str, Any]:
        """What the source really holds for this series and what the adapter removes (one live request)."""
        raw = self.raw_quotes(symbol)
        flags = self._flags(raw)
        weekdays = ~(flags["weekend"] | flags["unfinished"])
        served = self._clean(raw)
        two = served[served["two_sided"]]
        whole = (raw[["bid", "ask"]] % 1 == 0).all(axis=1)
        return {"symbol": symbol, "raw_rows": int(len(raw)), "first": str(raw.index[0].date()), "last": str(raw.index[-1].date()),
                "weekend_rows_dropped": int(flags["weekend"].sum()), "crossed_rows_dropped": int((flags["crossed"] & weekdays).sum()),
                "crossed_years": sorted({int(y) for y in raw.index[flags["crossed"]].year}), "rows_served": int(len(served)),
                "one_sided_rows_kept": int((~served["two_sided"]).sum()), "two_sided_rows": int(len(two)),
                "first_two_sided": str(two.index[0].date()) if len(two) else None,
                "share_two_sided_by_year": {int(y): round(float(v), 3) for y, v in served["two_sided"].groupby(served.index.year).mean().items()},
                "share_whole_peso_quotes_by_year": {int(y): round(float(v), 3) for y, v in whole[weekdays].groupby(raw.index[weekdays].year).mean().items()}}

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        """Daily quotes (or the bars built from them) for Argentine dates in [start, end). See the module docstring for what is dropped."""
        if interval != "1d":
            raise ValueError("argentina_fx serves interval '1d' only (one quote pair per day)")
        if kind not in (DataKind.QUOTES, DataKind.BARS):
            raise ValueError(f"argentina_fx does not provide {kind.value}")
        quotes = self._clean(self.raw_quotes(symbol))
        if start is not None:
            quotes = quotes[quotes.index >= start]
        if end is not None:
            quotes = quotes[quotes.index < end]
        if kind is DataKind.QUOTES:
            return quotes[["bid", "ask", "mid", "spread_bps", "two_sided"]]
        mid = quotes["mid"]
        return pd.DataFrame({"open": mid, "high": mid, "low": mid, "close": mid, "volume": 0.0, "bid": quotes["bid"], "ask": quotes["ask"]}, index=quotes.index)

    def live_quote(self, symbol: str) -> dict[str, Any]:
        """The source's latest buy/sell pair (it may be today's, still changing). Read-only public data."""
        raw = self.raw_quotes(symbol)
        raw = raw[(raw["bid"] > 0) & (raw["ask"] >= raw["bid"])]
        if raw.empty:
            raise AdapterUnavailable(f"{self.id}: no valid quote for {symbol}")
        return {"bid": float(raw["bid"].iloc[-1]), "ask": float(raw["ask"].iloc[-1]), "ts": raw.index[-1].isoformat(), "source": "aggregator_quote"}

    # ---- frictions ----------------------------------------------------------------------------------------
    def measured_spread(self, symbol: str) -> dict[str, Any]:
        """The buy/sell spread measured on this series' real two-sided quotes over `COST_WINDOW` (cached history, so reproducible)."""
        quotes = self.history(symbol, DataKind.QUOTES, COST_WINDOW[0], COST_WINDOW[1], "1d")
        two = quotes[quotes["two_sided"]]
        return {"n_two_sided": int(len(two)), "n_quotes": int(len(quotes)), "first_two_sided": str(two.index[0].date()) if len(two) else None,
                "median_spread_bps": float(two["spread_bps"].median()) if len(two) else float("nan"),
                "by_year_median_bps": {int(y): round(float(v), 1) for y, v in two["spread_bps"].groupby(two.index.year).median().items()}}

    def cost_model(self, instrument: Instrument) -> CostModel:
        """The cost IS the dealer's spread, so it is measured from the data, not assumed: half the median (ask - bid) / mid
        over the two-sided quotes in `COST_WINDOW`. Studies that span years should charge each day's own bid and ask instead
        (the example does), because the spread moved between about 1 % and 5 % of the price."""
        s = _SERIES[instrument.symbol]
        m = self.measured_spread(instrument.symbol)
        if not m["n_two_sided"]:
            raise AdapterUnavailable(f"{self.id}: {instrument.symbol} has no two-sided quote in {COST_WINDOW}; a spread cannot be measured")
        bond = s["fee_bps"] > 0
        return CostModel(
            fee_bps=s["fee_bps"], half_spread_bps=round(m["median_spread_bps"] / 2.0, 2), slippage_bps=0.0, settlement="T+0 cash" if not bond else "T+1",
            notes=f"MEASURED, not assumed: half-spread = half the median quoted buy/sell spread of {m['median_spread_bps']:.0f} bp over {m['n_two_sided']} two-sided daily "
                  f"quotes from {m['first_two_sided']} (window {COST_WINDOW[0]} to {COST_WINDOW[1]}; median by year, bp: {m['by_year_median_bps']}). "
                  + ("ASSUMPTION: 50 bp a side of broker commission and market fees for the two bond trades behind a CCL/MEP conversion (retail brokers "
                     "charge roughly 0.1-0.6 % per bond leg). " if bond else "No separate commission: the dealer's margin is the spread. ")
                  + "No slippage or impact is added because no size or volume is published — real size in an informal market would move the price by an "
                    f"unknown amount. Access: {s['access']}.",
            sources=_FEE_SOURCES)
