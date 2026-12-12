"""FRED (Federal Reserve Economic Data) — daily macro and credit reference series: Treasury yields, the yield curve,
credit spreads, inflation breakevens, the policy rate, the dollar. Reference series, not tradable: they are inputs
to signals (`Lab.CONTEXT_SERIES`), not things a portfolio can hold.

Source: the public download behind every FRED graph, https://fred.stlouisfed.org/graph/fredgraph.csv. No key is
sent. Verified on 2026-12-03.

About the API key (FRED_API_KEY): FRED's keyed API accepts the key ONLY as a URL query parameter, and this project
does not put credentials in URLs, so the key is not used. What the key would add is ALFRED: each observation as it
was first published. Without it this adapter returns today's REVISED values, which matters for series that get
revised (GDP, payrolls, CPI). The curated series below are market prices and rates that are published once and
essentially never revised, which is why they are safe to use this way.

Timing: FRED publishes a daily observation on the next business day (Treasury yields at about 21:15 UTC), i.e. after
the next US equity close. `Lab.signal_features` therefore releases a FRED value two business days after its date.

Bars: open = high = low = close = the published value; volume 0. Values can be zero or negative (real yields, the
yield curve), so frames carry `allow_nonpositive`.
"""
from __future__ import annotations

import io
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SERIES = {
    "DGS2": "2-year Treasury constant-maturity yield, percent",
    "DGS10": "10-year Treasury constant-maturity yield, percent",
    "T10Y2Y": "10-year minus 2-year Treasury yield, percentage points",
    "T10Y3M": "10-year minus 3-month Treasury yield, percentage points",
    "DFII10": "10-year inflation-indexed Treasury (real) yield, percent",
    "T10YIE": "10-year breakeven inflation rate, percent",
    "DFF": "effective federal funds rate, percent",
    "SOFR": "secured overnight financing rate, percent",
    "BAMLH0A0HYM2": "ICE BofA US high-yield option-adjusted spread, percent (FRED serves only the last three years)",
    "BAMLC0A0CM": "ICE BofA US investment-grade corporate option-adjusted spread, percent (FRED serves only the last three years)",
    "VIXCLS": "CBOE volatility index, close",
    "DTWEXBGS": "nominal broad US dollar index",
    "DCOILWTICO": "WTI crude oil spot price, dollars per barrel",
}


@register
class Fred(MarketAdapter):
    id = "fred"
    name = "FRED daily macro and credit reference series (yields, curve, credit spreads, breakevens, dollar)"
    market_types = (MarketType.RATE,)
    source_url = BASE
    access = "keyless"
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    fidelity = "bars"
    limitations = {MarketType.RATE: "reference series, not tradable; values are as revised today, not as first published (point-in-time "
                                    "vintages need FRED's keyed API, which takes the key only in the URL and is therefore not used)"}
    verify_spec = (
        {"symbol": "DGS10", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2024-01-01", "min_rows": 245},
        {"symbol": "T10Y2Y", "kind": "bars", "interval": "1d", "start": "2019-08-01", "end": "2019-09-01", "min_rows": 20},
        {"symbol": "DFII10", "kind": "bars", "interval": "1d", "start": "2020-03-01", "end": "2020-04-01", "min_rows": 20},
    )

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.6)

    def instrument(self, symbol: str) -> Instrument:
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.RATE, name=SERIES.get(symbol, symbol), base=symbol, quote="",
                          settlement="none", tradable=False, meta={"revised": True, "publication_lag": "next business day"})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """The curated daily series in `SERIES`. Any other FRED series id can be requested directly."""
        return [self.instrument(s) for s in SERIES]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval != "1d":
            raise ValueError("fred adapter serves daily series only")
        params = {"id": symbol}
        if start is not None:
            params["cosd"] = start.strftime("%Y-%m-%d")
        if end is not None:
            params["coed"] = (end - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d")     # `end` is exclusive, FRED's coed inclusive
        text = self.http.get_text(BASE, params=params)
        frame = pd.read_csv(io.StringIO(text))
        if frame.shape[1] != 2 or symbol not in frame.columns:
            raise ValueError(f"fred returned no series for {symbol!r}: {text[:120]!r}")
        value = pd.to_numeric(frame[symbol], errors="coerce")                         # a holiday is published as "."
        out = pd.DataFrame({"open": value, "high": value, "low": value, "close": value, "volume": 0.0})
        out.index = to_utc_index(frame.iloc[:, 0])
        out = out.dropna(subset=["close"])
        if start is not None:                       # FRED ignores the requested window for series it only licenses recent history of
            out = out[out.index >= start.normalize()]
        if end is not None:
            out = out[out.index < end]
        out.attrs["allow_nonpositive"] = True
        return out

    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(notes="Reference series: not tradable, so no costs apply.")
