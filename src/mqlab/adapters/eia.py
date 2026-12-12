"""EIA (US Energy Information Administration) — daily energy spot benchmarks: WTI and Brent crude, Henry Hub
natural gas, New York gasoline and heating oil. Reference prices, not tradable instruments. Needs a free key
(EIA_API_KEY), sent in the `X-Api-Key` header, never in the URL.

Source: https://api.eia.gov/v2 (https://www.eia.gov/opendata/documentation.php). On 2026-12-03 the key was accepted
(the catalogue routes answered) but every `/data/` route returned HTTP 503 from EIA's servers, so no price data had
been retrieved when this was written: `python -m mqlab verify eia` records whatever the source does now.

Bars: open = high = low = close = the published spot price; volume 0. WTI was negative on 20 April 2020, so frames
carry `allow_nonpositive`. EIA publishes a day's price on a later business day (weekly for some series).
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd

from mqlab.adapters.base import MarketAdapter, register
from mqlab.costs import CostModel
from mqlab.http import Http
from mqlab.types import DataKind, Instrument, MarketType, to_utc_index

BASE = "https://api.eia.gov/v2"
#: symbol -> (route, EIA series id, description)
SERIES = {
    "WTI": ("petroleum/pri/spt", "RWTC", "WTI crude oil spot, Cushing, dollars per barrel"),
    "BRENT": ("petroleum/pri/spt", "RBRTE", "Brent crude oil spot, Europe, dollars per barrel"),
    "HENRY_HUB": ("natural-gas/pri/fut", "RNGWHHD", "Henry Hub natural gas spot, dollars per million Btu"),
    "GASOLINE_NY": ("petroleum/pri/spt", "EER_EPMRU_PF4_Y35NY_DPG", "New York Harbor conventional gasoline spot, dollars per gallon"),
    "HEATING_OIL_NY": ("petroleum/pri/spt", "EER_EPD2F_PF4_Y35NY_DPG", "New York Harbor No. 2 heating oil spot, dollars per gallon"),
}


@register
class Eia(MarketAdapter):
    id = "eia"
    name = "EIA daily energy spot benchmarks (WTI, Brent, Henry Hub, gasoline, heating oil)"
    market_types = (MarketType.COMMODITY,)
    source_url = BASE
    access = "free_key"
    env_keys = ("EIA_API_KEY",)
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    fidelity = "bars"
    limitations = {MarketType.COMMODITY: "spot benchmark prices only: reference series, not tradable (trade the future or an ETF), no volume"}
    verify_spec = (
        {"symbol": "WTI", "kind": "bars", "interval": "1d", "start": "2020-04-01", "end": "2020-05-01", "min_rows": 20},
        {"symbol": "HENRY_HUB", "kind": "bars", "interval": "1d", "start": "2023-01-01", "end": "2023-04-01", "min_rows": 55},
    )

    def __init__(self) -> None:
        self.http = Http(min_interval_s=0.8, timeout_s=60.0)

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in SERIES:
            raise KeyError(f"eia: unknown series {symbol!r}; known: {sorted(SERIES)}")
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.COMMODITY, name=SERIES[symbol][2], base=symbol, quote="USD",
                          settlement="none", tradable=False, meta={"eia_series": SERIES[symbol][1], "route": SERIES[symbol][0]})

    def list_instruments(self, **_: Any) -> list[Instrument]:
        """The five curated spot benchmarks in `SERIES`."""
        return [self.instrument(s) for s in SERIES]

    def fetch(self, symbol: str, kind: DataKind, start: pd.Timestamp | None, end: pd.Timestamp | None, interval: str) -> pd.DataFrame:
        if kind is not DataKind.BARS or interval != "1d":
            raise ValueError("eia adapter serves daily series only")
        self.require()
        route, series, _ = SERIES[self.instrument(symbol).symbol]
        params: dict[str, Any] = {"frequency": "daily", "data[0]": "value", "facets[series][]": series, "sort[0][column]": "period",
                                  "sort[0][direction]": "asc", "length": 5000}
        if start is not None:
            params["start"] = start.strftime("%Y-%m-%d")
        if end is not None:
            params["end"] = (end - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d")      # `end` is exclusive, EIA's inclusive
        rows, offset = [], 0
        while True:
            body = self.http.get_json(f"{BASE}/{route}/data/", params={**params, "offset": offset}, headers={"X-Api-Key": os.environ["EIA_API_KEY"]})
            page = (body.get("response") or {}).get("data")
            if page is None:
                raise ValueError(f"eia returned no data block for {symbol}: {str(body)[:200]}")
            rows.extend(page)
            offset += len(page)
            if len(page) < 5000:
                break
        frame = pd.DataFrame(rows, columns=["period", "value"])
        value = pd.to_numeric(frame["value"], errors="coerce")
        out = pd.DataFrame({"open": value, "high": value, "low": value, "close": value, "volume": 0.0})
        out.index = to_utc_index(frame["period"])
        out = out.dropna(subset=["close"])
        out.attrs["allow_nonpositive"] = True
        return out

    def cost_model(self, instrument: Instrument) -> CostModel:
        return CostModel(notes="Reference series: not tradable, so no costs apply. Trade the matching future or ETF instead.")
