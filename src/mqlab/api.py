"""The single research API. Everything a notebook or an automated research loop needs goes through `Lab`.

    from mqlab import Lab
    lab = Lab()
    lab.adapters()                                        # what markets are wired in, and whether they can run here
    bars = lab.history("binance:BTCUSDT", start="2024-01-01", end="2024-06-30", interval="1d")
    res = lab.backtest("ts_momentum", ["binance:BTCUSDT", "binance:ETHUSDT"], start="2022-01-01", end="2024-12-31",
                       params={"lookback": 60})
    res.metrics, res.costs
    lab.coverage()                                        # the machine-readable support registry
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

from mqlab import adapters, registry, settings, strategies
from mqlab.costs import CostModel
from mqlab.engines import BacktestResult
from mqlab.engines import vector
from mqlab.types import DataKind, Instrument

_INTERVAL_DELTA = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "8h": "8h", "1d": "1D", "1w": "7D"}


def accrue_to_bars(rate: pd.Series, bar_index: pd.DatetimeIndex, interval: str) -> pd.Series:
    """Funding paid over each bar. Bars are stamped at their start and closes are at start + interval, so the
    amount for bar t is the sum of funding payments after the previous close and up to this bar's close."""
    if rate.empty:
        return pd.Series(0.0, index=bar_index)
    closes = bar_index + pd.Timedelta(_INTERVAL_DELTA.get(interval, "1D"))
    cumulative = rate.sort_index().cumsum()
    at_close = cumulative.reindex(cumulative.index.union(closes)).ffill().reindex(closes).fillna(0.0)
    accrued = at_close.diff().fillna(0.0)
    accrued.index = bar_index
    return accrued


@dataclass
class BacktestInputs:
    prices: pd.DataFrame
    volumes: pd.DataFrame | None
    funding: pd.DataFrame | None
    models: dict[str, CostModel]
    multipliers: dict[str, float]
    periods_per_year: float
    interval: str
    features: dict[str, pd.DataFrame] | None = None     # extra inputs for generated signals: see Lab.signal_features
    bars_per_day: float = 1.0                           # bars in one trading day: market impact is measured against a day's volume
    spreads: pd.DataFrame | None = None                 # half-spread in bps per bar and instrument (NaN = the cost model's figure): see Lab.backtest_inputs

    def head(self, count: int) -> "BacktestInputs":
        """The first `count` bars of everything: what a signal may see when history is cut there."""
        cut = lambda f: None if f is None else f.iloc[:count]  # noqa: E731
        return dataclasses.replace(self, prices=self.prices.iloc[:count], volumes=cut(self.volumes), funding=cut(self.funding),
                                   features=None if self.features is None else {k: v.iloc[:count] for k, v in self.features.items()},
                                   spreads=cut(self.spreads))

    def metadata(self, strategy: str, params: Mapping[str, Any]) -> dict[str, Any]:
        return {"strategy": strategy, "params": params, "instruments": list(self.prices.columns), "interval": self.interval,
                "start": str(self.prices.index[0]), "end": str(self.prices.index[-1]),
                "data_manifests": self.prices.attrs.get("manifests", []), "liquidity_data": self.volumes is not None}

    def run(self, weights: pd.DataFrame, strategy: str, params: Mapping[str, Any], capital: float | None = None,
            lag: int = 1, *, gross_target_limit: float | None = None) -> BacktestResult:
        """`capital` defaults to `costs.account_size` in lab.toml: minimum fees weigh on a small account and market impact
        on a large one, so a result only describes an account of about the size it was run at."""
        capital = float(settings.get("costs", "account_size")) if capital is None else capital
        return vector.run_weights(self.prices, weights, self.models, volumes=self.volumes, funding=self.funding,
                                  multipliers=self.multipliers, capital=capital, periods_per_year=self.periods_per_year,
                                  lag=lag, meta=self.metadata(strategy, params), gross_target_limit=gross_target_limit,
                                  bars_per_day=self.bars_per_day, spreads=self.spreads)


class Lab:
    def __init__(self, db_path: str | None = None):
        self._db_path = db_path
        self._db = None

    # ---- discovery ----------------------------------------------------------------------------------------
    def adapters(self) -> list[dict[str, Any]]:
        out = []
        for adapter_id in adapters.adapter_ids():
            a = adapters.get(adapter_id)
            ok, why = a.available()
            out.append({"id": a.id, "name": a.name, "market_types": [m.value for m in a.market_types], "access": a.access,
                        "available": ok, "unavailable_reason": why, "kinds": [k.value for k in a.kinds], "intervals": list(a.intervals)})
        return out

    def adapter(self, adapter_id: str) -> adapters.MarketAdapter:
        return adapters.get(adapter_id)

    def instruments(self, adapter_id: str, **filters: Any) -> list[Instrument]:
        return adapters.get(adapter_id).list_instruments(**filters)

    def instrument(self, instrument_id: str) -> Instrument:
        adapter_id, symbol = adapters.split_id(instrument_id)
        return adapters.get(adapter_id).instrument(symbol)

    # ---- data ---------------------------------------------------------------------------------------------
    def history(self, instrument_id: str, kind: str | DataKind = "bars", start: Any = None, end: Any = None, interval: str = "1d",
                refresh: bool = False) -> pd.DataFrame:
        adapter_id, symbol = adapters.split_id(instrument_id)
        return adapters.get(adapter_id).history(symbol, kind, start, end, interval, refresh)

    def panel(self, instrument_ids: Sequence[str], start: Any = None, end: Any = None, interval: str = "1d", field: str = "close",
              refresh: bool = False) -> pd.DataFrame:
        """One column per instrument on a shared UTC index (outer join; gaps stay NaN and are never forward-filled here).
        `panel.attrs["manifests"]` lists the data files behind it."""
        frames, manifests = {}, []
        for instrument_id in instrument_ids:
            bars = self.history(instrument_id, "bars", start, end, interval, refresh)
            column = adapters.get(adapters.split_id(instrument_id)[0]).price_field if field == "close" else field
            frames[instrument_id] = bars[column]    # "close" means each adapter's marking price (total-return where income is paid separately)
            manifests.append(bars.attrs.get("manifest", {}))
        panel = pd.DataFrame(frames).sort_index()
        panel.attrs["manifests"] = manifests
        return panel

    # ---- simulation ---------------------------------------------------------------------------------------
    def _periods_per_year(self, instrument_ids: Sequence[str], interval: str, index: pd.DatetimeIndex) -> float:
        values = {adapters.get(adapters.split_id(i)[0]).annualization(interval) for i in instrument_ids}
        if len(values) == 1:
            return values.pop()
        span_years = (index[-1] - index[0]).total_seconds() / (365.25 * 86400) if len(index) > 1 else 0.0
        return (len(index) - 1) / span_years if span_years > 0 else max(values)  # mixed calendars: use what the joined index actually has

    def backtest(self, strategy: str, instruments: Sequence[str], start: Any = None, end: Any = None, interval: str = "1d",
                 params: Mapping[str, Any] | None = None, engine: str = "vector", capital: float | None = None, lag: int = 1,
                 liquidity: bool = True, costs: Mapping[str, CostModel] | CostModel | None = None) -> BacktestResult:
        """Run a registered strategy on real cached history with each venue's own cost model."""
        instruments = list(instruments)
        params = strategies.validate_params(strategy, dict(params or {}))
        capital = float(settings.get("costs", "account_size")) if capital is None else capital
        data = self.backtest_inputs(instruments, start, end, interval, liquidity, costs,
                                    needs_funding="funding" in strategies.STRATEGIES[strategy].needs)
        ctx: dict[str, Any] = {"periods_per_year": data.periods_per_year, "interval": interval}
        if data.funding is not None:
            ctx["funding"] = data.funding
        weights = strategies.run(strategy, data.prices, ctx, **params)
        if engine == "vector":
            return data.run(weights, strategy, params, capital, lag)
        if engine == "nautilus":
            from mqlab.engines import nautilus
            meta = data.metadata(strategy, params)
            if data.funding is not None:
                meta["warning"] = "funding is not applied by the nautilus bridge"
            if data.spreads is not None:    # the bridge charges each cost model's static half-spread on every bar
                meta["spread_warning"] = "dated half-spreads are not applied by the nautilus bridge: it charges the static figure"
            bars = {i: self.history(i, "bars", start, end, interval) for i in instruments}
            return nautilus.run_weights(bars, weights, data.models, interval=interval, capital=capital,
                                        periods_per_year=data.periods_per_year, lag=lag, meta=meta)
        raise ValueError(f"unknown engine {engine!r}; use 'vector' or 'nautilus'")

    def backtest_inputs(self, instruments: Sequence[str], start: Any, end: Any, interval: str, liquidity: bool = True,
                        costs: Mapping[str, CostModel] | CostModel | None = None, *, needs_funding: bool = False,
                        refresh: bool = False, features: bool = False) -> BacktestInputs:
        """Prepare the same market data and execution assumptions for registered and generated signals.
        `refresh` bypasses the cache: a forward (paper) step must see the newest bars, a backtest must be reproducible."""
        instruments = list(instruments)
        closes = self.panel(instruments, start, end, interval, "close", refresh)
        if closes.dropna(how="all").empty:
            raise ValueError("no price data for the requested instruments and dates")
        ppy = self._periods_per_year(instruments, interval, closes.index)
        models: dict[str, CostModel] = {}
        multipliers: dict[str, float] = {}
        for instrument_id in instruments:
            adapter_id, symbol = adapters.split_id(instrument_id)
            a = adapters.get(adapter_id)
            inst = a.instrument(symbol)
            multipliers[instrument_id] = inst.multiplier
            models[instrument_id] = costs if isinstance(costs, CostModel) else (costs or {}).get(instrument_id) or a.cost_model(inst)
        funding = None
        funded = [i for i in instruments if models[i].has_funding]
        if funded or needs_funding:
            columns = {}
            for instrument_id in instruments:
                adapter_id, symbol = adapters.split_id(instrument_id)
                a = adapters.get(adapter_id)
                if DataKind.FUNDING in a.kinds and (models[instrument_id].has_funding or needs_funding):
                    rate = a.history(symbol, DataKind.FUNDING, start, end, "native", refresh)["rate"]
                    columns[instrument_id] = accrue_to_bars(rate, closes.index, interval)
            if columns:
                funding = pd.DataFrame(columns, index=closes.index).reindex(columns=instruments).fillna(0.0)
            missing = [i for i in funded if i not in columns]
            if missing:
                raise ValueError(f"cost model says funding applies but the adapter provides no funding history: {missing}")
        volumes = None
        if liquidity:
            volumes = self.panel(instruments, start, end, interval, "volume")   # same files as the closes just fetched
            if not (volumes.fillna(0.0) > 0).any().any():
                volumes = None  # the source reports no volume (FX reference rates, yields): no liquidity constraint possible
        extra = self.signal_features(instruments, closes.index, start, end, interval, refresh) if features else None
        per_day = []
        for instrument_id in instruments:               # the fewest bars a day among the instruments: the larger impact charge
            a = adapters.get(adapters.split_id(instrument_id)[0])
            try:
                per_day.append(a.annualization(interval) / a.annualization("1d"))
            except Exception:
                per_day.append(1.0)
        return BacktestInputs(closes, volumes, funding, models, multipliers, ppy, interval, extra, max(1.0, min(per_day)),
                              self._half_spreads(instruments, closes.index, costs))

    @staticmethod
    def _half_spreads(instruments: Sequence[str], index: pd.DatetimeIndex,
                      costs: Mapping[str, CostModel] | CostModel | None) -> pd.DataFrame | None:
        """Dated half-spreads (bps) from adapters that publish them (`half_spreads(symbols, index)`), one column per
        instrument on the price index; NaN where there is no figure; None when no adapter offers any. An instrument
        whose cost model the caller supplied keeps that model's own figures (`costs=ZERO` stays frictionless)."""
        groups: dict[str, list[str]] = {}
        for instrument_id in dict.fromkeys(instruments):
            if not (isinstance(costs, CostModel) or (costs or {}).get(instrument_id)):
                groups.setdefault(adapters.split_id(instrument_id)[0], []).append(instrument_id)
        columns: dict[str, pd.Series] = {}
        for adapter_id, ids in groups.items():
            hook = getattr(adapters.get(adapter_id), "half_spreads", None)
            if hook is None:
                continue
            symbols = [adapters.split_id(i)[1] for i in ids]
            # Exact bars only (no fill in either direction): the figure for bar t is the adapter's figure for bar t.
            given = hook(symbols, index)
            frame = given.reindex(index=index, columns=symbols).astype(float)
            if given.notna().to_numpy().any() and not frame.notna().to_numpy().any():
                raise ValueError(f"{adapter_id}.half_spreads returned figures on no bar or symbol of the price panel (check its index and columns)")
            columns.update({i: frame[s] for i, s in zip(ids, symbols)})
        if not columns:
            return None
        return pd.DataFrame(columns, index=index).reindex(columns=list(dict.fromkeys(instruments)))

    #: Market-wide series offered to generated signals as `features["context"]`, by column name (with those of
    #: `mqlab.sources.market_context.SERIES`, added in `signal_features`).
    #: name -> (instrument, publication lag). "1D": a market close, usable from the next UTC midnight. "2B": published
    #: on the following business day after the US close (FRED), so usable two business days after its date.
    CONTEXT_SERIES = {"vix": ("yahoo:^VIX", "1D"), "vix3m": ("yahoo:^VIX3M", "1D"), "us10y_yield": ("yahoo:^TNX", "1D"),
                      "bond_vol_move": ("yahoo:^MOVE", "1D"), "dollar_index": ("yahoo:DX-Y.NYB", "1D"), "credit_hyg": ("yahoo:HYG", "1D"),
                      "btc_implied_vol": ("deribit:BTC-DVOL", "1D"), "eth_implied_vol": ("deribit:ETH-DVOL", "1D"),
                      "us2y_yield": ("fred:DGS2", "2B"), "yield_curve_10y_2y": ("fred:T10Y2Y", "2B"), "real_yield_10y": ("fred:DFII10", "2B"),
                      "breakeven_inflation_10y": ("fred:T10YIE", "2B"), "high_yield_spread": ("fred:BAMLH0A0HYM2", "2B"),
                      "fed_funds_rate": ("fred:DFF", "2B")}

    def signal_features(self, instruments: Sequence[str], index: pd.DatetimeIndex, start: Any, end: Any, interval: str,
                        refresh: bool = False) -> dict[str, pd.DataFrame]:
        """Inputs beyond closes, volumes and funding, all on the price index:
        `open`, `high`, `low` (one column per instrument, the same bars as the closes), `calendar` (where each bar sits
        in the US session and which scheduled events fall on its day: see mqlab/calendar_features.py; plus the Treasury
        auction days of `market_context.auction_flags`) and `context` (the market-wide daily series in CONTEXT_SERIES,
        and VVIX, SKEW, VIX9D and the latest 10- and 30-year auction bid-to-cover from `market_context.frame`). A context
        value dated day D is made available from 00:00 UTC of day D+1 (two business days later for series published the
        next business day) and carried forward: on daily bars that is at least a one-bar lag, on intraday bars it never
        leaks a value that had not been published yet. Then the per-instrument inputs the instruments have (earnings
        days, SEC fundamentals, CFTC positioning: see mqlab/instrument_inputs.py), each a frame with one column per
        instrument under a flat key. A series or source that cannot be fetched is left out, and named in
        `features["context"].attrs["missing"]`, rather than failing the run."""
        out = {field: self.panel(instruments, start, end, interval, field).reindex(index) for field in ("open", "high", "low")}
        columns, missing = {}, []
        for name, (instrument_id, lag) in self.CONTEXT_SERIES.items():
            try:
                adapter_id, symbol = adapters.split_id(instrument_id)
                if DataKind.BARS in adapters.get(adapter_id).kinds and not symbol.endswith("-DVOL"):
                    series = self.history(instrument_id, "bars", start, end, "1d", refresh)["close"]
                else:                                   # an index published as a curve (Deribit's implied-volatility index, column "dvol" = its close)
                    frame = self.history(instrument_id, "curve", start, end, "1d", refresh)
                    series = frame[next((c for c in ("dvol", "close") if c in frame.columns), frame.columns[0])]
                series.index = series.index.normalize() + (pd.offsets.BDay(2) if lag == "2B" else pd.Timedelta(days=1))
                series = series[~series.index.duplicated(keep="last")].sort_index()     # weekend values roll onto the same business day: keep the newest
                columns[name] = series.reindex(index.union(series.index)).ffill().reindex(index)
            except Exception as exc:
                missing.append(f"{name}: {type(exc).__name__}: {exc}"[:160])
        from mqlab.sources import market_context
        try:                                            # lagged one day inside; a stale series is refused and named
            wider = market_context.frame(index, refresh=refresh)
            columns.update({name: wider[name] for name in wider.columns})
            missing += list(wider.attrs.get("missing", []))
        except Exception as exc:
            missing.append(f"market_context: {type(exc).__name__}: {exc}"[:160])
        from mqlab.calendar_features import calendar_frame
        out["calendar"] = calendar_frame(index, interval)
        try:                                            # a schedule, announced about a week ahead: no lag
            auctions = market_context.auction_flags(index)
            out["calendar"] = pd.concat([out["calendar"], auctions], axis=1)
        except Exception as exc:
            missing.append(f"treasury auction days: {type(exc).__name__}: {exc}"[:160])
        from mqlab import instrument_inputs
        try:
            per_instrument, problems = instrument_inputs.build(instruments, index, interval, refresh)
        except Exception as exc:                        # build names its own failures; this is for one it did not foresee
            per_instrument, problems = {}, [f"instrument inputs: {type(exc).__name__}: {exc}"[:160]]
        out.update(per_instrument)
        out["context"] = pd.DataFrame(columns, index=index)
        out["context"].attrs["missing"] = missing + problems
        return out

    # ---- registry and experiments -------------------------------------------------------------------------
    def verify(self, adapter_ids: Sequence[str] | None = None, run_examples: bool = True, rebuild_coverage: bool = True) -> dict[str, Any]:
        from mqlab.verify import verify_adapters
        return verify_adapters(adapter_ids, run_examples, rebuild_coverage)

    def coverage(self, rebuild: bool = True) -> dict[str, Any]:
        return registry.build(write=rebuild)

    @property
    def db(self):
        if self._db is None:
            from mqlab.experiments import ExperimentDB
            self._db = ExperimentDB(self._db_path)
        return self._db

    # ---- the pipeline: idea -> test -> forward test (see mqlab.pipeline) -------------------------------------
    def run(self, proposer: str = "template", ideas: int = 3, universe: str | None = None, capital: float | None = None,
            llm: str | None = None) -> dict[str, Any]:
        """One pass of the whole lab: ideate, test, promote what passed, step every forward test, report.
        `llm` picks the model for the `spec` and `code` proposers, e.g. "opencode:opencode-go/deepseek-v4-pro" (see mqlab/llm.py)."""
        from mqlab import pipeline
        return pipeline.run(self, proposer, ideas, universe, capital, llm)

    def ideate(self, proposer: str = "template", n: int = 5, universe: str | None = None, llm: str | None = None) -> dict[str, Any]:
        from mqlab import pipeline
        return pipeline.ideate(self, proposer, n, universe, llm=llm)

    def allocate(self, **options: float) -> dict[str, Any]:
        """Size the active forward tests as one book (see mqlab/portfolio.py)."""
        from mqlab import portfolio
        return portfolio.allocate(self, **options)

    def test(self, ids: Sequence[int] | None = None, limit: int | None = None, retest: bool = False) -> dict[str, Any]:
        from mqlab import pipeline
        return pipeline.test(self, ids, limit, retest)

    def promote(self, ids: Sequence[int] | None = None, capital: float | None = None) -> dict[str, Any]:
        from mqlab import pipeline
        return pipeline.promote(self, ids, capital)

    def paper(self, ids: Sequence[int] | None = None) -> dict[str, Any]:
        from mqlab import pipeline
        return pipeline.paper(self, ids)

    def status(self) -> dict[str, Any]:
        from mqlab import pipeline
        return pipeline.status(self)
