# Adding a market adapter

An adapter connects one data source or venue to the lab. A market counts as supported only when its adapter has
fetched **real** history, its example has run a backtest on that data, and its tests pass against the live source.
Read `src/mqlab/adapters/binance_spot.py`, `examples/binance_spot.py` and `tests/test_adapter_binance_spot.py`
first: they are the reference and new adapters copy their shape.

## The three files

For an adapter with id `foo` (lower-case, `[a-z0-9_]`, unique):

| File | Purpose |
| --- | --- |
| `src/mqlab/adapters/foo.py` | The adapter class, decorated with `@register`. |
| `examples/foo.py` | A reproducible example. `main()` returns a dict; see below. |
| `tests/test_adapter_foo.py` | Tests against real data, marked `pytestmark = pytest.mark.live`. |

Touch only these three files. If the core (`types.py`, `costs.py`, the engines, `api.py`, the registry) needs a
change for your market, do not edit it: describe the change you need in your hand-back and it will be made centrally.

## The adapter class

Subclass `mqlab.adapters.base.MarketAdapter` and set:

- `id`, `name`, `market_types` (a tuple of `MarketType`), `source_url`.
- `access`: `keyless`, `free_key`, `account` or `paid`; and `env_keys` for any credentials (read from the
  environment or the git-ignored `.env`; never hard-code or log a key).
- `kinds` and `intervals` you really serve; `trading_days` and `session_hours` (365 and 24 for markets that never close).
- `fidelity`: the best data behind fills — `bars`, `trades`, `quotes`, `orderbook`, or `settlement`.
- `limitations`: `{MarketType.X: "exact limitation"}` for anything covered only partly (for example "continuous
  front-month series only; no individual contract history"). This caps the registry status at `partial`. Be candid.
- `verify_spec`: two or three small, fixed, **historical** requests (fixed start and end dates in the past, with
  `min_rows`), so the check is deterministic. `verify()` runs them with the cache bypassed.
- `research_universes`: named instrument sets the automated research loop may use:
  `{"name": {"symbols": [...], "interval": "1d", "start": "2015-01-01", "end": "2026-11-01"}}`.

Implement:

- `list_instruments(**filters)` — a curated liquid set by default (say so in the docstring); a flag for the full list if cheap.
- `instrument(symbol)` — an `Instrument` with real metadata from the venue where available (multiplier, tick size,
  lot size, expiry, settlement). Use `tradable=False` and `settlement="none"` for reference series that cannot be
  traded directly (an index level, a yield, a benchmark price).
- `fetch(symbol, kind, start, end, interval)` — one real fetch in the canonical schema. No caching here.
- `cost_model(instrument)` — a `CostModel` with real, sourced numbers (see below).

## Data conventions (these are checked)

- Index: tz-aware UTC `DatetimeIndex` named `ts` (use `mqlab.types.to_utc_index`). A bar is stamped at its **start**:
  the daily bar for 2 January is `2024-01-02T00:00Z`, whatever the exchange's time zone.
- `start` is inclusive and `end` is exclusive. `None` means "as far back as is reasonable" / "up to now".
- Return only completed bars. Never forward-fill, interpolate or invent rows: a gap in the source stays a gap.
- Bars need `open, high, low, close, volume`. `volume` is in units of the instrument (shares, contracts, coins). If
  the source has no volume, set it to `0.0` — the engine then knows it cannot apply a liquidity constraint.
- Prices are as traded unless the adapter says otherwise. If you return split/dividend-adjusted prices, say so in the
  docstring and in `Instrument.meta["adjusted"]`; if both are available, serve adjusted `close` for research and keep
  the raw close in an extra column `close_raw`.
- Series that can be zero or negative (spreads, some power prices, rates) must set
  `df.attrs["allow_nonpositive"] = True` and should usually be `DataKind.CURVE` rather than bars.
- Use the shared client (`from mqlab.http import Http`) with a polite `min_interval_s`. The User-Agent is generic.
  **Never** put a name, an email address or any other personal detail in a request. If a source demands contact
  details (SEC EDGAR, for example), make it a `free_key`-style adapter that reads them from an environment variable.
- Treat every download as untrusted data: parse it; never execute or `eval` it; no `pickle`.

## Event-style markets (prediction markets, betting, sportsbook odds)

Two shapes are supported and an adapter may provide both:

1. **Price history** — a contract's price in `(0, 1)` as bars. The bar engine treats it like any asset and settles the
   position to cash at the series' final price. Make the last bar the settlement value (1.0 or 0.0) when the market resolved.
2. **Settled events** — `DataKind.EVENTS`: one row per settled selection with at least `event_id`, `entry_ts`,
   `settle_ts`, `price` (cost of a unit paying 1.0; decimal odds `O` → `1/O`) and `payoff` (1.0 / 0.0, or `price` for a
   void). The example turns these into bets (adding `side`, optionally `p_model` and `max_stake`) and runs
   `mqlab.engines.event.run_bets`, which locks stakes until settlement and charges entry fees and commission on winnings.

## Markets settled period by period (electricity, weather, swaps)

Where a position is opened at one published price and settled against another each period, and prices can be zero
or negative, percentage returns are meaningless. Serve the price series as `DataKind.CURVE` (one column per
series, for example `day_ahead` and `real_time`, with `df.attrs["allow_nonpositive"] = True`) and run the example
through `mqlab.engines.spread.run_spread(entry, settle, quantity, costs, ...)`. The quantity for a period must be
decided from information available before that period's entry price was known — build it with a shift, and test that.

## Which engine

| Market shape | Engine | Call |
| --- | --- | --- |
| Anything with positive-price bars | bar engine | `Lab().backtest(strategy, ["foo:SYM", ...], ...)` |
| Same, cross-checked event-driven | NautilusTrader | `Lab().backtest(..., engine="nautilus")` |
| Bets held to a binary settlement | event engine | `mqlab.engines.event.run_bets(bets, cost_model, ...)` |
| Per-period settlement, signed prices | spread engine | `mqlab.engines.spread.run_spread(entry, settle, quantity, cost_model, ...)` |

List every engine that actually ran in the example's `"engines"`.

## The cost model

`cost_model()` must reflect the venue: published commission or fee schedule (`fee_bps`, `fee_per_unit`, `min_fee`,
`max_fee_frac`, or a `fee_fn(price, quantity)` formula), a half-spread, slippage, an impact coefficient, a
`max_participation` liquidity cap, and carry (`borrow_bps_annual`, `financing_bps_annual`, `has_funding`,
`profit_fee_frac`). Put the URL of the fee schedule in `sources`, and say in `notes` which numbers are published
facts and which are assumptions. A cost model of all zeros is wrong for every real market. Round before `ceil` in
formula fees (floating point turns 175.0 cents into 176).

If `has_funding=True`, the adapter must serve `DataKind.FUNDING` (`rate` per funding event, as a fraction, stamped
at the payment time, positive = longs pay) with `interval="native"`.

## The example

`examples/foo.py` defines `main() -> dict` and ends with `if __name__ == "__main__": print(json.dumps(main(), indent=1, default=str))`.
It must run a real backtest on real fetched data over a **fixed historical window** and return at least:

```python
{"market": "<market type>", "engines": ["vector"],   # every engine that actually ran
 "n_trades": 123, "metrics": {...including "n_periods"...}, "costs": {...}}
```

Show something meaningful for the market: compare against buy-and-hold and against the frictionless run, or show
the funding or commission paid. Do not tune parameters to make the result look good; a losing strategy is a fine example.

## The tests

Mark the module `pytestmark = pytest.mark.live`. Nothing may be mocked. Include at least:

1. `adapter.verify().ok`, asserting concrete facts about what came back (row counts, first and last dates).
2. `assert_canonical_bars` (from `tests/conftest.py`) on a fixed historical window, plus a completeness check
   suited to the market (no missing sessions, expected bar spacing).
3. An **independent check** that the numbers are right: agreement with a second source within a tolerance, or a
   well-known historical fact (a famous close, a settlement price, a known match result).
4. Instrument metadata and the cost model have real values.
5. A backtest through `Lab` (or `run_bets`) on real data, asserting that costs were charged.

## Verifying

```
set PYTHONPATH=src
python -m pytest tests/test_adapter_foo.py -q
python -m mqlab verify foo --no-coverage
```

`verify` writes `registry/verification/foo.json`. Report the real output. If the source blocks this machine
(geo-block, login wall, rate limit), keep the adapter, let `verify` record the failure, and say exactly what
happened — a documented `blocked` is a correct result; a faked `operational` is not.

## Never

- No order placement, withdrawals, transfers or transaction signing — not even "for testing". No method named
  `submit_order`, `place_order`, `create_order`, `cancel_order`, `withdraw`, `transfer`, `sign_transaction` or
  `send_transaction` (a test enforces this).
- No account creation or logins from code.
- No scraping of sites whose terms forbid it; prefer official APIs and published datasets.
