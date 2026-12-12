# Data

No market data is stored in this repository. The lab fetches it at run time into `data/`, which is git-ignored. Each
source has its own terms of use. Read them before you run the lab: see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Back to the [README](../README.md) or the [guide](GUIDE.md).

## What needs a key

Keys are optional. Copy `.env.example` to `.env` and fill in only what you have. `.env` is git-ignored: never commit
it. A source whose key is missing reports `blocked` and names the variable it needs. Everything else keeps working.
`python -m mqlab doctor` lists which keys are set (names only) and what they unlock.

| Tier | Variables | What it unlocks |
| --- | --- | --- |
| **Nothing** | none | 32 of the 37 adapters. 40 of the 49 research universes: Yahoo (stocks, ETFs, FX, futures), Binance, OKX, US Treasury, CFTC, SEC, FINRA and more. FRED needs no key either. |
| **Free key** | `ALPACA_API_KEY` and `ALPACA_API_SECRET` | 7 research universes of US stocks and ETFs, including the 502-company S&P 500 universe, with bars from 2016, and live quotes for forward tests. Free paper account, email sign-up, no card, at the time of writing. |
| **Free key** | `TIINGO_API_KEY` | 1 more universe: 30+ years of daily bars. Free account at the time of writing. |
| **Free key** | `MASSIVE_API_KEY` | The Massive adapter (formerly Polygon.io): 2 years of minute bars. No research universe uses it. |
| **Free key** | `EIA_API_KEY` | The EIA adapter: energy series. No research universe uses it. |
| **Contact address** | `SEC_CONTACT_EMAIL` | Downloads from sec.gov (insider transactions, filings). It is your own address and is sent only to SEC hosts. |
| **Institutional** | WRDS account (`WRDS_USERNAME`; the password is stored by `wrds login`) | 1 research universe from licensed CRSP data. The `crsp` adapter. Not available to the public. |

The 37 adapters are 32 keyless, 4 with a free key (Alpaca, Tiingo, Massive, EIA) and 1 institutional (`crsp`). The 49
research universes are 40 with no key, 7 that need Alpaca, 1 that needs Tiingo and 1 that needs WRDS and CRSP.

Which universes are open for research on your machine also depends on `lab.toml`: `[access]` closes venues that do not
accept US residents (Hyperliquid, Binance futures, Deribit, OKX swaps), `max_cost_to_move` closes markets where costs
swamp the moves, and `testable_only` leaves out markets that fail a live probe. `python -m mqlab universes` shows each
market and the reason when it is closed.

Model keys (`OPENROUTER_API_KEY`, `NVIDIA_API_KEY` and so on) are not data keys. See the
[guide](GUIDE.md#models-optional). Some variables at the end of `.env.example` are reserved: no code reads them yet.

## Sources by kind

| Kind | Sources | Notes |
| --- | --- | --- |
| Prices | Yahoo Finance, Alpaca, Tiingo, Massive, Dukascopy (FX), crypto exchanges (Binance, OKX, Hyperliquid, Deribit, Coinbase), Cboe VIX futures | Alpaca also serves hourly and 15-minute bars. |
| Company filings | SEC EDGAR, for the 502 stocks | Earnings-release days (8-K item 2.02, by acceptance time) and eight fundamentals. Each is usable only from the day after it was filed. |
| Insider transactions | SEC quarterly Form 4 data sets, for the 502 stocks | Officer and director open-market purchases and sales. Usable from the day after filing. Needs `SEC_CONTACT_EMAIL`. |
| Short sales | FINRA, for stocks with a ticker history. No key. | The daily short-sale volume ratio from 2018-08 (trades reported to FINRA facilities only). Twice-monthly short interest and days to cover from 2017-12. Each is usable only after it was published. |
| Futures positioning | CFTC Commitments of Traders | 15 futures and currency instruments. |
| Macro release dates and auctions | ALFRED vintages; US Treasury | Release dates of five US reports (jobs, CPI, PCE, retail sales, advance GDP) since 2002. Treasury auction days and bid-to-cover ratios. |
| Volatility and rates | Cboe, US Treasury, credit spreads, the Federal Reserve | VIX, VIX3M, VIX9D, VVIX, SKEW, Treasury yields, credit spreads. The Fed meeting calendar from 2016. |
| Other markets | Power and gas markets, prediction and betting markets, DeFi pools, a few game economies | One adapter each. |

`docs/COVERAGE.md` lists every market with its status, the range its verification sample returned and its
limitations. It is built from `registry/coverage.json` by `python -m mqlab report`. Its date is in its first lines:
read it as a record of the last verification run, and re-run `python -m mqlab verify` to check one adapter on your
machine. `python -m mqlab adapters` shows which adapters can run on your machine now.

## Point-in-time rule

Every input is lagged to the time it became public. A filing is usable from the day after it was filed, a short
interest figure only after it was published. A signal that uses one of
these inputs never sees a number before the world did. The lab also re-runs every signal on shortened histories and
rejects it if an earlier decision changes (see [How ideas are judged](GUIDE.md#how-ideas-are-judged)).

The S&P 500 universe is fixed at the list as it stood at the end of 2015, including companies later bought or delisted,
so that the stock universe carries no survivorship.

## Licensed data

CRSP, through WRDS, is licensed for academic, non-commercial research and needs your own institution's subscription.

- It is written only under `data/` (git-ignored). Nothing from it is in this repository.
- It must never be committed, published, uploaded, sent to a hosted model or put in an issue.
- Nothing scheduled connects to WRDS. Each connection can ask for a two-factor approval, so you run `wrds login` and
  `crsp pull --yes-connect` yourself.
- The published ledger (`experiments/ledger.jsonl`) replaces CRSP identifiers with a count. Only code and aggregated
  results, such as a Sharpe ratio or a cost total, are shared.
- Delete local copies when your affiliation with the subscribing institution ends.

Setup commands are in the [guide](GUIDE.md#optional-extras). The WRDS password goes where PostgreSQL clients look for it
(`pgpass.conf` on Windows, `~/.pgpass` elsewhere), never in `.env`.

## Known gaps and limits

- **Free sources change.** They revise, drop and mislabel history. A result is only as good as the data it ran on.
- **2015 stock universe.** 99 columns end early and 22 are cut where the price series goes wrong. Gross profit exists
  for under half of the companies.
- **Federal Reserve calendar.** It starts in 2016.
- **Short-sale data** starts in 2018-08 (volume) and 2017-12 (short interest). Nothing earlier is requested.
- **Reference series are not prices.** FRED, New York Fed rates, Treasury yields and World Bank commodities are
  reference data. Some are revised after publication, and none can be traded directly.
- **Closed venues.** Hyperliquid, Binance futures, Deribit and OKX swaps are data only for a US resident. Polymarket and
  Betfair data are research only from the US. `[access]` in `lab.toml` keeps ideas off venues you cannot use.
- **Rolling windows.** Some sources keep only a recent window (GeckoTerminal about 180 days per pool, EVE Online about
  13.5 months, the Massive free plan 2 years), so a fixed historical window can age out.
- **Redistribution.** Some providers, such as Dukascopy, restrict redistribution. The cache is local only.
- **Costs are models.** Fees are venue schedules read on a stated date and held as constants. Spreads are measured, but
  only at the times they were measured.
- **Per-market limits.** `docs/COVERAGE.md` states each one plainly. Typical ones are no order book, no volume, indicative
  rather than executable prices, and no margin or liquidation model.

## Credits

The S&P 500 membership lists in `src/mqlab/adapters/_index_members.py` come from
[github.com/fja05680/sp500](https://github.com/fja05680/sp500), distributed under the MIT licence (copyright
2019-2020 Farrell J. Aultman). The licence text is in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
