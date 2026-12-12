# Report: what works, what is untested, and what needs paid data or credentials

This is the narrative companion to two generated files. **`docs/COVERAGE.md`** (from `python -m mqlab report`) is the
authoritative, current list of every market entry with its status, verified rows and limitation. **`registry/coverage.json`**
is the same thing for machines. Where this report and those files disagree, the generated files are right.

Nothing in this project can place a real order. Research, backtesting and paper trading only.

## 1. How to read a status

A status is derived from a real run, never asserted:

- `python -m mqlab verify <adapter>` fetches a small fixed historical sample over the network with the cache bypassed,
  validates it, and then runs the adapter's example in a fresh interpreter. Both records go to `registry/verification/`.
- `operational` needs: that data check passing, the example producing a backtest, a test file, and no declared limitation.
- A declared limitation caps the entry at `partial` and is printed verbatim.
- Markets with no adapter are listed in `registry/declared.yaml` as `blocked` or `unsupported`, each with the reason
  observed from this machine and what would unblock it. The registry refuses a hand-declared `operational`.

"Operational" therefore means *the pipeline ran end to end on real history with the venue's cost model*. It does not
mean the backtest is execution-accurate: see section 5.

## 2. What works

### Framework

| Piece | State | Evidence |
| --- | --- | --- |
| Single API (`mqlab.Lab`): instruments, history, panels, backtest, verify, coverage, research | Working | Used by every example and adapter test |
| Parquet cache with provenance (source, fetch time, row count, date range, SHA-256 per file) | Working | Manifests are attached to every result |
| Cost models: proportional, per-unit, minimum and capped fees; formula fees; proportional or tick half-spread; slippage; square-root impact; participation cap; borrow; financing; perpetual funding; commission on net winnings | Working | Hand-computed unit tests for each |
| Bar engine (`engines/vector.py`) | Working | Hand-computed tests: one-bar lag, costs, liquidity cap with contract multipliers, funding, borrow, expiry settlement, non-positive prices, ruin |
| NautilusTrader bridge (`engines/nautilus.py`), NautilusTrader 1.231.0 | Working for bars with proportional costs | Cross-validation test on two years of real Binance data: final equity within 0.04 %, return correlation 0.9999, three strategies including shorts |
| Event engine (`engines/event.py`): bets held to settlement, back and lay, stake lock-up, Kelly, formula fees, per-market commission netting | Working | Hand-computed tests |
| Spread engine (`engines/spread.py`): per-period settlement with signed prices | Working | Hand-computed tests |
| Experiment database with negative results; committed ledger `experiments/ledger.jsonl` | Working | See section 4 |
| Automated research loop: template and LLM-backed proposers (free hosted models; Claude optional), train/test split, deflated Sharpe | Working | Ran on real data; see section 4 |
| Paper broker (`paper.py`): simulated fills at the live ask/bid plus slippage, venue fees, long-only | Working | Live tests against Binance's real order book |
| Trading ban (`safety.py`) | Enforced | A test (`tests/test_core_framework.py`) fails if any adapter exposes an order, withdrawal or signing method |

### Markets

See `docs/COVERAGE.md` for the current table. In summary, adapters verified against real history exist for:

- **Equities and ETFs** (Yahoo daily, total-return): operational.
- **Crypto spot** (Binance public mirror; OKX) and **crypto perpetuals with real funding** (Hyperliquid, OKX,
  Binance USD-M from the bulk archive with checksums): operational or partial — see the table for which and why.
- **Crypto options and dated futures** (Deribit, including expired contracts settled at the real delivery price; OKX
  futures): partial (option history is trades only; inverse contracts treated as USD-linear).
- **Futures**: Cboe VIX futures with every individual contract, explicit rolls and cash settlement — operational;
  other futures only as continuous front-month series — partial.
- **Bonds and rates**: individual US Treasury securities by CUSIP with coupons and total return, and the official
  par and real curves — partial (official evaluated end-of-day prices, not executable quotes); overnight rates
  (SOFR, EFFR, €STR, SONIA) — partial (reference rates).
- **Equity options**: end-of-day chains from a community database, settled at intrinsic value — partial (three or
  four expirations a day; most contracts are quoted on a single day, so positions cannot be marked before expiry).
- **Indices and spot FX**: Yahoo daily — partial; tick FX and metals with measured bid/ask spreads (Dukascopy) —
  partial (one broker's quotes, no rollover cost);
  Argentina's official and parallel dollar rates with real buy/sell quotes — partial.
- **Commodities**: World Bank monthly benchmarks and USDA cash cattle — partial (research indices, not tradable prices).
- **DeFi**: DEX pools with LP fee, gas and depth-based impact (GeckoTerminal) and supply yields, staking rates and
  stablecoin pegs (DefiLlama) — partial (about 180 days of pool history without a key; supply side only).
- **Prediction markets**: Polymarket, Kalshi (with real bid/ask), ForecastEx, Manifold — partial, each for a stated reason.
- **Betting**: Betfair Exchange starting prices (Australian and New Zealand racing) and football odds from
  bookmakers and the exchange — partial.
- **Electricity**: ERCOT, NYISO, German/French and other day-ahead zones, Great Britain — partial (an individual
  cannot be settled at these prices).
- **Virtual economies and collectibles**: Old School RuneScape Grand Exchange, EVE Online, trading cards — partial.
- **Hashpower**: buying Bitcoin mining hashpower against the revenue it earns — partial.
- **Arbitrage**: cash-and-carry (spot long, perpetual short) as a registered strategy across venues, and as
  worked examples in the Binance futures and Deribit adapters.

Most entries are `partial` rather than `operational`. That is deliberate: a market is only called operational when
nothing material is missing, and for most free data something is.

Each adapter's tests include an independent correctness check against a second source or public record — for example
SPY's 2020-03-23 close, Apple's 2020 split, VIX at 82.69 on 2020-03-16, WTI at −37.63 on 2020-04-20, the 2023-24
Premier League table, the 2024 Melbourne Cup result, Winter Storm Uri prices in ERCOT, and Kalshi temperature markets
against NOAA's Central Park record.

## 3. What is untested or weaker than it looks

- **Code review depth.** Twenty-five of the thirty adapters were written by sub-agents. Every one was re-verified
  here by fetching its real sample again and re-running its tests, and scanned for mocks, skips and unsafe calls.
  Only four (Betfair, Polymarket, Kalshi, football odds) were also read closely; the rest were accepted on behaviour.
- **Tick FX is slow to fetch.** Dukascopy needs requests about 4.5 seconds apart and still refuses connections for
  minutes at a time; its example needs 360 hourly files (about half an hour on an empty cache, instant afterwards).
- **Trading cards are verified differently.** The source allows each daily archive to be downloaded once, so that
  adapter's verification rebuilds from archives already stored rather than re-downloading, and it needs 7-Zip (or
  bsdtar) installed to read them.
- **"Public record" values in some tests were recalled, not fetched from a second source** (noted by the agents for
  the European power adapters and one ERCOT timestamp). They agree with the data, but that is weaker than an
  independent fetch.
- **Assumed numbers.** Every cost model separates published facts from assumptions in its `notes`. Typical
  assumptions: half-spreads where no quote history exists, impact coefficients, per-MWh uplift for power, the
  Betfair pre-2025 commission rates, exchange fees for European power (the fee page returned 403).
- **LEAN was not run.** See section 6.
- **NautilusTrader's venue adapters and its funding, options and betting models were not used.** The engines research
  found that Nautilus 1.231 does not charge funding in backtests, does not settle binary options at expiry, and
  that 1.x is ending (2.0 needs Python 3.13). The bridge here uses it for bar replay only.
- **Intraday and tick data** are barely exercised: most adapters are daily.
- **The paper broker** is long-only and unlevered, and was live-tested on one venue.
- **macOS by hand.** The offline tests run on macOS in CI, but the README quick start has not been walked through on a
  Mac. The setup now installs Python 3.11 or newer first, because Apple's built-in `python3` is usually older; that
  step itself is untested on macOS.
- **Rolling data windows.** Some sources keep only a rolling window (RuneScape, EVE Online, GeckoTerminal). Their
  fixed verification windows will age out in about a year and need moving forward.
- **Research results are not trading advice.** See section 4.

## 4. The research loop and its results

The loop proposes hypotheses (every compatible universe-strategy pair, plus proposals from an LLM), fetches data,
runs every parameter combination, judges, and writes every trial and verdict to the database. Until 2026-12-03 the
judge chose parameters on the first 70 % of the sample and judged on the last 30 %; the numbers in this first part
were produced that way. The judge was then hardened (see "Hardening the lab" below), and every verdict since uses
the new rules.

Verdicts are `promising`, `inconclusive`, `negative` or `error`. `promising` requires a positive out-of-sample Sharpe
and a Deflated Sharpe Ratio of at least 0.95, where the deflation counts **every earlier trial that shares an
instrument** with the hypothesis.

That last rule was tightened after the first pass. Originally only trials on the identical instrument set counted,
and the first run (70 hypotheses, 3 of them `promising`) showed the weakness: the LLM proposer naturally chose small
grids on slightly different instrument subsets, so its proposals were judged "after 1-2 trials". The first-pass
database is kept at `data/experiments.first-pass.sqlite` (not committed).

A second pass under the stricter rule was then invalidated by an engine bug found during the build: returns across
bars with no price were dropped, so in panels mixing stocks with instruments that trade at weekends every
Friday-to-Monday stock return was lost. The engine was fixed, every adapter re-verified, and the loop run a third
time (the second-pass database is kept at `data/experiments.second-pass.sqlite`).

The original ledger (`experiments/ledger.jsonl`) captured that third pass on the corrected engine: **100 hypotheses
(60 from templates, 40 proposed by Claude over 5 calls), 1,309 experiments, none failed: 56 negative, 37
inconclusive, 7 promising.** The seven are trend following on the crypto majors (two) and on continuous futures
(one), and four variants of the same cash-and-carry idea. The penalty is order-dependent — a hypothesis tested early
faces fewer earlier trials — so the three trend results, judged after 8 to 26 trials, are weaker evidence than their
label suggests.

Read `promising` as "worth a closer look", nothing more: these are bar-level backtests with assumed spreads, and some
universes are chosen with hindsight (flagged in their notes).

The cash-and-carry result (spot long, perpetual short while funding is positive: about 5 % a year at 1.5 % volatility
on BTC, 2023-07 to 2026-11, after both venues' costs) looks unusually good because the risks that bound it are
exactly the ones the bar engine does not model: margin and liquidation on the short leg in a rally, moving collateral
between venues, intraday basis moves, and venue risk.

### One pipeline: ideate, test, promote, paper, status

Since 2026-12-03 the lab is a single pipeline (`src/mqlab/pipeline.py`; `python -m mqlab run`, or each stage on
its own). Ideas come from three proposers (`template`, `claude`, `rdagent`), all are judged by the one judge
described above, a tested rule is frozen and promoted to a forward test, and `paper` steps every forward test once
per completed bar against live public quotes with simulated fills. What was actually run:

- `python -m mqlab promote` promoted the seven `promising` ideas (1, 2, 43, 51, 52, 67, 75), each to its own
  simulated account of 100,000.
- `python -m mqlab paper` then stepped all seven on the bar of 2026-12-02. Three opened positions (long Binance
  spot, short Hyperliquid perpetual, 50 % each side), three were flat because their signal was flat, and the
  futures trend idea (43) could not fill at all: 12.5 % of 100,000 is less than one contract of each future it
  wanted. The step reports that as unreached targets rather than holding cash silently. A second call the same day
  did nothing, as intended.
- `python -m mqlab run --proposer rdagent --n 1 --universe yahoo/us_sector_etfs` ran every stage in one command.
  RD-Agent proposed residual sector momentum (idea 106) and wrote its code; verdict `inconclusive` (out-of-sample
  Sharpe 0.79, deflated Sharpe 0.01 after 115 trials). Nothing new qualified for promotion.
- `python -m mqlab test 106 --retest` reproduced that verdict from the archived code (same Sharpe; the trial count
  rose to 123, because a re-test counts against the idea). `python -m mqlab promote 106` then promoted it by hand,
  recorded as such, and its first forward step bought five sector ETFs at 20 % each.

What this does not show: every forward test has one mark, so nothing can be said yet about whether any idea holds
up live; `status` reports `too_early` until a test has 20 marks, and only then compares its mean return with the
out-of-sample backtest. Forward tests step only when `paper` is run (`--watch SECONDS`, or a scheduled task); a
missed bar is simply not marked. Paper accounts can short up to 1x gross and are charged borrow and funding for the
time held, but cannot be margin-called, and fills assume the quoted size is available. For sources without a live
order book the quote is the last bar's close widened by the cost model's half-spread.

### Hardening the lab (2026-12-03)

Six changes, each run on real data the same day. What each one did when run is stated; what it does not show is
at the end.

**1. The judge.** The last 15 % of every sample is a locked holdout that no parameter choice or verdict uses and no
proposer is shown. On the other 85 %, parameters are re-chosen walk-forward at four points using only earlier data,
and the verdict is read off the stitched out-of-sample blocks. "Promising" additionally needs a positive Sharpe
after regressing out buy-and-hold of the same instruments, and at least half the parameter sets profitable
out-of-sample. Re-judging the seven ideas that were "promising" under the old 70/30 split:

| Idea | Old verdict | New verdict | Walk-forward Sharpe | Why |
| --- | --- | --- | --- | --- |
| 1 trend, crypto majors | promising | inconclusive | 0.47 | deflated Sharpe 0.00 after 260 trials |
| 2 MA cross, crypto majors | promising | inconclusive | 0.76 | deflated Sharpe 0.00 after 278 trials |
| 43 trend, futures | promising | inconclusive | 0.45 | deflated Sharpe 0.11 after 115 trials |
| 51 BTC cash-and-carry | promising | promising | 7.92 | 3 of 4 blocks profitable; survives the exposure check |
| 52 ETH cash-and-carry | promising | promising | 5.52 | same |
| 67 BTC cash-and-carry, conditional | promising | promising | 7.34 | same |
| 75 ETH cash-and-carry, conditional | promising | inconclusive | 2.51 | deflated Sharpe 0.62 after 445 trials |

The three directional trend ideas did not survive; three of the four carry ideas did. Those three are spellings of
one trade (long spot, short perpetual, collect funding) with very low volatility, which is what produces Sharpe
ratios of that size; they carry venue, funding-regime and liquidation risks that no backtest here prices. A re-test
adds its trials to the count the idea must clear, so these verdicts are stricter than a first test would be.

**2. Promotion gates and the forward book.** Automatic promotion now also requires a profit on the locked holdout
and, for built-in strategies that do not depend on funding, a profit when the same rule is replayed through the
NautilusTrader event engine. Ideas 51, 52 and 67 passed the holdout (188 periods each; returns of +0.8 %, +1.2 %
and +1.8 %) and were re-promoted; the engine replay does not apply to them because the bridge does not model
funding. The replay itself was run on the two crypto trend rules: Sharpe 1.30 on the event engine against 1.28 on
the bar engine, and 1.37 against 1.36. (Getting there needed a fix: the bridge now clips bar volume, because a day
of a sub-cent coin exceeds NautilusTrader's maximum quantity.) The seven forward tests opened before the gates
existed were closed and marked superseded.

**3. Portfolio and risk.** `python -m mqlab allocate` sizes the forward tests as one book: ideas correlated above 0.7
share a slot, weight is proportional to 1 / volatility, no idea takes more than 35 %, and the book is scaled down
(never up) to a 10 % volatility target. On the four live tests it gave the three carry ideas 32-35 % each and the
hand-promoted sector-momentum idea (106) 0.9 %, because its backtest volatility is about forty times theirs; the
book's backtest volatility is 0.4 %, far under the target, so nothing was scaled. Risk rules run after every
forward step: a test is stopped and flattened if its drawdown exceeds 1.5 times its backtest's worst (minimum 5 %),
if its forward mean return is more than two standard errors under the backtest, or if its idea loses its
"promising" verdict (unless it was promoted by hand). None has fired on real data yet; they are covered by tests
on constructed equity paths.

**4. More inputs, and any LLM.** Generated signals now also receive open, high and low, and a `context` frame of
fourteen market-wide daily series (VIX and its three-month version, 2- and 10-year yields, the yield curve, real
yield, breakeven inflation, the policy rate, high-yield spread, bond volatility, the dollar, BTC and ETH implied
volatility), each released to the signal only after it was published: a market close from the next UTC midnight, a
FRED series two business days after its date. The model writing the code is chosen with `--llm` or `MQLAB_LLM`
(`src/mqlab/llm.py`): any OpenCode model through the OpenCode CLI, the Claude CLI, or any OpenAI-compatible endpoint.
One real round trip was made through OpenCode (`opencode-go/deepseek-v4-pro`, 12 s), NVIDIA (2 s) and Claude (3 s).
OpenCode's free Zen models did not answer on this account ("free usage limit reached"); the Go subscription models
did. `python -m mqlab ideate --proposer code --n 2 --universe binance_spot/btc_eth_1h --llm
opencode:opencode-go/deepseek-v4-pro` then ran end to end in five minutes: both generated signals used the new
inputs; one was `negative` (an hourly lead-lag rule, Sharpe about -21 after costs), one `inconclusive` (too few
trades). The RD-Agent driver, now sharing the same prompts, produced idea 121 (`negative`).

**5. Intraday.** Hourly universes were added for Binance spot and Hyperliquid (and for US ETFs through Alpaca), so
the same pipeline runs on about 12,000 hourly bars per instrument. `python -m mqlab run --proposer template --n 2
--universe binance_spot/btc_eth_1h` ran every stage: hourly momentum and hourly moving-average crossover were both
`negative` (best development-sample Sharpe -2.8 and -0.5 after costs). That is the expected result for naive
hourly rules and says the cost models bite, which is the point.

**6. Scheduling and cost calibration.** `python -m mqlab schedule install` registered an hourly Windows task that runs
the paper step without a window; triggered by hand it finished in 3 seconds with exit code 0, because a step now
downloads nothing until the next bar can be complete. `status` compares the half-spread seen in the live
order-book quotes the paper accounts filled on with what each cost model assumes: across 16 fills on four
instruments the measured figure was 0.001 to 0.3 basis points against a modelled 0.5, so the models are, so far,
conservative for those instruments. Sixteen fills is very little.

**New data sources.** Five adapters were written for keys created the same day. Tiingo (daily bars from 1962,
total-return, explicit dividends and splits), Alpaca (daily and intraday consolidated bars from 2016, live IEX
quote; data endpoints only), Massive (two years of bars on the free plan) and FRED (keyless public download) each
fetched real history and ran their example backtest; their tests pass, including agreement with Yahoo and with
facts of public record. FRED's key is not used: FRED accepts it only as a URL parameter and this project does not
put credentials in URLs; what the key would add is point-in-time vintages. EIA accepted its key (catalogue routes
answered) but every data route returned HTTP 503 from EIA's servers all session, so the adapter is recorded as
blocked with that error and has never returned a price. A sixth key, Alchemy (an Ethereum archive node), was tested but not wired into
an adapter: it answers with the key in a header and reads archive blocks, but its free tier limits log queries to
ten blocks at a time, which rules out the swap-level backfill it was meant for (details in `registry/declared.yaml`).

**What this does not show.** No idea has been confirmed live: the four forward tests have one mark each. The three
surviving ideas are one trade. Nothing the LLM proposers wrote has been judged promising: 0 of 9 code-written ideas
so far. The context series are today's revised values, the equity universes are still survivors, and the judge's
out-of-sample region has now been looked at through more than a hundred ideas (the deflated Sharpe accounts for
that; the holdout exists because it cannot fully). Tick-level data, margin, and anything faster than hourly bars
remain outside what was run.

### Focus: new ideas only, day trading, testable end to end (2026-12-03, later)

`lab.toml` now says what the lab works on. As set: `horizon = "intraday"`, `testable_only = true`, novelty enforced,
a daily research run on free models, forward steps every 15 minutes.

- **Open universes.** Of 42 research universes, 35 are outside the intraday horizon and one (a fixed week of
  5-minute FX) did not answer the live probe. Six are open: US ETFs at 1 hour and 15 minutes (Alpaca), Binance spot
  at 1 hour and 15 minutes, and Hyperliquid perpetuals at 1 hour. Each was probed live for recent bars and a
  two-sided quote on every instrument.
- **Novelty.** Every proposal is compared with all earlier ideas. Calibrated on the ledger, wording similarity alone
  is weak (a plain rewording of idea 51 scored 0.2), so it is used to FIND the five closest earlier ideas, and the
  model is then asked whether the proposal is the same mechanism on the same market. A repeat is refused before any
  backtest, and the refusal names the earlier idea and how it ended. This is covered by tests with a scripted model;
  in the real runs below no proposal happened to be refused.
- **Horizon gate.** On intraday bars an idea cannot be judged promising if its positions last longer than a day on
  average (gross exposure over turnover).

**Pilot batch.** Eight day-trading ideas were written by hand from published intraday findings and submitted through
the same gates (`research/pilot_ideas_2026_12_03.py`; the citations there are from memory and were not checked
against the papers). All eight were `negative` after costs. Measuring each BEFORE costs separated two cases:

| Idea | Finding it rests on | Gross Sharpe (t) | After costs |
| --- | --- | --- | --- |
| 122 first half-hour predicts last (ETFs, 15 min) | Gao, Han, Li, Zhou 2018 | 0.04 (0.0) | negative |
| 123 large-move days continue into the close (ETFs) | Baltussen, Da, Lammers, Martens 2021 | 3.16 (3.2) | see below |
| 124 fade the overnight gap (ETFs) | Lou, Polk, Skouras 2019 | 0.30 (0.3) | negative |
| 125 same-time-of-day periodicity (ETFs) | Heston, Korajczyk, Sadka 2010 | 2.59 (2.6) | negative: 1,100 trades a year |
| 126 morning flight-to-quality continues (SPY/TLT, 1 h) | Connolly, Stivers, Sun 2005 | 0.09 (0.1) | negative |
| 127 first hour predicts last hour (BTC/ETH, 1 h) | Shen, Urquhart, Wang 2022 | -0.11 (-0.1) | negative |
| 128 hour-of-day seasonality (crypto majors, 1 h) | Eross et al. 2019 | 0.34 (0.4) | negative |
| 129 reversal after extreme dispersion (crypto majors) | Nagel 2012 | 0.57 (0.7) | negative |

Gross figures are the best parameter set of each grid over the whole sample, so they are optimistic; the ETF
15-minute sample is one year. Six of the eight effects are simply not in this data. Two are, before costs.

**Costs, measured.** Idea 123 lost only to costs, and the generic US stock model charged SPY, QQQ and IWM a
1.0 bp half-spread plus 1.0 bp slippage. The real consolidated bid-offer for those ETFs was measured from Alpaca's
quote history at 15:30 New York on 84 days (November 2025 to October 2026): median half-spreads of 0.07, 0.13
and 0.19 bp (TLT 0.58, GLD 0.36). The Alpaca cost model now uses the 95th percentile of those measurements (0.16,
0.29, 0.35, 0.63, 0.65 bp) with an assumed 0.25 bp of slippage; a first attempt at the 90th percentile of 19 days
was caught by its own test, which found a day wider than the model. Re-judged on the measured costs, idea 123 became
`inconclusive`: walk-forward Sharpe 1.57 after costs, but only the highest threshold (days that have moved more
than 1.5 %) makes money, 2 of 4 walk-forward blocks are profitable, and one year of data cannot separate that from
luck (deflated Sharpe 0.01). The other four ETF ideas stayed `negative`. Changing a cost model after seeing a
result is a forking path; here the change is a measurement, applies to every idea on those instruments, and did not
produce a pass. One lapse: a diagnostic printed the locked-holdout returns of idea 123's three trials. They were not
used, and idea 123 should not be tuned further by anyone who has seen them.

**Daily run.** `python -m mqlab daily` (three ideas, free models only, tried in the order listed in `lab.toml`) ran
once by hand on NVIDIA's free tier in 25 minutes: two `negative` Hyperliquid funding ideas and one `inconclusive`
ETF pairs idea that traded fewer than ten times. A scheduled task now calls it every hour; it does nothing once the
day's run has succeeded and tries again the next hour when no free model answers. A second task steps the forward
tests every 15 minutes and rewrites `data/monitor/forward_tests.md`. Both were triggered once and exited 0.

Standing after this: nothing new is promising, and no day-trading idea has reached a forward test. The four live
forward tests are the earlier daily-horizon ones.

### Costs follow the venue and the account size (2026-12-03, evening)

Costs are a static model: constants per venue, each with its source and the date it was read. Until now they were
generic (a US stock broker's per-share tier, Binance's global schedule) and every backtest ran at $1,000,000.
`lab.toml` now has a `[costs]` section naming where trades would be placed and how big the account is.

| Market | Venue in `lab.toml` | Published fee for a new account | Source read 2026-12-03 |
| --- | --- | --- | --- |
| US stocks and ETFs | `alpaca` | no commission; SEC fee $20.60 per $1M sold; audit-trail fee $0.000003 a share; FINRA fee $0 | Alpaca fee schedule revised 2026-11-17 |
| Crypto spot | `binance_us` | 0 % maker, 0.019 % taker on every pair but BNB/USD | binance.us/fees |
| Crypto perpetuals | Hyperliquid (unchanged) | 0.045 % taker, 0.015 % maker | Hyperliquid fee documentation |

Three things the fee table does not show:

- **Binance.US is cheap to trade on and expensive to trade in.** It handles about 0.6 % of Binance's volume. Its
  order book was sampled 30 times over 23 minutes (20:44-21:07 UTC): a $10,000 marketable order in BTC cost a median
  4.8 bp beyond the fee and 7.9 bp at the 90th percentile; $50,000 cost 10.5 and 18.1. The model charges the 90th
  percentile for one order of the whole account, so at $10,000 a BTC trade costs 10.8 bp a side against 11.5 bp on
  the old model, ETH 8.6, SOL 10.7, XRP 9.2 and BNB 27.6 (worse than before). One session is thin evidence; paper
  fills now walk the live Binance.US book for the size of each order, and `cost_check` compares what they saw with
  the table.
- **Account size mattered more than commission.** The impact formula at $1,000,000 charged a full-size SPY trade
  in a 15-minute bar more than the spread, fee and slippage together. Backtests and new paper accounts now run at
  `account_size` ($10,000 as set, an assumption about the owner's account). A known flaw remains: the impact
  coefficient was calibrated for daily volume and is applied to the volume of one bar, so it over-charges intraday
  trades in large accounts by roughly the square root of the bars in a day. At $10,000 it is negligible.
- **Access.** Binance.US is closed to residents of some states, and Hyperliquid and Binance futures do not accept
  US residents at all. The three cash-and-carry ideas in forward test need a perpetual, so a US resident could not
  place them as tested.

Per side, on an order of $10,000, before impact (`python -m mqlab costs`): SPY 0.51 bp, QQQ 0.64, IWM 0.70, TLT 0.98,
GLD 1.00; BTC 10.8, ETH 8.6 on Binance.US; BTC and ETH perpetuals 6.0 on Hyperliquid.

Only the two day-trading ideas with an effect before costs were judged again (each new look counts as more trials
against every later idea on those ETFs). Idea 123 (large-move days continue into the close): walk-forward Sharpe
3.39 after costs, up from 1.57, still `inconclusive` with a deflated Sharpe of 0.04 after 38 trials on one year of
data. Idea 125 (same-time-of-day periodicity): walk-forward Sharpe 0.34, from `negative` to `inconclusive`. Neither is
promising. This is the second change to costs made after seeing results; both were measurements or published
schedules applied to every idea, and neither produced a pass. What idea 123 needs is more history, not lower costs.

### The schedule, checked (2026-12-03, night)

Both tasks had fired on time all day (46 forward steps, 12 hourly research calls, no errors), but a closer look found
five things wrong or unproven. Four are fixed.

- **The research task had never done a run.** It was installed minutes after a run made by hand, so every hourly
  call had answered "already done today". Marked as not done and started through Task Scheduler, it ran the whole
  pipeline unattended in 54 minutes on the first free model. It was asked for three ideas and judged one (idea 141,
  which traded fewer than 10 times: nothing to judge). Why the other two rounds produced nothing was not kept; the
  run now records those notes in `data/research/daily.json`.
- **Laptop settings.** Tasks made by `schtasks` do not start on battery, are killed when the charger is unplugged,
  and do not make up a run missed while asleep. `schedule install` now sets all three, stops a forward step after 12
  minutes and a research run after 3 hours, and never runs two of the same task at once. Still true: nothing wakes a
  sleeping machine, and tasks run only while the owner is logged on.
- **A forward test filled while its market was closed.** Idea 106 (sector ETFs, daily bars) made its five opening
  trades at 02:54 New York time, at the previous close with a modelled spread: the backtest's own assumption, not a
  live price. A step now waits until every instrument in a market that closes has a live two-sided quote; Yahoo's US
  stocks and ETFs take that quote from Alpaca. Those five fills stay in the account and are flawed evidence.
- **Two processes could step the same account.** The scheduled step and a research run both step; each would read
  the account, trade, and overwrite the other. One operating-system lock now lets one step at a time.
- **With Docker down, every hourly retry would have spent free-model calls** on ideas that could not be judged. The
  daily run now checks the sandbox first and calls no model without it.

Not fixed. All four live forward tests are daily-bar ideas, so the 15-minute cadence gives them one mark a day and
the 20 marks a comparison needs take 20 days. Alpaca's free bars arrive 16 minutes late, which happens to line up
with the backtest (it trades one bar after the signal) to within a minute, except for the last bar of the day: an
idea that must be flat at the close would be carried overnight in its forward test. The Alpaca quote path for Yahoo
ETFs is untested until the market opens.

### Six changes aimed at finding ideas that hold up (2026-12-04)

The ledger said where ideas were dying: too little intraday history to tell an effect from luck, a handful of
instruments, nothing to condition on but price, ideas on venues the owner cannot use, crypto day trading that costs
more than it can earn, and a free model proposing variants of the same few things.

**1. History, and a clean test of the nearest miss.** The intraday universes were one to two and a half years long
by choice, not by necessity. They now start where the data does: 2016 for ETFs (71,000 fifteen-minute bars a symbol
instead of 6,500). Before changing anything, idea 123 (the only day-trading idea with a real effect: walk-forward
Sharpe 3.39 on one year, held back only by the deflated Sharpe) was run once, frozen, on 2016-01-04 to 2025-10-31,
which nobody had looked at. Result: Sharpe -0.15 over 2,473 days, t = -0.5. **It did not replicate; its verdict is
now negative.** The judge's "not distinguishable from luck" was right, and one more year of patience would not have
shown it as fast. `python -m mqlab replicate ID --start A --end B` does this for any idea: one frozen rule, one run,
other dates or other instruments, a verdict by rules fixed beforehand (pass: daily returns positive at 2 standard
errors with and without market exposure; an idea that failed only on luck then becomes promising; a Sharpe at or
below zero makes it negative). The sandbox's time, memory and output limits now scale with the size of the panel.

**2. More instruments.** Two universes on Alpaca: the market and nine sector ETFs (hourly, from 2016), and 40 large
US stocks (hourly, from 2019). The stock list is the largest companies as of the end of 2018, fixed before the
sample starts so later winners are not picked with hindsight; it is the author's list from memory, not an index's
membership, and it omits companies since renamed or reshaped by spin-offs. Half-spreads for all 49 new symbols were
measured from quote history (95th percentile at 10:00 and 15:30 New York on 18 days): sector ETFs 0.7 to 1.5 bp,
stocks 1.0 to 11.6 bp. Several stocks are far wider than the 2 bp assumed for an unmeasured stock (UNP 11.6, HON
9.4, PM 9.1, ABBV 9.0, LLY 8.3), so an idea that trades them all pays for it.

**3. Something besides price.** Signals now receive `features["calendar"]`: position in the US session (minutes
since the open and to the close, half days), day of week, turn of month, quarter end, monthly and quarterly option
expiry, and scheduled Federal Reserve decision days with a flag for bars after the 14:00 statement. All of it is a
schedule known in advance, so nothing can leak. The exchange calendar reproduces all 2,723 trading days in Alpaca's
SPY history from 2016; Fed dates are read from the Federal Reserve's own pages (95 scheduled meetings, 2016 to
2027). Not done: CPI and employment-report dates and company earnings dates. No source lets an automated reader in
without a key in the web address, and guessing them would be inventing data.

**4. Venues the owner can use.** `[access] closed_venues` in `lab.toml` (Hyperliquid and Binance futures, for a
US resident): no idea is proposed there and none is promoted automatically. That leaves the three promising
carry ideas as research on a venue that cannot be used. The US-legal counterpart is Coinbase's regulated
perpetual-style futures, now an adapter (`coinbase_perp`): bars from the first day of trading (2025-07-21), the live
book, the contract's real terms. On nine days in ten its daily close was between 14 bp below and 10 bp above Bitcoin on Binance (median -2 bp), over
457 days. **Coinbase publishes no funding history**, only the latest hourly rate, so the carry trade cannot be
backtested there. `python -m mqlab record` saves each hourly rate and the schedule now runs it every 15 minutes; the
two US carry universes open by themselves once 120 days have been recorded. The first reading, 2026-12-04 07:00 UTC:
Bitcoin 0.0013 % an hour (11 % a year), Ether 0.0003 % (3 % a year). One hour says nothing. The fee in the cost
model (0.02 %) is from press coverage of the launch, not from Coinbase, whose fee pages refuse automated readers.

**5. No more ideas where costs decide.** `max_cost_to_move = 0.5`: a universe is closed when a round trip costs
more than half the typical move of one bar. Measured today: ETFs 7 % (hourly) and 9 % (15-minute), sector ETFs
15 %, large stocks 29 %; Bitcoin and Ether on Binance.US 108 % hourly and 177 % at 15 minutes. Crypto day trading at
market-order prices is closed by that rule, not by a list, so it reopens if costs fall. Resting orders are free on
Binance.US, but simulating whether they fill needs trade-by-trade data and is not built.

**6. Better starting points.** A list of twelve published short-horizon effects, each with its paper and a
statement that can be coded from bars and the calendar. The proposer is shown those not yet tested here and asked
to implement one; it invents its own only when none fits. Two were already covered (ideas 122 and 123: one failed,
one did not replicate). And a signal that runs but hardly trades (two of the first four ideas from the free model)
now goes back to its author, told how often it traded and nothing about what it earned.

Two corrections made along the way. Market impact was charged against one bar's volume with a coefficient
calibrated on a day's, which overcharged intraday trades by about the square root of the bars in a day; it is now
measured against the day's volume. With that fixed the working account size is 50,000 (it was 10,000; the owner
said the figure does not matter), large enough for a long-short book of 40 stocks in whole shares. And Alpaca's
intraday bars on half days ran to 16:00 with after-hours trades; they now stop at 13:00.

**Run for real.** Three ideas from the free model (Nemotron, on NVIDIA's free tier) went through the new universes
from proposal to verdict with no help. Each chose a published effect from the list:

| Idea | Published effect | Universe | What happened |
|---|---|---|---|
| 145 | High-beta stocks earn their premium overnight, so short them intraday | 40 stocks, hourly, 2019 on | Never traded in three attempts: inconclusive, nothing tested |
| 146 | Short-term reversal as payment for providing liquidity, scaled by VIX | 40 stocks, hourly, 2019 on | 328,000 trades, Sharpe -13: negative, costs |
| 147 | Drift before Federal Reserve decisions, in SPY | ETFs, hourly, 2016 on | 86 meetings, Sharpe -0.4 on the development sample: negative |

Nothing passed. What the run did show is that the new parts work together: 13,738 hourly bars for 40 stocks through
the sandbox, the calendar and the Fed dates reaching generated code, and published effects being picked up. The first
two ideas took 57 minutes (seven years of bars for 40 stocks downloaded on first use, and three attempts for 145); the
third took 6.

Idea 145 exposed a fault in the lab's instructions, not only in the model. Its code looked for the session switching
off between days, and a US stock panel has no rows outside the session, so it found one "day" in seven years. It was
sent back twice under the new too-few-trades rule and made the same mistake both times. Fixed after the run: the
calendar has `session_first_bar` and `session_last_bar`, the instructions say why they are needed, the message to the
author says on how many bars it held a position, and every universe is shown to the model with its measured
cost-to-move. Idea 147, proposed after the fix, used `session_last_bar` at once. And a published effect now counts as
tested only when an idea on it traded enough to be judged, so 145's effect is still on the list (it leaves after two
such attempts).

One caution about 147. Its code enters on the last bar of the day before the decision and leaves on the 14:00 bar,
but the lab trades one bar after a signal, so what was tested is roughly 10:00 to 16:00 on decision day, which
includes the reaction to the statement, and not the 24 hours before it that the paper describes. The effect is
marked as tested all the same. To reopen it, the idea's `published_effect` has to be cleared by hand; the lab cannot
tell a faithful implementation from a mistimed one.

What this does not show. Nothing is promising at a day-trading horizon, and the one candidate is gone. Longer
samples make a real effect easier to confirm and a lucky one easier to kill; they do not create effects. Published
effects are known to everyone and usually weaker after publication. The three live carry tests are on a venue the
owner cannot use, and their US version cannot be judged for months.

### Any horizon, research every hour, and code that does what it says (2026-12-04, afternoon)

Three instructions from the owner: drop the day-trading requirement, run research far more often inside the free
allowances, and fix the free model so that its ideas are real tests.

**Horizon.** `horizon = "any"`. Sixteen universes are open instead of four: the four intraday Alpaca ones, and daily
bars on sector ETFs, 40 large stocks (new), ten ETFs across asset classes, ten large stocks back to 1993, mega caps,
currencies, futures, Bitcoin and Ether on Binance.US, OKX spot, four on-chain pools and a cross-asset set. Lifting the
horizon also opened two venues a US resident cannot use, so `closed_venues` now includes Deribit and OKX's perpetual
swaps (an entry can now be a pattern such as `okx:*-SWAP`). Both rest on secondary sources read that day, not on the
venues' own pages. Eight published effects held for days to a month were added to the seed list (turn of the month,
the day before a Federal Reserve decision, the Fed-cycle weeks, volatility-managed exposure, betting against beta,
option-expiration week, the 52-week high, industry momentum, the last already tested as idea 77).

**Schedule.** The hourly task used to do one run a day. It now runs `ideas_per_run = 3` ideas every hour until
`max_ideas_per_day = 48` have been judged in a UTC day. Nothing in the lab knows the size of a free allowance; a model
that refuses is skipped, and when all refuse the hour is lost and the next one tries again. Two runs never overlap
(an operating-system lock). Each proposal is offered six of the open universes, drawn towards the least-researched,
which keeps the instructions short and spreads the trial count that every later idea on an instrument has to beat.

*Update 2026-12-09: `max_ideas_per_day` is now 3 (one run of three ideas a day), not 48, because every judged idea raises the bar for later ones on the same assets.*

**Which model.** The owner asked for Artificial Analysis's ranking to decide. Its Intelligence Index, read
2026-12-04, for the models this machine can call free of charge:

| Model | Index | Reached through | Answered a test call |
|---|---|---|---|
| Kimi K3.1 Pro | 47 | NVIDIA free tier | yes |
| DeepSeek V4.1 Flash | 32 | OpenCode free models | yes |
| MiniMax M3.1 Flash | 29 | NVIDIA free tier | no (timed out) |
| GLM-5.3 Flash | 28 | NVIDIA free tier | yes |
| MiMo V2.6 Flash | 27 | OpenCode free models | yes |
| Mistral Large 4 | 26 | NVIDIA free tier | yes |
| Nemotron 3 Ultra | 12 | NVIDIA free tier | yes |
| Nemotron 3.5 Lightning | 6 | OpenCode free models | not tried |

*Update 2026-12-09: Mistral Large 4 and Nemotron 3 Ultra were removed from `free_models` (see `lab.toml`).*

**The lab had been using Nemotron 3 Ultra first**, the second-weakest on the list, for every scheduled idea so far
(136 to 147). `free_models` is now in index order. Cautions: the index scores the variant Artificial Analysis lists,
often at its highest reasoning setting, which a free endpoint may not serve; the index is general, not a test of
writing trading signals; and OpenCode's AIHubMix provider now gives an unfunded account ten calls, so its models are
off the list. A benchmark of the lab's own (`python -m mqlab bench`: five trading rules with one right answer each,
run through the real code path) was written before the owner chose the published ranking. It was stopped unfinished
and decided nothing; it is there if a ranking on this exact job is ever wanted.

**Code that does what it says.** Of the 19 ideas whose code a model wrote, 6 never traded and 6 traded so often that
costs alone lost everything: 12 of 19 said nothing about the idea behind them. Neither failure needs a backtest to
see, so both are now caught before one (`src/mqlab/experiments/behaviour.py`):

- From the code's weights alone the lab measures what it does: trades, holding period, turnover, the yearly cost of
  that turnover at the venue's fees and spreads, the latest trades with the bar each was set on and the bar it was
  executed on, and on session bars the times of day and the share of nights a position is carried.
- Code that trades fewer than 10 times, or would spend more than `max_cost_per_year = 0.25` of the account a year on
  fees and spreads, goes back to its author with that fact. It is never backtested.
- Code that passes is shown to its author once, as that description, to compare with the hypothesis. The author
  replies MATCHES or rewrites the file. This is where a rule that trades at the wrong hour gets noticed (idea 147).
- None of it is a result: no return, no Sharpe. The cost figure is arithmetic on turnover. An attempt stopped this
  way counts as one trial in the luck adjustment, as any rejected attempt does. The last of the three attempts is
  always judged as it stands, so no idea is dropped by these checks.

The instructions changed too: a paragraph on the one-bar delay between a weight and its trade, one on turnover and
holding with NaN, and a complete worked example that the tests themselves run. Code is now returned in a fenced block
instead of inside JSON (two earlier ideas lost attempts to broken JSON) and written at a low temperature.

Replayed on the first file each of those 19 ideas produced (no backtest): 3 could not be replayed (two were contract
errors, one a cost table that stops below the account size). Of the other 16, the check would have sent back 4 for
too few trades and 5 for costs, and passed 7. It misses two of the six that never traded (105 and 116): their weights
move but the backtest places no order, which the older check after the backtest still catches.

**One rule, many chances.** The owner asked why the lab cannot wait for rare moments that are nearly certain. It can,
if the rare moment is one rule checked on many instruments: a condition that fires twice a year on any one stock
fires eighty times a year across forty, and eighty firings of one rule are evidence. Three hundred different rules
that each fired once are not; picked after the fact, most of them are luck, and that is what the deflated Sharpe is
there to refuse. The proposer is now told to prefer the first shape, and the 40 large stocks are available on daily
bars for it.

**Run for real.** One run through the scheduled path (`python -m mqlab daily`), 40 minutes. Kimi K3.1 Pro answered the
probe with "overloaded" and was skipped; DeepSeek V4.1 Flash did the run.

| Idea | Published effect | Universe | What happened |
|---|---|---|---|
| 148 | Nearness to the 52-week high | 10 mega caps, daily, 2005 on | Judged on its first file: about 8 round trips of the book a year, positions held about 56 days. Negative (Sharpe -0.35 on the development sample) |
| 149 | Residual reversal against the market | sector ETFs, hourly | Never coded: the model refused every coding call. Error |
| 150 | Betting against beta | 40 large stocks, daily, 2019 on | Judged on its first file: monthly, costs 0.1 % of the account a year. Walk-forward Sharpe 0.10: inconclusive, not distinguishable from luck |

Both ideas the model was able to code were real tests of what they describe, on the first file, with neither failure
that took 12 of the first 19. That is two ideas, not a rate. Nothing was promising.

Idea 149 showed a third way to lose an idea. Partway through, OpenCode answered that this "free" model "is billed from
your balance" and that the balance is empty, three times, and then served the next idea normally. **So that model is
free only up to some rate, and past it OpenCode tries to charge the account's balance.** With an empty balance that is
a refusal and costs nothing; with money in the OpenCode account it would be a charge, and the lab cannot see the
balance. Fixed after the run: a model that stops answering before any code exists costs no idea (nothing is stored,
the session ends, the next hour tries again), an idea lost that way does not count against its published effect, and
a service that says it is busy (as Kimi did) is asked twice more before it is skipped. During the run the hourly
task fired once and correctly did nothing.

**The first unattended hourly run, and a false "promising".** The 15:31 run (local time) was the first on the new
code with nobody watching. Kimi K3.1 Pro answered this time and wrote both ideas; each was judged on its first file.

| Idea | Published effect | Universe | What happened |
|---|---|---|---|
| 151 | Turn of the month | SPY (Yahoo), daily, 2007 on | One round trip a month. Walk-forward Sharpe 0.25, nothing left after removing market exposure: inconclusive |
| 152 | Volatility-managed exposure | SPY (Tiingo), daily, 1993 on | Monthly resizing, costs 0.03 % a year. Walk-forward Sharpe 0.74, profitable in 4 of 4 blocks, 0.42 after removing market exposure. Judged **promising "after 1 trials"** |

Idea 152's verdict was wrong, and the fault was the lab's, not the model's. The luck adjustment counted earlier
trials by instrument id, and `tiingo:SPY` had never been used, so the rule was judged as the first ever tried on SPY.
SPY had been tried 167 times, as `yahoo:SPY` and `alpaca:SPY`. Opening the long-history Tiingo universe that morning
had opened a way round the lab's main defence against luck, and the second idea to use it walked through.

The run was stopped before its promotion step, so idea 152 was never sent to a forward test and its locked holdout
was not read. Trials are now counted by asset (`asset_key` in `experiments/workflow.py`): a ticker is one asset
whether Yahoo, Alpaca, Tiingo or Massive served it, a currency pair is one asset on Yahoo and Dukascopy, a coin's
spot pair and perpetual are one asset on any venue, and a front futures contract counts with the fund that holds the
same thing (S&P 500 futures with SPY, Nasdaq futures with QQQ, gold futures with GLD; added after the next run put an
S&P rule on the futures, idea 154). Re-judged on that count, idea 152 is **inconclusive**: deflated
Sharpe 0.03 after 169 trials. Both verdicts are in the ledger. The three carry ideas judged promising earlier already
shared instrument ids with their earlier trials and were not re-judged; the wider count would apply to them at any
re-test. Stopping the run cost its third idea, which had not been recorded.

One weakness this exposes and does not fix: the adjustment compares each trial's Sharpe per bar, and bars of
different sizes are now pooled for one asset (15-minute and daily trials on SPY). Per-bar Sharpes are not on one
scale across bar sizes. Using only the 114 daily trials, idea 152 would score about 0.5, still far below 0.95, so
this verdict does not depend on it; a rule nearer the line could.

**The next unattended run, start to finish** (17:31 to 18:09 local). Kimi refused (too many requests, then
overloaded), so DeepSeek V4.1 Flash ran. Idea 154 (the Fed-cycle even weeks, on S&P 500 futures) was judged on the
corrected count: inconclusive, nothing left after removing market exposure. On the second idea OpenCode again answered
that the model is billed from an empty balance; nothing was recorded for it and the run ended, as designed. One idea
judged, nothing promoted, state written, the next hour free to try again.

What this does not show. A better model and stricter checks make an idea's test faithful; they do not make the idea
true. The index says nothing about trading. More ideas an hour means more trials, and the luck adjustment rises with
them, slowly (with the logarithm of the count) but without end. And every published effect on the list is known to
everyone who trades.

### Every company in the index, not forty (2026-12-04, evening)

The owner asked why the lab tests on a few dozen stocks and not all of them. The data was never the limit; the lists
were. This adds `alpaca/sp500_2018`: every company in the S&P 500 at the end of 2018, on daily bars from 2019.

**Why a list from the past.** The companies that are large today are the ones that went up. A rule tested on them
is tested on the survivors and looks better than it could have been traded. The list is the index as it stood on
2018-12-24, before the sample starts, so it holds what was later bought, merged away, shrunk or wiped out. It comes
from a public compilation (github.com/fja05680/sp500, MIT licence), not from the index provider.

**What is in it.** 505 tickers were in the index; 504 have history from 2019 (SCANA was bought on the first day of
the year). On the first day 504 trade; on the last, 440. Of the 64 that stop:

- 57 were bought, merged away, taken private or delisted (Celgene, Red Hat, Twitter, Activision, Silicon Valley
  Bank ...). Each column ends on its last day and a position still held is paid out in cash at that close.
- 7 are cut by this lab, because Alpaca's stitched series goes wrong at a reorganisation: DowDuPont (+149 % in a day
  that never happened), Ingersoll-Rand, Arconic, United Technologies, Macerich, Aimco, L Brands. Each stops on its
  last good day, which treats the company as leaving at a fair price. They were found by looking at every day where
  the adjusted and unadjusted returns disagree, every one-day move above 40 %, and every bar with no volume.

A company is named by its ticker of the time (`alpaca:FB@2018`) and Alpaca follows it through renames (FB to META),
for prices, for quote history and for live quotes. The opening prices of 28 companies, most of them since
renamed, were checked against what they traded at in January 2019.

**Costs.** Each company's half-spread is measured from Alpaca's quote history: six readings at 15:30 New York across
its last year of trading in the sample, 95th percentile. All 504 are measured: the median company costs
3.6 bp a side in spread, the tightest tenth under 1.4 bp, the widest tenth over 8.3 bp, the widest
94 bp (ten companies had a reading fail and are costed on all their readings, the wider morning ones
included, which is where that 94 comes from). The afternoon was chosen because a
daily rule trades at the close. The same minute at 10:00 was read too: its typical reading was 6.3 bp against
2.3 bp at 15:30, so a rule that traded these in the morning would be under-costed. One round trip costs
5.9 % of a typical day's move.

**What had to change for a universe this size.**

- A model is shown it as a count and six examples and asks for it with `"instruments": "all"`. Its code is told
  that a column can stop part-way (NaN from then on) and to rank only among companies that have a price.
- Nine published effects that need breadth were added to the seed list (12-1 momentum, short-term reversal,
  idiosyncratic volatility, the largest daily gain, residual momentum, intermediate-horizon momentum, low volatility,
  and the 52-week high and betting against beta again: both had been tried on 10 and 40 stocks). They are offered
  only on a universe of at least 100 stocks.
- A probe or a forward step quotes a sample of twelve companies that still trade, not 504 every quarter of an hour.
- A sample rule (12-1 momentum, top and bottom tenth, monthly) runs through the sandbox in 14 seconds: 92 positions
  at a time, 5.7 turns of the book a year.

**The luck adjustment was wrong in a way that mattered here, and is changed.** The bar an idea must clear is the best
Sharpe that many rules with no skill would be expected to show. Its size came from the spread of the Sharpes of
earlier trials on the same assets. Those trials are not alike: a Sharpe per 15-minute bar and a Sharpe per day are
on different scales, and most intraday trials sit far below zero because costs ate them, which is spread but not
luck. This universe's stocks had 126 earlier trials: 108 on daily bars, and 18 hourly ones that costs destroyed
(Sharpe per hourly bar down to -0.32). The 108 alone put the bar at an annual Sharpe of 1.2; with the 18 pooled in
it was 3.1. No rule on large US stocks has that.

The bar now uses the sampling variance of a Sharpe ratio whose true value is zero, 1 / (number of out-of-sample
periods). It depends on how many trials there were and how long the sample is, and on nothing else. Here it comes to 1.3, close to what
the daily trials alone had given. Replayed on all 30 ideas that had reached this test, none changes side: the three
promising carry ideas pass either way and idea 152 fails either way (about 0.64 against the 0.95 needed).

(The paragraph below was written on 2026-12-04. Its last three sentences, on thirty years of Tiingo history, were
checked the next day and are wrong: see the next section.)

**What the bar is now, and what that means.** This universe has four years of walk-forward data. With 127 trials
counted the bar is an annual Sharpe of 1.3, and to be 95 % sure of beating it an idea needs about 2.1 over those
four years. With no earlier trials at all it would still need 0.8. Published stock effects earn 0.3 to 1 before
costs. So the honest expectation is that real effects will show up here as positive and inconclusive, not as
promising: four years cannot tell a Sharpe of 1 from luck. What lowers the bar is more years, not more names. An
index list from 1996 (the membership file goes back that far) tested on thirty years of daily history would need
about 1.1. Tiingo's free daily history starts early enough; whether it holds the delisted companies has not been
checked, and its allowance would make the download take a day or two. That is the next thing worth building.

**First idea on it.** Run by hand through the ordinary path, with Kimi K3.1 Pro. It chose one of the new effects
(stocks with the largest one-day gain of the past month underperform; Bali, Cakici and Whitelaw 2011), asked for all
504 companies, and its first file was judged: long the calmest tenth, short the wildest, monthly. Idea 155: negative.
No parameter set made money on the development sample after costs (Sharpe -0.65), against 0.83 for holding all 504.
Why it lost was not looked into.

**Not fixed.**

- Silicon Valley Bank's shares last traded at $106.04 and became worthless. The backtest pays a holder out at
  $106.04: too kind to a long, too harsh on a short. One company of 504, on one day.
- A false one-day move smaller than 40 % on a day with no recorded corporate action would not have been found.
- For renamed companies that pay dividends, Alpaca's followed series is adjusted slightly more than the company's
  own (Meta: 2 % in total, spread over its dividend dates).
- Spreads are those of each company's last year, applied to every year. Shorting is charged 0.30 % a year for
  every stock; a hard-to-borrow one costs far more.
- The spread table and the list of ended companies were read on 2026-12-04. A company that stops trading after
  that is not in the list until the tables are rebuilt.

### The stock universe back to 2016, and why not further (2026-12-05)

The owner said some keys had been updated and asked for more data. Checked first: nothing in `.env` has changed
since 2026-12-03, and each keyed source answers as its free plan did. Alpaca returns nothing before 2016 and refuses
recent consolidated quotes. Massive refuses anything older than two years. Tiingo stopped answering after fifty
requests in the hour. So the extension is the one the free plans allow.

**What was built.** `alpaca/sp500_2015` replaces `alpaca/sp500_2018` as the research universe: every company in the
S&P 500 on 2015-12-31, daily from 2016-01-04, the first day Alpaca has. 502 companies, all with history. 381 still
trade at the end of the sample. 99 were bought, merged, taken private or delisted, and are paid out at their last
close. 22 are cut where Alpaca's series goes wrong, and one bad bar is left out (Nordstrom "closed" at 64.13 between
46.36 and 47.37). The source file names some 2015 members by a ticker they took later (AABA for Yahoo): ten were
found by reading the ticker at a later year-end, and four by the ticker they had in 2015.

| | From 2019 (yesterday) | From 2016 (now) |
|---|---|---|
| Companies | 504 | 502 |
| Daily bars | 1,969 | 2,723 |
| Walk-forward years the verdict is read on | 4.0 | 5.5 |
| Earlier trials counted against a new idea | 126 | 142 |
| Sharpe the best of that many skill-less rules would show | 1.31 | 1.13 |
| Walk-forward Sharpe needed to be called promising | about 2.1 | about 1.8 |
| The same with no earlier trials at all | 0.8 | 0.7 |

Holding all 502 from 2016 earned 13.6 % a year, Sharpe 0.85. Spreads: 409 companies are also in the 2018 list
(identical closing prices) and keep their measurement; the other 93 were measured the same way. Median 3.2 bp a side,
the tightest tenth under 1.2, the widest tenth over 8.2. One round trip costs 12.8 % of a typical day's move.

**Why not thirty years.** Yesterday's note said the next step was the index of 1996 on Tiingo's daily history, and
that it would bring the Sharpe needed down to about 1.1. That was wrong, and the check it called for shows why.
Tiingo publishes the list of every ticker it has prices for. Against the index membership at each year-end, the
share of members whose ticker Tiingo holds prices for at that date:

| Year-end | 1996 | 1999 | 2002 | 2005 | 2007 | 2009 | 2011 | 2013 | 2015 | 2018 |
|---|---|---|---|---|---|---|---|---|---|---|
| Members with prices | 48 % | 58 % | 65 % | 69 % | 80 % | 85 % | 88 % | 90 % | 92 % | 93 % |

These are lower bounds: a company since renamed is filed under its new ticker and counts as missing here. But the
ones that are really missing are the ones that failed. Lehman Brothers, Bear Stearns, Enron, WorldCom, the old
General Motors and Kodak are not in the file at all. A test on what remains is a test on the survivors, which is
the bias the fixed list exists to remove. Renames before 2016 cannot be resolved either: Alpaca follows a ticker
back only as far as its own data (asked for Kraft, WellPoint and McGraw-Hill as of 2009, it returned nothing). And
Tiingo's free allowance is 50 requests an hour and 500 symbols a month. More years of honest data need a source
that keeps delisted companies from before 2016, which none of the free plans here does.

**Found while doing this, about yesterday's list.** 21st Century Fox (FOX, FOXA) shows a fall of 22 % on 2019-03-19
that no holder suffered: Disney bought the company and the new Fox Corporation took the tickers. Yesterday's screen
looked at moves above 25 %, so it passed. Both are now cut the day before, in both lists. Ideas 155, 156 and 162
were judged on the 2018 list with that day in it; all three were negative and were not re-judged. The screen now
also covers quiet one-day falls of 17 % or more, and the dates of about 25 known spin-offs and share splits were
checked one by one. The splits and the large spin-offs are adjusted for. Three small spin-offs appear not to be
(Pfizer's of Viatris, Merck's of Organon, IBM's of Kyndryl), which leaves a false fall of 3 to 5 % on one day in each
of those series.

**Overnight.** The schedule ran unattended from 21:31 and by 04:15 had judged nine ideas (156 to 164), two of them on the 2018
list (residual momentum and idiosyncratic volatility, both negative), one inconclusive (the day before a Federal
Reserve decision, on index futures), none promising. A scheduled run now stops trying further models after 60
minutes (`RUN_BUDGET_MINUTES`): one run on 2026-12-04 had spent two and a quarter hours on models that answered the
probe and then failed slowly, and no other run can start while one is going.

**First idea on it.** Run by hand through the ordinary path. Kimi K3.1 Pro proposed betting against beta across the whole universe and was then overloaded before it wrote any code, so nothing was recorded. DeepSeek V4.1 Flash then took the 52-week high effect across all 502 companies (idea 165), and its first file was judged: negative, no parameter set made money on the development sample after costs (Sharpe -0.09).

**Not fixed.**

- Seven companies in the list failed outright (Frontier, Bed Bath & Beyond, Endo, Chesapeake, Diamond Offshore,
  Ensco/Valaris, Mallinckrodt). Each is paid out at its last exchange price, and the shares went on to be worth
  little or nothing: too kind to a holder, too harsh on a short seller.
- Small spin-offs that Alpaca does not adjust for leave false falls of a few percent (three found, above).
- A company stays in the universe after it leaves the index, down to pennies. Frontier rose 279 % in a day at 24
  cents. A rule that is short such a stock in the backtest could not have borrowed it.
- A false one-day move under 17 % on a day with no recorded corporate action would not have been found.
- Spreads are those of each company's last year, applied to every year; the ended-company and spread tables were
  read on 2026-12-05 and a company that stops trading later is not in them until they are rebuilt.
- Testing Tiingo's allowance used it up for the hour, which shut `tiingo/long_history` out of that hour's probe.

### A week of unattended research, a review, and new kinds of data (2026-12-09)

Each figure below is marked where it was re-checked against the code, `lab.toml` or the ledger on 2026-12-09, and
where it is taken from the run notes and was not re-derived.

**The unattended week.** The schedule ran by itself from 2026-12-04 to 2026-12-09 and wrote 86 model-written ideas
(ledger ids 148 on). Latest verdicts, from the ledger: 41 negative, 33 inconclusive, 12 error, 0 promising. The
whole ledger now stands at 215 ideas: 116 negative, 84 inconclusive, 12 error, 3 promising. The three promising ones
are the older cash-and-carry variants on a Hyperliquid perpetual, which a US resident cannot open an account for.

From 2026-12-05 to 2026-12-09, 38 hourly runs produced ideas and 24 produced none, because every free model
refused: the top model was overloaded or rate-limited about 60 times, and the OpenCode free models refused over
billing about 50 times. (Run counts are from the schedule log notes; not re-counted.)

Of the 69 ideas that reached the luck test, 34 had a positive walk-forward Sharpe and the median was 0.00
(re-computed from the ledger's stored out-of-sample mean and deviation). The run notes said 5 were above 0.5. The ledger
now shows 4: idea 227 (commodity-futures value) was re-judged under the fixed judge, and its walk-forward Sharpe fell
from 0.61 to 0.34. At its first judgement it was the closest, with a deflated Sharpe of 0.24 after 278 trials under
the old count. The bar of 0.81 given in the run notes was not re-derived.

**Decisions on 2026-12-09.**

- The daily cap went from 48 ideas to 3 (`max_ideas_per_day` in `lab.toml`). Every idea judged raises the bar for
  later ideas on the same assets, and 86 ideas found nothing.
- Two models were removed from `free_models`: Mistral Large (never produced a judged idea in about 16 tries) and
  Nemotron 3 Ultra (8 of its 14 ideas ended in errors). The comment in `lab.toml` records both.
- A bug was fixed: five ideas on OKX spot were lost because the universe claimed funding data that spot pairs do not
  have. (Fix described in the run notes; not re-tested here.)

**An independent review of research quality.** A separate model reviewed the lab. Its main finding: as a group, the
model-written ideas are indistinguishable from no skill. The median walk-forward Sharpe over 69 ideas is 0.00 (checked
above). Two ideas cleared z > 1.645 where chance predicts about 3.5 (the review's figure; not re-derived). The judge
was not the main obstacle, but it had four defects. All four are fixed in `src/mqlab/experiments/workflow.py`; the
module docstring and `DEFAULT_THRESHOLDS` show the new rules.

1. Trials were counted per experiment row (grid members, rejected attempts, errors). They are now counted per idea.
2. 40 % of the development sample was always spent on initial training. It is now capped at 3 years, and a single
   pre-registered setting needs only 1 year of warm-up.
3. An idea with a positive walk-forward Sharpe could be labelled "negative" from its development-sample Sharpe.
   This no longer happens.
4. The exposure check regressed on one equal-weight basket and missed a fixed tilt inside a pair. Books of up to 10
   instruments are now regressed on each instrument's own return.

It also found two ways to produce a false "promising". Both are closed in `src/mqlab/pipeline.py`:

- A replication is held to a bar corrected for every replication ever run (Bonferroni, floor t = 2), and cannot
  upgrade a verdict when its dates overlap the sample the idea was judged on.
- A forward test can be called "working" only at 182, 365 and 730 days, at t >= 2.13 (the 5 % level split over
  three looks).

**What the model is told** (`src/mqlab/experiments/proposers.py`):

- The bar for each universe: out-of-sample years, ideas counted, and the Sharpe needed.
- Research priors rewritten around what can be tested here, including the new data below.
- Eight published effects added that need the new data.
- The 215-title list of earlier ideas replaced by a summary. The run notes give the proposal prompt as shrinking from
  35,584 to 13,887 characters (not re-measured).
- Universes are drawn by shared assets and with a lower bar, so research spreads to assets with fewer ideas on them.

**The Sharpe now needed** for a new idea with a single setting, from `workflow.needed_sharpe` on the ledger as it
stands now. It is the annual out-of-sample Sharpe at which the luck test passes at 0.95. Ideas counted include the
new one.

| Universe | Out-of-sample years | Ideas counted | Luck bar (Sharpe) | Sharpe needed |
| --- | --- | --- | --- | --- |
| `alpaca/sp500_2015` | 8.21 | 40 | 0.76 | 1.34 |
| `yahoo/futures_majors` | 20.10 | 57 | 0.52 | 0.89 |
| `yahoo/us_sector_etfs` | 21.81 | 25 | 0.43 | 0.78 |
| `yahoo/fx_majors` | 17.56 | 14 | 0.41 | 0.81 |
| `yahoo/multi_asset_etfs` | 15.85 | 63 | 0.59 | 1.01 |
| `tiingo/long_history` | 27.68 | 85 | 0.47 | 0.78 |

The counts move up by one with every idea judged. A grid of settings needs more.

**New data.** All of it is free and keyless, and each series is lagged to when it became public
(`src/mqlab/sources/`).

- SEC EDGAR (`sec_edgar.py`): earnings-release days (8-K item 2.02, by acceptance time) and eight fundamentals
  (revenue, net income, total assets, total liabilities, equity, operating cash flow, gross profit, shares
  outstanding) for the 502 stocks of `alpaca/sp500_2015`. All 502 are mapped to a company id and confirmed against
  the SEC's own record (`_sec_cik_2015.py`). Gross profit exists for under half of the companies and shares outstanding
  for 472 (the coverage counts are from the run notes; not re-counted). The requests send the generic client name
  `research-client` and nothing that identifies a person.
- CFTC positioning (`cftc_cot.py`): 15 futures and currency instruments back to 2002, usable from the Monday after each
  weekly report (the list of 15 and the lag rule are in the module).
- Macro release dates since 2002 (`macro_releases.py`), from ALFRED vintages: the jobs report (299), CPI (298), PCE
  (298), retail sales (299) and advance GDP (100). Counts re-checked in the code.
- VVIX, SKEW, VIX9D, Treasury auction days and bid-to-cover (`market_context.py`).

A survey probed each source with real requests. These were refused or unusable:

- Stooq: a browser check blocks scripted access.
- The Bureau of Labor Statistics schedule pages: blocked.
- Cboe put/call files: they stop in 2019 (`equity_put_call()` refuses with a stale-data error).
- Files on www.sec.gov (insider-transaction detail, 13F, fails-to-deliver, the ticker list): they require a
  User-Agent that identifies the requester. None was sent. The owner has to decide whether to send one.

FINRA short-sale volume (from 2018-08) was reached by a real request but not built. Nothing in the code reads it.

**Checks.**

- 225 offline tests pass (`pytest -m "not live"`, run on 2026-12-09).
- A look-ahead check on three real universes truncated the history at three random dates, rebuilt the inputs and
  compared them. It found 0 changed cells. (Run notes; not repeated here.)
- It exposed one old bug. The stored Fed meeting calendar starts in 2016, so on 2002 to 2015 bars
  `trading_days_to_fomc` counted down to the first 2016 meeting and `fomc_day` was a false 0. Both are now empty before
  2016 (`src/mqlab/calendar_features.py` says so).

**Release hygiene.** No API key was found in any publishable file or in the git history. The owner's location, a
workspace id and user paths were removed. `tests/test_release_hygiene.py` guards it. (The key search was done in the
run notes; the test was re-run for this section.)

**Not done.**

- The review proposed testing one pre-registered combination per family of ideas, tagging ideas by mechanism, and not
  recording an idea when the model fails part-way. None of this is built.
- The forward (paper) path with the new inputs was tested offline only.

**Results under the corrected rules.** The two earlier ideas that had come closest were re-judged (the same code, the
new sample plan and idea count). Both stay inconclusive. Idea 152 (volatility-managed S&P 500, 1993 on): walk-forward
Sharpe 0.69, deflated Sharpe 0.91 against the 0.95 needed, 46 ideas counted. Idea 227 (commodity-futures value):
Sharpe 0.34 over the longer window, deflated Sharpe 0.26. A caution on reading these: the review that proposed the
rule changes had also worked out which ideas they would help, so these two re-tests are not blind, and neither passed.

The first idea on the new data ran through the ordinary path (idea 237, DeepSeek V4.1 Flash): post-earnings drift
across all 502 stocks, ranked on the market-adjusted return of the earnings day from the SEC filing times, one
setting, 8.2 years out-of-sample. Negative: walk-forward Sharpe -0.09 after costs.

**Added on 2026-12-10: insider transactions, short-sale data, licence, and a billing guard.**

- Licence: the owner chose the MIT licence (files `LICENSE` and `THIRD_PARTY_NOTICES.md`).
- Billing guard: the owner allows the free model allowance and nothing billed. The scheduled run now stops asking a model for the rest of
  the UTC day once that model answers that further use would be billed, and asks it again the next day. The lab cannot see or block
  billing if the account ever holds a balance; the guard only reacts to the model's answer.
- Insider transactions: the owner approved sending a contact address to SEC. It is read from an environment variable and sent only to SEC
  hosts. That opened SEC's quarterly insider-transactions data sets (2006 on; the lab uses 2015q4 on). The lab keeps officer and director
  open-market purchases and sales for all 502 companies: about 74,900 filings, 439 companies with at least one purchase, each usable from
  the day after its filing date. A signal sees seven inputs (`insider_buy_value_90d` and the others in `sec_insiders.py`).
- Short sales: FINRA daily short-sale volume (from 2018-08-01, 456 companies) and twice-monthly short interest (from the 2017-12-29
  settlement, 460 companies), five inputs in all (`short_volume_ratio`, `short_interest`, `short_days_to_cover` and two more). A
  per-company ticker history was built from the FINRA files themselves (22 renames; 46 companies ended before the data starts).
- Known weaknesses, as the source docstrings state them. Insiders: the data set does not link a transaction row to one owner, so in a
  filing with several officers or directors the first listed is taken; an amendment that restates only one of several same-day rows can
  be counted twice; titles are not used, and routine and opportunistic trades are not separated. Short sales: the daily file covers only
  trades reported to FINRA facilities; the daily series starts in August 2018, so a rule built on it is flat before that and its measured
  Sharpe is diluted by the flat years; a report is usable only after FINRA's publication, about 8 trading days after settlement;
  FINRA's days-to-cover sentinel (999.99) is read as missing.
- Both are input groups (`insider_transactions`, `short_activity`) for the 502-stock universe on daily bars. A backtest reads the caches
  and downloads nothing; a forward step tries to update them and, with no contact address or no network, names them as missing and uses
  the cached files. The idea-writing model is told the keys, and five published effects (Lakonishok and Lee; Cohen, Malloy and Pomorski;
  Boehmer, Jones and Zhang; Desai and others; Hong and others) are offered only for universes that have the input.

### A copy of the ledger off the machine, and a door to WRDS (2026-12-10)

**The ledger mirror.** `src/mqlab/ledger_sync.py` copies the ledger to a hosted Turso database (SQLite over HTTPS) with nothing
but `requests`: it keeps a hash of every row it has sent, sends the rows whose hash changed, removes rows that are gone locally,
and compares row counts at both ends when it finishes. The local file stays the original and is opened read-only. A scheduled
research run calls it at its end and a failed copy does not fail the run. It refuses to remove most of a mirrored table unless
told to, so a test's ledger or a fresh data folder cannot empty the mirror. It moves no disk space worth the name (the ledger is
35 MB): it is a backup and a way to read the findings from elsewhere. Tested against a stand-in server that runs the same
requests on an in-memory SQLite database (24 tests), and then for real: the first copy sent 2,565 rows in 51 requests and 41
seconds, every table's row count and total text length matched at both ends, and a second run a minute later sent no rows.

**WRDS.** `src/mqlab/sources/wrds.py` is the connection to a university WRDS subscription, which is where CRSP lives: daily
prices of every US stock since 1926 with the companies that failed, and the index membership history. That is the data the
2026-12-05 section says the free sources lack. What is built: a login step the account owner runs in their own terminal (the
password goes to the PostgreSQL password file and nowhere else, and no part of the lab takes it as an argument), one connection
per command with no retry (each connection can raise a two-factor prompt, and ten unanswered ones lock the account), a 15-minute
pause after a failed connection, a `check` that lists the libraries and tables the account can read with their columns, and a
query-to-Parquet writer that refuses any destination outside `data/`. Tested with a stand-in driver (19 tests), then used: the
owner logged in, `check` found 434 libraries (CRSP's daily file from 1925-12-31 to 2025-12-31, the S&P 500 membership history,
Compustat, IBES, 13F holdings, OptionMetrics, short interest and TAQ among them), and one connection downloaded the slice below.

**The CRSP universe.** The download is every stock that was in the S&P 500 at any time since 1990, daily from 1990 through 2025:
7,156,235 rows for 1,326 stocks, 287 MB. From it `python -m mqlab crsp build` makes `crsp/sp500_1995`: the 499 members on
1995-12-31 (one seat was between occupants that day), held fixed, with bars from 1994 for warm-up and the universe starting in
1996. 304 of the 499 stop trading before the end of 2025; a list of today's companies would contain none of those.

- Prices are a total-return index built from CRSP's daily return, which carries the delisting return on a stock's last day, so a
  position in a company that is bought out or fails earns what a holder got and then becomes cash. Bar-to-bar returns match
  compounding CRSP's own returns to 2e-16 on the three stocks compared. Six delisting rows in the whole download have no return;
  the one inside this universe was a delisting for cause and is given -30% (Shumway 1997). 1,469 days with no return are left out.
- Costs use each day's own spread: half the closing bid-ask gap, as a median over the stock's last 21 quotes, between 0.5 and 500
  basis points. The median across stocks was about 53 basis points in 1994 and 50 in 1999 (prices moved in eighths and
  sixteenths of a dollar), 2.4 in 2004 and 0.9 in 2024. The engine now takes a half-spread per bar and instrument where a source
  has one and charges it in place of the fixed figure; with none given, results are unchanged to the last digit (9 tests).
  Closing quotes overstate what a trade at another time of day pays, so this errs toward charging too much.
- NASDAQ share volume before 2004 is divided by the Gao and Ritter (2010) factors, since dealer trades were counted twice.
- Known gaps: borrow and financing rates and exchange fees are today's, applied to every year; one cost estimate made before a
  backtest (the cost-per-year gate for new ideas) still uses a fixed spread, which does not matter while the universe is closed
  to new ideas; the NautilusTrader cross-check ignores per-day spreads.

**What it is used for.** The data ends in 2025 and has no live quotes, so the universe is marked backtest-only: scheduled research
does not see it and `promote` refuses it. Its use is replication. `python -m mqlab replicate ID --universe crsp/sp500_1995` runs
an idea's frozen code on the years the universe has that the idea's own sample does not (1996 through 2015 for an idea developed
on the 502-stock universe), provided the code addresses its instruments generically and needs no input the older data lacks
(earnings days, filings, insider and short-sale data start later; such an idea is refused and nothing is recorded). 186 of the
499 are the same company as a member of the 502-stock universe, and the judge counts those as the same asset.

First run, as a test of the path: idea 201 (12-1 momentum deciles, inconclusive on 2016 onward). On 1996-2015 its frozen rule
earned a Sharpe ratio of 0.00 after costs (t = 0.0; 0.5 after removing market exposure; 2.0 needed), with a 69% drawdown, while
holding the 499 stocks earned 0.62. Spreads, slippage and impact took 19,475 dollars from a 50,000 dollar account over the twenty
years. It did not replicate. The run took 57 seconds.

In the published ledger CRSP identifiers are replaced by a count ("crsp:(499 instruments, licensed)"); the results stay.

**One picture from 1996 to today: `crsp/sp500_pit`.** The owner asked for the CRSP history to be opened to scheduled research,
provided it joins up with the live data. The fixed 1995 list cannot do that (195 of its companies are left, and none of the
companies that came later are in it), so a second universe follows the index itself:

- An instrument is one stretch of index membership: 1,251 of them for 1,221 companies between 1996 and 2025 (31 companies
  left and came back, and each stay is its own instrument). An instrument has bars only while the company was a member, so a
  rule can neither rank nor hold a stock before it joined or after it left; a holding becomes cash on its last day. When a
  company's last member day is followed directly by its delisting (293 cases, mostly takeovers completing), that final day is
  kept, so the holder earns it: +0.95% on average, between -9.9% and +19.7%. The number of instruments with a bar is 500, 500,
  504 and 503 on the first trading day of 1996 and the last of 2005, 2015 and 2025, which is the index's own member count.
- From 2026 the 503 members at the end of 2025 continue on Alpaca's bars for the same company (its ticker as of 2025-12-31),
  scaled to meet CRSP's last price. Over the December 2025 days both have, the two sources' daily returns differ by 0.002% at the
  median and 0.04% at most; a difference above 0.5% would have refused the join, and none was. 500 joined. Three did not (Alpaca
  had no bars for two and non-positive prices for one) and seven have Alpaca bars that stop during 2026 (why was not looked into), so 493 can be quoted today.
  Live quotes come from Alpaca on the same scale. Membership after 2025 is frozen at the end-2025 list until CRSP's next yearly
  file; additions to the index during 2026 are missing.
- Spreads are per day through 2025 and Alpaca's measured figure after. Whether an instrument can be quoted is answered from
  stored facts with no request, since the pipeline asks it of all 1,251 at every step.

What had to change for a universe whose members come and go, each found by a test that fails without the fix:
the freshness check looked at the first listed instrument (now the first quotable one); a forward step sent every weight to the
simulated broker, which asked for a quote on every instrument, former members included (now only what is held or targeted);
the buy-and-hold benchmark spread new money over companies that had already left and drifted to half cash on a test panel, so
a market-only rule measured a beta of 1.19 against it (now 1.00: money goes only to what still trades); the cost-per-year gate
used today's spread for every year (now the spread of the day each trade happens); and the code sandbox ran out of memory
receiving 555 MB of JSON, so panels now travel as binary files, bit-for-bit the same numbers, 370 MB, with a 4 GB cap for panels
this large. The idea-writing models are told how the universe works (members by date, empty outside membership, rank only
priced columns, costly before 2001) and are never sent an identifier, a ticker or a price from it.

The bar for an idea here: 25.3 out-of-sample years. With the 40 earlier ideas on the same companies counted (186 of the
companies are the same as in the 502-stock universe, and the judge treats them as one asset), a single-setting idea needs a
Sharpe ratio of about 0.76 to be told from luck, against about 1.34 on the 502-stock universe; with no earlier ideas it would
be 0.33. One judged idea takes about three and a half minutes.

The first model-written idea on it is hypothesis 241 (2026-12-10): short a company for 10 or 20 trading days after it joins the
index, against a long equal-weight hedge, a rule that needs the dated membership and could not be tested on a fixed list. Two
free models were tried first and wrote nothing (one answered "overloaded" for 41 minutes, the other was stopped after 56 with
no reply), so with the owner's permission, once, the idea was written by Claude Sonnet through `--llm claude:sonnet`, which
gets the same prompt and no data. Verdict `inconclusive`: walk-forward Sharpe 0.08 over 23.3 out-of-sample years after costs
(buy-and-hold 0.57), deflated Sharpe 0.04 after 42 ideas on the same assets, largest loss 50%. Trading cost is what sinks it:
31,000 to 43,000 in spread, slippage and impact on a 50,000 account over the whole run from 1996, depending on the holding
length. The command took 12 minutes 39 seconds, model call included; from the idea being recorded to its verdict was just
under twelve of them, for a benchmark and two settings on 1,251 instruments.

Rules that follow from WRDS's terms: the data is for academic, non-commercial research; local copies stay private and are deleted
when the university affiliation ends; code and aggregated results may be shared, prices and per-stock series may not. So nothing
from WRDS goes into the repository, the hosted mirror (private, behind a token) receives results and instrument identifiers but never prices, and nothing scheduled connects to WRDS.

### Getting ready to publish: a stranger's first hour (2026-12-11)

The owner asked whether a stranger could use a lab that lists twenty-odd API keys. Measured on a clean copy of the
publishable files with no keys, on Windows and in Linux (WSL): 32 of the 37 adapters and 40 of the 49 universes need
no key, but the shortest path to a judged idea was a silent 12-minute probe of every market (713 s, 124 MB), three
offline tests failed on a machine that was not the owner's, Python 3.10 failed with a traceback, and `submit` without
Docker recorded an `error` verdict that then counted as a trial.

What was built, each with offline tests (494 pass on Windows, 490 in Linux with 5 skipped):

- `python -m mqlab doctor`: Python, packages, network, Docker, model, key names (never values), what is unlocked, and
  the next step. `python -m mqlab quickstart`: about ten seconds, 7 MB, no key, model or Docker.
- A fresh clone starts from the published ledger. `import_jsonl` loads `experiments/ledger.jsonl` into an empty ledger
  only; loading it and exporting again gives the same file byte for byte. Without this, quickstart judged plain
  momentum on nine sector ETFs against a luck bar of one idea and called it promising, while the same idea is
  published as idea 28, inconclusive. Quickstart now re-judges idea 28 on a throwaway copy of the ledger and prints
  both verdicts: published, Sharpe 0.62 and deflated Sharpe 0.69 after 8 trials; today, 0.63 and 0.78 after 25 ideas
  on the same assets. Nothing is added, so it can be repeated. A loaded idea cannot be promoted until it is re-judged
  locally, because the export carries no holdout record.
- `submit FILE.py` takes a signal file with an `IDEA` dict, read as text and run only in the container. With no
  Docker it refuses before recording anything. With no model the wording check still runs and the result says the
  model check was skipped. Running a person's file outside the container was considered and not built: the lab cannot
  tell a person's file from a model's.
- One-line errors for a missing key, file, network, model or Docker (`MQLAB_DEBUG=1` shows the traceback); progress
  lines during the first probe; crontab lines that are valid and quoted; a second checkout on one Windows machine can
  no longer take over the first one's scheduled tasks.
- `.env.example` in tiers (nothing required; one free key; optional; reserved names that no code reads), a CI workflow
  for three systems and Python 3.11 to 3.14, `CONTRIBUTING.md`, `SECURITY.md`, `docs/GUIDE.md`, `docs/DATA.md`, and
  a shorter README.

What a security review of the publishable files found and what was done: no key or token in any file (every value
in the owner's `.env` was searched for). The hygiene test itself contained the owner's name; it now reads such terms
from a git-ignored file. Two real CRSP identifiers used as examples in code and tests were replaced with made-up
ones. The `opencode` and `claude` command-line tools were started with every key in the environment; they now get
none of the data keys. A code path stored in the ledger could point outside `experiments/generated/`; it is now
refused. The ideas page has a content-security policy that blocks any network request. Not done: the RD-Agent setup
script still downloads its installer without a checksum, and the sandbox image is not pinned by digest.

Not tested: macOS (the CI workflow will be its first run), cron itself, and a non-editable install, which is not
supported.

### Microsoft RD-Agent on lab data

`python -m mqlab ideate --proposer rdagent --n 2 --universe binance_spot/btc_eth` (then spelled `rdagent research --loops 2`) completed two RD-Agent 1.0.0
loops in WSL2 on the lab's Binance spot data. SQLite hypotheses 101 and 102 have source `rdagent`.
The volume-weighted moving-average crossover and volatility-adjusted volume breakout were both
`inconclusive`. Their out-of-sample Sharpe ratios were 0.395 and 0.242, with deflated Sharpe ratios of
`5.697e-9` after 212 trials and `3.928e-7` after 218 trials. The first loop rejected an oversized
parameter grid and recorded the error before revising the signal. The ledger contains the benchmark,
candidate attempts, costs, verdicts and code hashes.

The same command on `cross/cash_and_carry_btc` completed two more loops
on Binance spot and Hyperliquid BTC perpetual data with funding. The funding-rate trend signal
(hypothesis 103) was `negative` with out-of-sample Sharpe −2.202 and deflated Sharpe `0.004477` after
432 trials. The percentile and volatility-scaled variant (104) was `inconclusive` because no parameter
set reached ten trades.

A third session on `cross/cross_asset` added hypothesis 105
(a stock-bond relative-momentum regime switch on SPY, TLT, GLD and BTC): `inconclusive`, because no parameter
set traded at least ten times. With idea 106 (above) that makes six RD-Agent hypotheses: five inconclusive, one
negative, none promising.

The stock RD-Agent scenario (`rdagent fin_factor`: Qlib, China
A-shares, RD-Agent's own backtester, nothing to do with the lab's engines) was run once as a proof that the
upstream loop works here. It proposed five price-volume factors, coded them, backtested them in Docker and
wrote feedback: IC 0.0295 against 0.0311 for its Alpha158 baseline, annualized excess return after cost 1.6 %
against 3.9 %, so it kept the baseline. Getting there needed three fixes to RD-Agent 1.0.0 as published, all
found on the way: its Qlib data download calls a module its own pinned Qlib does not have;
it installs pandas 3, which breaks its `pandarallel` dependency (pinned below 3, so the Linux side runs
pandas 2.3 while Windows runs 3.1; the engine tests pass on both); and the MLflow in its image refuses Qlib's
file store unless `MLFLOW_ALLOW_FILE_STORE=true` is passed in. Those stock results are not in the lab's ledger,
and the stock scenario has since been removed from the command line: the lab has one pipeline, and results
that bypass its data, costs and judge do not belong in it. The pandas pin is kept in `setup.sh`.

Live execution was outside this verification. WSL passed the 32 core engine tests, and its optional
NautilusTrader tests were skipped because the package was absent there. The signed RD-Agent trace
reopened and the UI health endpoint responded. The full Windows suite finished with 355 passes and three
live-data failures that reproduced on an unmodified checkout of `HEAD`. Polymarket returned an empty
bid side, TCGCSV and MTGJSON overlapped on one date instead of two, and the Treasury par and real curve
endpoints returned HTTP 404. The focused Windows RD-Agent, sandbox, engine and framework tests passed
all 79 cases. See [the integration guide](../integrations/rdagent/README.md).

## 5. Fidelity: what the simulations assume

| Tier | What fills are simulated against | Used by |
| --- | --- | --- |
| `bars` | One bar's close, one bar after the signal, plus a spread/slippage/impact model and a cap on the share of bar volume | Bar engine, Nautilus bridge |
| `settlement` | One observed entry price and the real outcome | Event and spread engines |
| `quotes` / `orderbook` | Real bid/ask or book | Only where a source has them (Kalshi candle quotes, tick FX); no order-book replay is implemented |

Not modelled anywhere: queue position, partial fills through a book, latency, margin calls and liquidation,
option early exercise, borrow availability, taxes. A bar-level result should never be read as execution-accurate.

## 6. What needs paid data, credentials or a human

Full list with reasons: the `blocked` and `unsupported` tables in `docs/COVERAGE.md`. The key template is `.env.example`.

**Paid data (no free route found):** full US option-chain history and index options (OPRA); individual expired
futures contracts other than VIX; corporate bond trades (TRACE); timestamped multi-book US sportsbook odds; EU carbon
futures; historical DeFi borrow rates.

**Free keys that would unlock the most** (email-only sign-up unless noted):

| Key | Unlocks |
| --- | --- |
| Alpaca paper-only account | US equity trades, quotes and minute bars since 2016; option bars since 2024; a real paper-trading venue |
| Massive (formerly Polygon) basic | Two years of minute bars for every US ticker including delisted ones |
| Tiingo | Thirty years of raw and adjusted daily bars with explicit corporate-action factors |
| FRED, EIA, PJM, ENTSO-E, USDA | Point-in-time macro vintages; gas hubs; PJM power; all European zones; cash agricultural reports |
| CoinGecko demo, Alchemy | DEX pool history; a reliable archive RPC for on-chain backfills |
| OANDA practice (may ask for a phone number) | Bid/ask FX candles down to five seconds |

**A human must create these:** Databento (payment card; its $125 trial credit covers expired futures and option
history), The Graph (login may need a wallet signature), Etherscan (its terms forbid automated sign-up), and any
brokerage with identity checks (Interactive Brokers, Tradier).

**Not available from the United States:** Betfair's order-book history, API and account; trading on Polymarket's
international exchange, Binance and Bybit derivatives, and Deribit (their public data works and is what is used).

**Most of these sign-ups were not done.** Only Alpaca, Tiingo, Massive and EIA have an adapter that reads a key
today (`.env.example` says which names are reserved). Keys go in `.env` (git-ignored).

**LEAN (QuantConnect) is blocked on disk space.** Docker Desktop and WSL2 are installed and the engine starts. The
`quantconnect/lean` image is 13-14 GB compressed and roughly 30 GB unpacked, and Docker keeps both forms; the drive
had about 32 GB free, so it was not pulled. About 60 GB free is needed. `lean init` also needs a QuantConnect login;
the documented no-account route is in `research/engines.json`, untested.

## 7. Reproducing

```
set PYTHONPATH=src
python -m pytest tests -q            # engine arithmetic plus live adapter tests (network)
python -m mqlab verify               # re-fetch every adapter's sample and re-run every example
python -m mqlab report               # rebuild registry/coverage.json and docs/COVERAGE.md
python examples/<adapter>.py         # any single market
python -m mqlab run --proposer template --n 3     # the whole pipeline once (section 4)
```
