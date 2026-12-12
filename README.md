# multimarket-quant-lab

**A research lab that tests trading ideas and is built to say no.** A model (or you) proposes a rule. The lab
backtests it on real market history after measured costs, and a strict judge decides whether the result can be told
from luck. Most ideas cannot.

[![Tests](https://github.com/lukejun001/multimarket-quant-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/lukejun001/multimarket-quant-lab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Paper trading only](https://img.shields.io/badge/trading-paper%20only-lightgrey.svg)

> [!NOTE]
> Research and paper trading only. No code in this repository places an order, and nothing here is investment advice.

<p align="center">
  <img src="docs/assets/verdict-funnel.png" alt="223 ideas judged: 121 negative, 87 inconclusive, 12 error, 3 promising" width="760">
</p>

Every idea the lab has judged is in this repository, failures included: [`experiments/ledger.jsonl`](experiments/ledger.jsonl).

## What it does

- **Proposes ideas** four ways: built-in strategies, a model choosing a strategy and parameters, a model writing new
  signal code, or a file you write yourself.
- **Tests on real data** from 37 sources: stocks, ETFs, FX, futures, crypto, rates and a few stranger markets.
  32 of them need no API key.
- **Charges real costs**: each venue's fees plus spreads measured from quotes, at an account size you set.
- **Judges against luck**: walk-forward testing, a locked holdout, and a deflated Sharpe ratio that counts every
  earlier idea tried on the same assets. The more you try, the more each new idea has to show.
- **Forward-tests survivors** on live public quotes in a simulated account.
- **Keeps everything**: every idea, trial, cost and verdict goes in a ledger, and negative results are shown to
  later proposers so they are not repeated.
- **Sandboxes generated code**: model-written code runs only in a Docker container with no network.

```mermaid
flowchart LR
  idea["Idea<br/>model, template or you"] --> code["Signal<br/>built-in, or code in a no-network sandbox"]
  code --> bt["Backtest after costs<br/>walk-forward, last 15% locked"]
  bt --> judge{"Judge<br/>better than luck?"}
  judge -->|promising| gate{"Promotion gate<br/>holdout, engine replay"}
  gate -->|pass| paper["Paper forward test<br/>live quotes, no real orders"]
  code -->|"look-ahead, too few trades"| ledger[("Ledger")]
  judge -->|"negative or inconclusive"| ledger
  gate -->|fail| ledger
  paper --> ledger
```

## Quick start

You need Python 3.11 or newer and git. No API key, no Docker, no model.

**macOS**

Apple's built-in `python3` is usually older than 3.11, and `git` arrives with the Xcode Command Line Tools. Install
a current Python first, from [python.org](https://www.python.org/downloads/macos/) or with Homebrew:

```bash
xcode-select --install               # if git is missing; provides git
brew install python@3.12             # or install the package from python.org
git clone https://github.com/lukejun001/multimarket-quant-lab
cd multimarket-quant-lab
python3.12 -m venv .venv             # use the version you installed
source .venv/bin/activate
python -m pip install -e ".[dev]"    # about a minute, about 300 MB
```

`python --version` after activation must print 3.11 or newer. If it prints 3.9, the virtual environment was made with
the built-in Python: delete `.venv`, install a newer Python, and run the `python3.12 -m venv` line again.

**Linux**

```bash
git clone https://github.com/lukejun001/multimarket-quant-lab
cd multimarket-quant-lab
python3 -m venv .venv                # Ubuntu: sudo apt install python3-venv  first
source .venv/bin/activate
python -m pip install -e ".[dev]"    # about a minute, about 300 MB
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/lukejun001/multimarket-quant-lab C:\src\multimarket-quant-lab   # a short path
cd C:\src\multimarket-quant-lab
python -m venv .venv
.venv\Scripts\activate               # refused? run: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install -e ".[dev]"
```

**Then, on any system**

```bash
python -m mqlab doctor               # is this machine ready, and what is unlocked
python -m mqlab quickstart           # reproduce one published result on your machine
python -m mqlab app                  # browse every idea in your browser
```

`quickstart` loads the published ledger, downloads a few megabytes of public prices and re-judges one published
idea in about ten seconds. Its output, with long lines cut:

```text
2/4  Reproducing published idea 28: ts_momentum on yahoo/us_sector_etfs (published verdict INCONCLUSIVE, ...
3/4  Downloading daily prices from Yahoo (public, no key) ...
     6748 daily bars x 9 ETFs. Costs charged: about 2.1 basis points a trade (0.10 fee + 1.0 half-spread ...
     Loaded the published ledger: 223 ideas already judged, so the luck test counts what was already tried.
4/4  Published: INCONCLUSIVE (judged 2026-11-21): positive out-of-sample (Sharpe 0.62) but deflated Sharpe ...
     Here today: INCONCLUSIVE (10 s): positive walk-forward (Sharpe 0.63) but deflated Sharpe 0.78 is below
                 0.95 after 25 ideas on the same assets (not distinguishable from luck)
     Luck test: deflated Sharpe 0.78 (0.95 needed) after 25 ideas tried on these ETFs; out of sample it
                earned Sharpe 0.63 after costs, against 0.58 for holding the same ETFs.
     Nothing was added to the ledger: the reproduction ran on a throwaway copy, so it can be repeated ...
```

Plain momentum on sector ETFs makes money and still fails: after 25 ideas on the same nine ETFs, a Sharpe of 0.63
is not enough to rule out luck.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ledger-browser-dark.png">
  <img src="docs/assets/ledger-browser-light.png" alt="The ledger browser: every idea with its verdict, out-of-sample Sharpe and the chance it is not luck">
</picture>

**[Browse the live ledger →](https://lukejun001.github.io/multimarket-quant-lab/)**

Stuck? See [troubleshooting](docs/GUIDE.md#troubleshooting) in the guide.

## Do I need API keys?

No. Keys only add markets.

| You have | What works | Cost |
| --- | --- | --- |
| **Nothing** | 32 of the 37 data sources: Yahoo (ETFs, stocks, FX, futures), Binance, OKX, US Treasury, CFTC, SEC, FINRA and more. The quick start, the ledger browser, backtests and your own ideas. | Free |
| **One Alpaca paper key** | Adds US stocks and ETFs from 2016, including the 502 companies in the S&P 500 at the end of 2015 (later delistings included), daily to 15-minute bars. | Free, email sign-up, no card |
| **Optional extras** | A Tiingo key (30+ years of daily bars). A model key or a local model, if you want models to propose ideas. Docker, to run model-written code or your own. | Free tiers exist |
| **A university WRDS account** | 30 years of CRSP history with point-in-time S&P 500 membership. Licensed data: it stays on your machine and is never published. | Institutional only |

A source whose key is missing reports `blocked` and names the variable it needs. Everything else keeps working.
Details and each source's terms: [docs/DATA.md](docs/DATA.md).

## The result so far

As of 2026-12-12 the ledger holds 223 ideas:

| Latest verdict | Ideas | Meaning |
| --- | ---: | --- |
| negative | 121 | Lost money out of sample, after costs. |
| inconclusive | 87 | Made money, but not by enough to rule out luck. |
| error | 12 | The run itself failed. |
| promising | 3 | Passed every check. |

The three promising ideas are one trade: cash-and-carry on a crypto perpetual (long spot, short the perpetual,
collect funding), with the perpetual on a venue closed to US residents. The lab proposes nothing new there; the
owner's three paper tests of it, opened earlier, are still running. In all three, a model picked a built-in strategy
and its parameters. No idea whose signal code a model wrote has passed: 106 so far, 54 negative, 40 inconclusive, 12 errors.

That is the expected outcome. Out-of-sample histories are short, costs eat small edges, and public data is heavily
mined. The dated account of what was tried and what changed is in [docs/REPORT.md](docs/REPORT.md).

## How an idea is judged

- **Locked holdout.** The last 15% of history is never used to choose parameters or reach a verdict, and no model
  sees it. It is read once, at promotion.
- **Walk-forward.** Parameters are re-chosen at four points using only earlier data. The verdict comes from the
  stitched out-of-sample blocks.
- **Luck adjustment.** A deflated Sharpe ratio of at least 0.95, counting every earlier idea that shares an asset.
- **Market exposure.** What is left after removing buy-and-hold exposure must be positive.
- **Stability.** At least half of the parameter sets tried must make money out of sample.
- **Look-ahead check.** The signal is re-run on shortened histories. If an earlier decision changes, it is rejected.
- **Behaviour check.** Code that trades fewer than 10 times, or would spend over 25% of the account a year on
  costs, is sent back before any backtest.
- **No survivorship in the stock universe.** The 502 stocks are the S&P 500 as it stood at the end of 2015, fixed
  before the sample starts, with the companies that were later bought or delisted.

## Test your own idea

Copy [`examples/my_first_idea.py`](examples/my_first_idea.py), edit the rule, and submit it. It goes through the
same gates as every other idea. This needs Docker running, because the lab runs all outside code in the sandbox.
The first submit builds the sandbox image, which downloads a Python base image once.

```python
IDEA = {
    "title": "Monthly rotation into the three strongest US sectors",
    "reason": "Sector momentum: news about an industry is absorbed slowly. Falsified by no excess "
              "return over holding all nine sectors equally, after costs.",
    "universe": "yahoo/us_sector_etfs",
    "instruments": "all",
}
PARAM_GRID = {"lookback": [126, 252]}

def signal(prices, volumes, funding, params, features):
    ...  # return target weights per bar; a weight set on bar t trades at the close of bar t+1
```

```bash
cp examples/my_first_idea.py my_first_idea.py     # Windows: copy examples\my_first_idea.py .
python -m mqlab submit my_first_idea.py           # a title can be used once: change it for each new idea
python -m mqlab backtest ts_momentum yahoo:SPY --start 2015-01-01   # or try a built-in rule; records nothing
```

## Let models propose ideas (optional)

Set a model with `--llm` or `MQLAB_LLM`: `openrouter:<model>`, `openai:<model>`, `nvidia:<model>`,
`ollama:<model>` (local, no key), `claude`, or any OpenAI-compatible endpoint.

```bash
python -m mqlab llm                                         # one test call
python -m mqlab ideate --proposer code --n 2 --llm ollama:<model>
python -m mqlab schedule install                            # research hourly, forward tests every 15 minutes
```

The scheduler uses Windows Task Scheduler; on macOS and Linux it prints crontab lines instead. See the
[guide](docs/GUIDE.md) for all commands and settings.

## Limits

- Backtests fill at one bar's close, one bar after the signal, with modelled costs. They do not model queue
  position, latency, margin calls, borrow availability or taxes.
- Free data sources revise, drop and mislabel history. Known gaps are listed in [docs/DATA.md](docs/DATA.md).
- Short samples mean a real edge can fail the luck test and a lucky one can pass. The judge lowers the second risk
  and raises the first.
- `lab.toml` describes one owner: a US resident with a 50,000-dollar working account. Edit `[access]` and `[costs]`
  for yourself.
- Free hosted models are often overloaded, so unattended research runs sometimes produce nothing.

## Documentation

| | |
| --- | --- |
| [docs/GUIDE.md](docs/GUIDE.md) | Install notes per system, every command, settings, the scheduler, troubleshooting. |
| [docs/DATA.md](docs/DATA.md) | Every data source, what needs a key, licences and known gaps. |
| [docs/REPORT.md](docs/REPORT.md) | The dated research log: what was tried, what broke, what changed. |
| [docs/ADDING_AN_ADAPTER.md](docs/ADDING_AN_ADAPTER.md) | How to add a market. |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) | Rules for changes; how keys, generated code and licensed data are handled. |

## Licence

MIT: see [LICENSE](LICENSE). Data sources have their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). A personal research project, in active use.
