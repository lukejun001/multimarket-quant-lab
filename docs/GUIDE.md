# Guide

How to install the lab, what each command does, how ideas are judged and how to change the settings. The
[README](../README.md) is the short version. For data sources and keys see [DATA.md](DATA.md).

Nothing here places a real order. The lab backtests and runs simulated ("paper") accounts only.

## Install

You need Python 3.11 or newer and git. Check the version first: `python --version` (`python3 --version` on
macOS and Linux). It was tested by hand on Windows and Linux, with Python 3.11 to 3.14. On macOS the CI workflow runs
the offline tests, but the install below has not been walked through by hand. The one macOS difference is Python:
Apple's `python3` is usually older than 3.11, so install a current one first.

Install from a clone, with `-e`. A plain `pip install .` is not supported: the lab finds `lab.toml`, `data/` and the
ledger next to the source tree.

**Windows (PowerShell).** Clone to a short path.

```powershell
git clone https://github.com/lukejun001/multimarket-quant-lab C:\src\multimarket-quant-lab
cd C:\src\multimarket-quant-lab
python -m venv .venv
.venv\Scripts\Activate.ps1          # refused? run: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install -e ".[dev]"
```

**macOS.** Apple ships an older `python3`, and `git` comes with the Xcode Command Line Tools. Install a current
Python from [python.org](https://www.python.org/downloads/macos/) or with Homebrew, then make the virtual environment
with that interpreter (`python3.12` below stands for the version you installed).

```bash
xcode-select --install              # if git is missing; provides git
brew install python@3.12            # or install the package from python.org
git clone https://github.com/lukejun001/multimarket-quant-lab
cd multimarket-quant-lab
python3.12 -m venv .venv
source .venv/bin/activate
python --version                    # must be 3.11 or newer
python -m pip install -e ".[dev]"
```

**Linux.**

```bash
git clone https://github.com/lukejun001/multimarket-quant-lab
cd multimarket-quant-lab
python3 -m venv .venv               # Ubuntu: sudo apt install python3-venv  first
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The install takes about a minute and about 240 to 360 MB. After it, `mqlab <command>` works as well as
`python -m mqlab <command>`. This guide uses the second form.

Three traps:
- **Python too old.** On Python 3.10 an old pip can spend minutes backtracking instead of saying the Python is too old.
- **Long Windows paths.** A path over 260 characters breaks `pip install`, unless Windows long paths are enabled.
- **Ubuntu.** `python3 -m venv` fails until `python3-venv` is installed.

### First three commands

```bash
python -m mqlab doctor        # is this machine ready, and what is unlocked
python -m mqlab quickstart    # one published result, reproduced on your machine
python -m mqlab app           # browse every idea in your browser
```

`doctor` checks Python, packages, network, Docker, model, which keys are set (names only, never values) and which
research universes are unlocked, then prints the one most useful next step. It exits with 0 when the keyless path
works. `doctor --offline` skips the network check and `doctor --json` prints JSON.

`quickstart` needs no key, no model and no Docker. It downloads a few megabytes of public daily prices from Yahoo and takes
about ten seconds. On a fresh clone it first loads the published ledger (`experiments/ledger.jsonl`) into your local
ledger (`data/experiments.sqlite`), so the luck test counts every idea already tried. It then re-judges one published
idea with today's rules and prints the published verdict next to yours. The re-run happens on a throwaway copy:
nothing is added to your ledger, so you can repeat it.

`quickstart --empty` starts from an empty ledger instead: it judges one built-in idea and records it. With nothing
else in the ledger the luck bar is as low as it gets, so that idea can come out `promising`; the output says so.

Ideas loaded from the published ledger can be browsed, counted and re-tested (`test ID --retest`). They cannot be
promoted until they are re-judged on your machine, because the published file does not carry their holdout record.

## The pipeline

```text
ideate  ->  test  ->  promote  ->  paper  ->  status          python -m mqlab run   does all five, once
```

| Stage | What it does |
| --- | --- |
| `ideate` | Proposes ideas. `--proposer template`: every built-in strategy on every universe, no model. `spec`: a model picks a built-in strategy and its parameters. `code`: a model writes new signal code. `rdagent`: Microsoft RD-Agent drives the code-writing loop. `claude`: `spec` with `--llm claude`. |
| `test` | Backtests and judges every untested idea (rules below). |
| `promote` | Freezes a tested rule for a forward test. Automatic only for `promising` ideas that also make money on the locked holdout and, for built-in strategies, in a replay through the NautilusTrader event engine. |
| `paper` | One forward step per completed bar, on live public quotes, in a simulated account. Sized as one book (risk parity across correlated groups, volatility target, no leverage) with risk rules. No real order. |
| `status` | The funnel, each forward test against its backtest, and the book as a whole. |
| `app` | Every idea and its result as one web page (`data/app/ideas.html`). |

## Commands

`python -m mqlab --help` lists them all, and `python -m mqlab <command> --help` shows the options of one.

| Group | Command | What it does |
| --- | --- | --- |
| Start here | `doctor` | Check this machine, show what is unlocked, name the next step. |
| | `quickstart` | Load the published ledger and reproduce one of its results. No key, model or Docker. `--empty` starts from nothing. |
| Pipeline | `run` | `ideate`, `test`, `promote`, `paper` and `status`, once. Takes `--proposer`, `--llm`, `--n`, `--universe`, `--adapters`, `--capital`. |
| | `ideate` | Propose ideas: `--proposer template\|spec\|code\|rdagent\|claude`, `--n`, `--universe`, `--llm`. |
| | `test [ID ...]` | Backtest and judge what is untested, or the given ids. `--retest` judges again. |
| | `replicate ID` | Run an idea's frozen rule once on data it was not developed on: `--start`/`--end`, `--instruments` or `--universe`. |
| | `promote [ID ...]` | Freeze tested ideas for forward testing. No ids: every `promising` one that passes the checks. |
| | `paper [ID ...]` | One forward step per completed bar. `--watch SECONDS` keeps stepping. |
| | `status` | Where every idea stands, and each forward test against its backtest. |
| | `stop DEPLOYMENT_ID` | End a forward test and close its simulated positions. |
| | `allocate` | Size the active forward tests as one book. |
| | `monitor` | Write the forward-test report (`data/monitor/forward_tests.md`) and print its summary. |
| | `record` | Save data that venues keep no history of (Coinbase US perpetual funding). The scheduler runs it. |
| | `app [--no-open] [--out PATH]` | Write the ideas page and open it in the browser. `--out` writes it to PATH instead, unopened. `--published --out PATH` builds it from the published ledger alone, in a throwaway database. |
| | `costs` | What one trade costs on each instrument open for research. Takes several minutes. |
| | `universes [--refresh]` | Which markets new ideas may use under `lab.toml`, and why not the rest. |
| | `submit FILE` | Judge your own idea. Needs Docker. |
| | `daily [--force]` | The scheduled research run. Needs Docker and a model. |
| | `schedule install\|status\|remove` | The recurring jobs. |
| | `llm [SOURCE]` | Show which model is used, and make one real call to prove it answers. |
| | `bench [SOURCE ...]` | Score models on five coding tasks with a known answer. |
| Tools | `adapters` | List data adapters and whether each can run here. A missing key is named. |
| | `backtest STRATEGY ID [ID ...]` | One built-in strategy on given instruments. Records nothing. |
| | `verify [ID ...]`, `coverage`, `report` | Fetch real sample data for adapters and run their examples; rebuild the coverage summary; write `docs/COVERAGE.md`. |
| | `ledger [--force]` | Export the ledger to `experiments/ledger.jsonl`. Refuses to replace it with a ledger that has fewer ideas; `--force` does it anyway (`git checkout experiments/ledger.jsonl` restores the file). |
| | `rdagent setup\|health\|status` | The RD-Agent install behind `--proposer rdagent`. |
| Owner's extras | `sync [--status \| --full]` | Copy the ledger to a hosted mirror. |
| | `wrds login\|check\|status` | Store a WRDS login, list what it can read. |
| | `crsp pull\|build\|status` | The local cache of licensed CRSP data. |

`backtest` strategies: `ts_momentum`, `ma_cross`, `mean_reversion`, `xs_momentum`, `pairs`, `vol_target_trend`,
`funding_carry`, `basis_carry`, `buy_and_hold`, `equal_weight_rebalanced`. Instrument ids look like `yahoo:SPY`
or `binance_spot:BTCUSDT`. Example: `python -m mqlab backtest ts_momentum yahoo:SPY --start 2015-01-01`.

The first `universes` run, and the first `run` or `ideate`, probes every market live. On a cold clone that takes
about 10 to 12 minutes and about 125 MB, with one progress line per market. The answer is then remembered for 12 hours.

Running `run`, `test` or `submit` rewrites `experiments/ledger.jsonl` from your local ledger: the published ideas plus
yours if you started from the published ledger, only yours if you started with `--empty`. To get the published file
back, use `git checkout experiments/ledger.jsonl`. Do not commit your own ledger in a pull request.

## Your own idea

```bash
cp examples/my_first_idea.py my_first_idea.py       # Windows: copy examples\my_first_idea.py .
python -m mqlab submit my_first_idea.py
```

Docker must be running. The lab runs all outside code, yours or a model's, only in a container with no network. The
first run builds the sandbox image (`integrations/sandbox/Dockerfile`), which downloads a Python base image once. Without
Docker, `submit` refuses in one line and records nothing. No model is needed. `--no-llm` guarantees that none is called;
otherwise a configured model is used only for an extra novelty check.

The file holds three things. [`examples/my_first_idea.py`](../examples/my_first_idea.py) has the full contract.

- `IDEA`: a plain dict with `title`, `reason`, `universe` (a key from `python -m mqlab universes`) and
  `instruments` (`"all"` or a list). A title can be used once.
- `PARAM_GRID`: parameter names to lists of values, at most 8 combinations. Each combination is a trial, and trials
  raise the bar the idea must clear.
- `signal(prices, volumes, funding, params, features)`: returns target weights per bar, as fractions of equity.

Timing: a weight set on bar `t` may use data up to bar `t` and is traded at the close of bar `t+1`. The lab re-runs the
signal on shortened histories and rejects the idea if any earlier weight changes.

A `.json` file with `title`, `reason`, `universe`, `instruments` and `code` also works. A list of ideas is accepted.

## Models (optional)

A model is needed only for `--proposer spec`, `--proposer code` and `daily`. `code` and `daily` also need Docker.
A missing model or Docker is reported at once in one line. Set the model with `--llm` or `MQLAB_LLM` in `.env`.

| Form | Meaning |
| --- | --- |
| `openrouter:<model>`, `openai:<model>`, `nvidia:<model>`, `aihubmix:<model>` | Hosted models. Each needs its own key (see `.env.example`). |
| `ollama:<model>` | A local model through Ollama. No key. |
| `opencode:<provider>/<model>` | The OpenCode CLI. |
| `claude` or `claude:<model>` | The Claude Code CLI, under its local login. |
| `<name>:<model>` | Any OpenAI-compatible endpoint, once `MQLAB_LLM_<NAME>_BASE_URL` (and, if it needs one, `MQLAB_LLM_<NAME>_API_KEY`) is set. |

With nothing set, the lab uses the OpenCode CLI if installed, else the Claude CLI, else NVIDIA if `NVIDIA_API_KEY`
is set. `python -m mqlab llm` shows the choice and makes one test call.

```bash
python -m mqlab llm
python -m mqlab ideate --proposer spec --n 2 --llm ollama:<model>
python -m mqlab ideate --proposer code --n 2 --llm ollama:<model>      # needs Docker
```

The RD-Agent proposer needs WSL2 or Linux and its own setup (`python -m mqlab rdagent setup`).

## How ideas are judged

Every idea goes through the same steps. The constants below are the ones in the code and `lab.toml` today.

| Safeguard | Rule |
| --- | --- |
| Locked holdout | The last 15% of every sample is not used to choose parameters or reach a verdict, and is never shown to a model. It is read once, at promotion. |
| Walk-forward | 4 folds. Parameters are re-chosen using only earlier data. The first training window is 40% of the development sample, capped at 3 years (1 year for a single parameter set). The verdict comes from the stitched out-of-sample blocks. |
| Luck adjustment | A deflated Sharpe ratio of at least 0.95. It counts every earlier idea on the same asset. A ticker from Yahoo, Alpaca, Tiingo or Massive is one asset. |
| Market exposure | The return left after removing buy-and-hold exposure must be positive. A book of up to 10 instruments is also checked against each instrument's own return. |
| Stability | At least half of the parameter sets tried must make money out of sample. |
| Look-ahead check | The signal is re-run on shortened histories. If an earlier decision changes, the idea is rejected. |
| Behaviour check, before any backtest | Code that trades fewer than 10 times, or would spend more than 25% of the account a year on costs (`max_cost_per_year`), is sent back to its author. |
| Costs | Each venue's published fees plus spreads measured from quotes, at the account size in `[costs]` (50,000 by default). |
| No survivorship in stocks | The 502 stocks are the S&P 500 as it stood at the end of 2015, fixed before the sample starts, later delistings included. |
| Replication | A replication must reach a t-statistic of at least 2.0, corrected for every replication recorded so far. On dates that overlap the original sample it can only support a verdict. |
| Forward test | Called "working" only at 182, 365 and 730 days, and only at about 2.13 standard errors (the 5% level split over three looks). It needs 20 marks (`min_marks`) before it is compared with its backtest. |

Verdicts: `promising` (passed every check), `inconclusive` (made money, but not by enough to rule out luck), `negative`
(lost money out of sample after costs), `error` (the run itself failed). Negative results are kept and shown to later
proposers so they are not repeated.

Backtests fill at one bar's close, one bar after the signal. They do not model queue position, latency, margin calls,
borrow availability or taxes.

## Settings

`lab.toml` holds the settings, with a comment on each. Edit it and run again. It describes one owner: a US resident
with venue access to match, Binance.US fees for crypto spot, a 50,000-dollar account and 3 ideas a day on free models.
A new user should change these first.

| Section | Setting | What it does |
| --- | --- | --- |
| `[access]` | `closed_venues` | Venues you cannot use. No idea is proposed there and none is promoted automatically. Default: Hyperliquid, Binance futures, Deribit, OKX swaps. Empty it if you can trade them. |
| `[costs]` | `account_size` | Account size in dollars. Cost depends on it, so backtests and paper accounts run at this size. |
| `[costs]` | `us_equities`, `crypto_spot` | Whose fee schedule is charged (`alpaca` or `ibkr_fixed`; `binance_us` or `binance`). |
| `[research]` | `horizon` | `intraday`, `daily` or `any`. |
| `[research]` | `testable_only` | Offer only markets where the whole chain works today, checked by a live probe. |
| `[research]` | `max_cost_to_move` | Close a universe when one round trip costs more than this share of a typical bar's move (0.5). 0 switches it off. |
| `[research]` | `max_cost_per_year` | The cost limit in the behaviour check (0.25). |
| `[research]` | `free_models`, `ideas_per_run`, `max_ideas_per_day` | What the scheduled run uses and how much it does. Put only models that cost nothing per call in `free_models`. |
| `[forward]` | `schedule_minutes`, `min_marks` | How often forward tests step (15) and how many marks they need (20). |

## The scheduler

`python -m mqlab schedule install` sets up two recurring jobs. `schedule status` shows them and `schedule remove`
deletes them.

| Job | Runs | What |
| --- | --- | --- |
| `mqlab-paper` | Every 15 minutes (`--every MINUTES` or `[forward] schedule_minutes`) | `paper`, `monitor` and `record`. |
| `mqlab-research` | Every hour | `daily`: a few ideas on the `free_models`, up to `max_ideas_per_day` per UTC day. Needs Docker and a model. |

**Windows.** The jobs are Task Scheduler tasks, run as you, only while you are logged on. They run on battery and are
created with "start when available", so a run missed while the machine slept is made up on wake. Nothing wakes the
machine. A run still going after 12 minutes (paper) or 180 minutes (research) is stopped. Launchers and logs are in
`data/schedule/`. If another copy of the lab on the same machine owns the tasks, `install` and `remove` refuse unless
you pass `--force`.

**macOS and Linux.** `install` installs nothing. It prints two crontab lines for you to add with `crontab -e`. Only the
printed output was tested, on Linux. Cron itself was not exercised and macOS is untested. Cron on macOS cannot read
the Documents, Desktop or iCloud folders without Full Disk Access, so keep the clone elsewhere.

Free hosted models are often overloaded, so unattended research runs sometimes produce nothing. The next hour tries again.

## Optional extras

**An off-machine copy of the ledger (Turso).** Put a free [Turso](https://turso.tech) database's address and a token
for that one database in `.env` (`TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`). Then `python -m mqlab sync` copies the ledger
there, sending only rows that changed. The scheduled research run does the same when it ends. The local file stays the
original. `sync --status` compares row counts and sends nothing.

**WRDS and CRSP (university subscriptions).** CRSP is licensed data. It is written only under `data/`, which is
git-ignored, and it must never be published, uploaded or shared. Nothing scheduled connects to WRDS, because each
connection can ask for a two-factor approval.

```bash
python -m pip install -e ".[wrds]"
python -m mqlab wrds login                  # yourself, in your own terminal; you approve a prompt on your phone
python -m mqlab wrds check                  # what the account can read
python -m mqlab crsp pull --yes-connect     # one connection; downloads the raw files
python -m mqlab crsp build --all            # builds crsp/sp500_1995 and crsp/sp500_pit
```

`crsp/sp500_1995` is the index as it stood on 1995-12-31 (the default snapshot), held fixed. It is for replication
only: `python -m mqlab replicate ID --universe crsp/sp500_1995`. `crsp/sp500_pit` follows the index itself and is open to
research and forward tests. More in [DATA.md](DATA.md#licensed-data).

**NautilusTrader replay.** `python -m pip install -e ".[dev,nautilus]"`. Without it, promotion skips the event-engine
replay and says so.

## Library use

```python
from mqlab import Lab

lab = Lab()
bars = lab.history("yahoo:SPY", start="2015-01-01", end="2025-01-01")
res = lab.backtest("ts_momentum", ["yahoo:SPY"], start="2015-01-01", end="2025-01-01", params={"lookback": 60})
res.metrics, res.costs
```

## Repository layout

| Path | What |
| --- | --- |
| `src/mqlab/api.py`, `cli.py` | `Lab`, the Python entry point, and the `python -m mqlab` commands. |
| `src/mqlab/adapters/` | One module per data source or venue. |
| `src/mqlab/sources/` | Point-in-time data that is not prices: SEC EDGAR, CFTC, FINRA, macro release dates, market context, CRSP cache. |
| `src/mqlab/engines/` | Backtest engines: bar-level, NautilusTrader bridge, event settlement, spreads. |
| `src/mqlab/experiments/` | The ledger, proposers and their prompts, the judge (`workflow.py`), the code sandbox. |
| `src/mqlab/pipeline.py`, `paper.py`, `portfolio.py`, `schedule.py` | The pipeline stages, the simulated broker, sizing and risk rules, the recurring jobs. |
| `lab.toml`, `experiments/ledger.jsonl` | The settings; the published ledger, failures included. |
| `integrations/` | The Docker image for generated code; the RD-Agent bridge. |
| `registry/`, `docs/` | Which markets work, from real requests (`COVERAGE.md`); the dated research log (`REPORT.md`). |
| `tests/`, `examples/`, `research/` | Tests, one example per adapter except `crsp`, notes on data sources. |
| `data/` | Fetched data and your local ledger (`experiments.sqlite`). Git-ignored. |

Offline tests: `MQLAB_OFFLINE=1 python -m pytest -m "not live"`. In PowerShell:
`$env:MQLAB_OFFLINE = "1"; python -m pytest -m "not live"`. See [CONTRIBUTING.md](../CONTRIBUTING.md).

## Troubleshooting

Errors print one line naming the cause and the fix. Set `MQLAB_DEBUG=1` to see the traceback.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `python` not found on macOS or Linux; `python3 -m venv` fails on Ubuntu | The command is `python3`; Ubuntu lacks `python3-venv` | Use `python3`. On Ubuntu, `sudo apt install python3-venv`. |
| On macOS `python3 --version` prints 3.9, or `pip install` says the Python is too old | The built-in Python is older than 3.11 | Install 3.11+ from python.org or `brew install python@3.12`, delete `.venv`, then run `python3.12 -m venv .venv` and activate it. |
| PowerShell says running scripts is disabled when you activate `.venv` | The default execution policy blocks the activation script | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again, or use cmd.exe (`.venv\Scripts\activate`). `python -c "import sys; print(sys.prefix)"` should print the `.venv` folder. |
| `pip install` runs for minutes, or fails | Python 3.10 or older | Run `python --version`. Install 3.11 or newer and make a new `.venv`. |
| `pip install` fails on Windows | Clone path over 260 characters | Clone to a short path such as `C:\src\multimarket-quant-lab`, or enable Windows long paths. |
| `doctor` says it is not running from a clone | A plain `pip install .` was used | Clone the repository and run `python -m pip install -e ".[dev]"` in it. |
| `doctor` or `quickstart` cannot reach the network | No connection, proxy or firewall; or `MQLAB_OFFLINE=1` is set | Check the connection, `HTTPS_PROXY` and any firewall. Unset `MQLAB_OFFLINE`. `doctor --offline` skips the check. |
| A source reports `blocked` and names a variable | Its key is not set | Copy `.env.example` to `.env` and fill in that variable. See [DATA.md](DATA.md#what-needs-a-key). |
| `submit` or `ideate --proposer code` refuses in one line | Docker is not installed or not running | Start Docker Desktop (or the Docker service). Nothing is recorded. |
| `ideate --proposer spec` or `daily` says no model | No model is configured | Set `MQLAB_LLM` and, if needed, its key. Test with `python -m mqlab llm`. |
| `universes`, `run` or `ideate` is slow the first time; `costs` takes minutes | They probe or measure every market live | Wait 10 to 12 minutes (about 125 MB). The answer is kept for 12 hours. |
| A market you expect is missing | A key is missing, or `lab.toml` closes it (`[access]`, `max_cost_to_move`, `testable_only`) | Run `python -m mqlab universes`: it gives the reason for each market. |
| `tcg_cards` fails on Linux | It reads archives with `7z` or `bsdtar` | Install one of them. |
| `--proposer rdagent` fails | It needs WSL2 or Linux and its own setup | `python -m mqlab rdagent setup`, then `rdagent health`. |
| `schedule install` refuses on Windows | The tasks belong to another copy of the lab on this machine | Remove them from that copy, or pass `--force` to point them here. On macOS and Linux nothing is installed by design: add the printed lines with `crontab -e`. |
| `experiments/ledger.jsonl` shows as modified, or new files appear in `experiments/generated/` | `run`, `test` or `submit` rewrote the ledger file from your local ledger and archived the code they judged | `git checkout experiments/ledger.jsonl`. Do not commit either in a pull request. |
| `submit` says the title has already been used | A title can be used once per ledger | Change `title` in `IDEA` for every new idea. |
