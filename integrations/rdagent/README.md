# Microsoft RD-Agent in mqlab

The custom scenario uses RD-Agent 1.0.0's RDLoop in WSL2 or Linux. It proposes a trading hypothesis, generates one Python signal, and uses mqlab's historical data, execution models and shared judge. Every verdict goes into RD-Agent's session trace and the lab's SQLite experiment database. The integration is for research, backtests and paper trading.

## Setup and commands

Start Docker Desktop with WSL integration enabled for `Ubuntu-24.04`. Put `NVIDIA_API_KEY` in the repo's ignored `.env`. The default chat model is `nvidia/nemotron-3-ultra-550b-a55b` and the embedding model is `nvidia/nemotron-3.5-embed-1b`. The bridge also reads `RDAGENT_WSL_DISTRO`, `RDAGENT_CHAT_MODEL`, `RDAGENT_EMBEDDING_MODEL` and `RDAGENT_API_BASE` if set.

```powershell
$env:PYTHONPATH = "src"
.venv/Scripts/python -m mqlab rdagent setup
.venv/Scripts/python -m mqlab rdagent health
.venv/Scripts/python -m mqlab ideate --proposer rdagent --n 2 --universe binance_spot/btc_eth
.venv/Scripts/python -m mqlab run --proposer rdagent --n 2      # or the whole pipeline: ideate, test, promote, paper, status
# In another terminal
.venv/Scripts/python -m mqlab rdagent status
```

`setup` installs the pinned RD-Agent environment under `/opt/rdagent/miniforge` and installs this repo in it in editable mode. Generated code runs in the lab's own small image, `mqlab-sandbox:1` (`integrations/sandbox/Dockerfile`), which is built on first use.

RD-Agent is one of the pipeline's two code-writing proposers. The other, `--proposer code`, is the lab's own loop: it needs no WSL and works with any LLM source (`--llm`), including every OpenCode model. Both are given the same prompts and held to the same contract (`src/mqlab/experiments/proposers.py`); RD-Agent adds its own trace, session log and viewer, and talks to OpenAI-compatible endpoints only. Because its loop needs each verdict to pick its next idea, `ideate --proposer rdagent` tests as it proposes, through the same judge the `test` stage uses; `test ID --retest` can judge an idea again later from its archived code. The command blocks until the session finishes. `--universe` is optional and restricts proposals to one key from `mqlab.experiments.workflow.available_universes()`; the agent may choose a subset within it. The session keeps its PID, exit code, logs and trace under `/opt/rdagent/mqlab_work`. Only this lab scenario is wired in: RD-Agent's stock Qlib scenarios were run once as a proof of concept (see the lab report) and are not part of the command line.

Open the lab traces with the upstream viewer from WSL as root.

```bash
cd /opt/rdagent/mqlab_work
/opt/rdagent/miniforge/envs/rdagent/bin/rdagent ui --log-dir /opt/rdagent/mqlab_work/log
```

Raw RD-Agent logs and session checkpoints contain research prompts and generated code.

## How a trial runs

1. The proposer receives the available universes, feedback in this session and the full prior ledger, including negative results. The coder writes `signal.py` into the RD-Agent workspace and can revise it twice using evaluator errors.
2. The generated file declares a `PARAM_GRID` of up to eight combinations and a `signal(prices, volumes, funding, params)` function. It returns a numeric DataFrame of target weight fractions with the exact input labels. NaN leaves a position held. Gross targets are capped at 1x, with existing held positions consuming part of that budget.
3. A non-root Docker container with no network, a read-only root filesystem, dropped capabilities, 512 MiB of memory, one CPU and a 45-second timeout evaluates each history slice. The host sends only signal code and the selected data via a read-only stage and accepts bounded JSON back. The host compares raw output against fresh runs on multiple history prefixes and records look-ahead and other contract violations.
4. The lab backtests validated weights with the vector engine, venue costs, multipliers, volume participation caps, funding and the one-bar execution lag. The shared judge runs a buy-and-hold benchmark, selects parameters on the first 70%, evaluates the last 30% and discounts for all attempted candidate trials sharing an instrument. Only a `promising` verdict sets a positive RD-Agent decision.
5. Windows and WSL share the repository's `data/` cache and `data/experiments.sqlite`. Each attempt's code is archived under its SHA-256 in `experiments/generated/`. The corresponding trial metadata and verdict are exported to `experiments/ledger.jsonl`. Review archived signal source as untrusted Python.

## Limits

The prefix check samples several cut points. Leakage conditional on untested histories and biases already present in source data can still affect results. Executed positions can drift above the target limit as prices move or when liquidity prevents a requested rebalance. Repeated research on the same test segment can also overfit it. The execution assumptions in the lab report apply to this loop.

LLM response times depend on provider load and shared rate limits. The proposer sends the full ledger each round, so prompt size grows with the number of verdicts.
