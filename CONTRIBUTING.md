# Contributing

Thank you for helping. This is a research lab: it backtests and paper-trades, and it must never place a real order.

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

Python 3.11 or newer, from a clone of the repository:

```
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS / Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m mqlab doctor
```

On Ubuntu, `python3 -m venv` needs `sudo apt install python3-venv` first. On Windows, keep the clone in a short path
(for example `C:\src\multimarket-quant-lab`); paths over 260 characters break the install unless long paths are enabled.

## Tests

The offline suite needs no key, no network, no model and no Docker:

```
# macOS / Linux
MQLAB_OFFLINE=1 python -m pytest -m "not live"
# Windows PowerShell
$env:MQLAB_OFFLINE = "1"; python -m pytest -m "not live"
```

Every change comes with offline tests; CI runs them on Linux, Windows and macOS. Tests marked `live` fetch real data
and are what backs an adapter's status in the registry; run them for the adapter you touch.

## Adding a market

One module per data source in `src/mqlab/adapters/`, an example in `examples/<id>.py` and a test in
`tests/test_adapter_<id>.py`. `docs/ADDING_AN_ADAPTER.md` has the contract and the checklist.

## Rules

- **No secrets.** Keys live in `.env`, which is git-ignored. Never put a key, token, password or personal email in
  code, tests, examples, issues or logs. `.env.example` lists variable names with empty values only.
- **No licensed data.** Nothing fetched goes into the repository: data stays under `data/` (git-ignored). Licensed data
  (CRSP from WRDS) and its identifiers must never be committed, printed in an issue, or sent to a hosted model.
- **No order placement.** No code may send an order to a broker or exchange, and no adapter may hold a live-trading key.
  `src/mqlab/safety.py` states this; a change that weakens it will not be merged.
- **Generated code stays in the sandbox.** Signal code written by a model or submitted by a person runs only in the
  no-network Docker container (`integrations/sandbox/`). Do not add a path that runs it anywhere else.
- **Personal data.** `tests/test_release_hygiene.py` fails on emails, user paths, key-shaped strings and licensed
  identifiers in publishable files. To also check for your own name or other terms, list them one per line in
  `.hygiene-terms` (git-ignored) or in the `MQLAB_HYGIENE_TERMS` environment variable.
- **Your ledger stays yours.** `run`, `test` and `submit` rewrite `experiments/ledger.jsonl` from your local ledger
  and archive the code they judged in `experiments/generated/`. Do not include either in a pull request
  (`git checkout experiments/ledger.jsonl` restores the published ledger).

## Reporting a problem

Open an issue with the output of `python -m mqlab doctor` (it shows key names, never values, and writes your home
folder as `~`), the command you ran, and what it printed.
