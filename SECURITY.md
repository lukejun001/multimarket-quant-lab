# Security

This is a research lab. It backtests ideas, judges them, and runs survivors in a simulated ("paper") account. It is
not trading software, and it is offered without warranty (see `LICENSE`).

## Money

- Nothing here places a real order, moves funds or signs a transaction. `src/mqlab/safety.py` holds
  `LIVE_TRADING_ENABLED = False` and a list of forbidden method names (`submit_order`, `place_order`,
  `create_order`, `cancel_order`, `withdraw`, `transfer`, ...).
- `tests/test_core_framework.py::test_live_trading_is_disabled_and_no_adapter_can_place_orders` fails if the
  flag changes or if any adapter exposes one of those methods. It checks method names only, so it is a guard, not a proof.
  Read an adapter before you add credentials to it.
- The simulated broker (`src/mqlab/paper.py`) fills against public quotes in memory.
- Adapters read public or key-gated data. The Alpaca adapter talks to the market-data host only, never the trading API.
  The few non-GET requests (Hyperliquid `/info`, Polymarket price history, EVE name lookup, US Treasury search form,
  your own Turso mirror, LLM chat endpoints) are queries or backups, not orders.
- Never put a trading-enabled or withdrawal-enabled key in `.env`. The lab does not need one.

## Keys

- Every key is optional. An adapter with a missing key reports "blocked: missing credential" and the rest still run.
- Keys live in `.env` at the repo root (git-ignored; copy `.env.example`). Adapters send keys in request headers, not in
  URLs. The Turso token goes in an `Authorization` header and is scrubbed from error messages.
- WRDS has no key in `.env`. `python -m mqlab wrds login` writes the password to your PostgreSQL password file
  (`pgpass.conf` on Windows, `~/.pgpass` elsewhere) and nowhere else.
- `SEC_CONTACT_EMAIL`, if you set it, is your own address. It is sent to `sec.gov` in the User-Agent header and nowhere else.
- The `opencode` and `claude` command-line tools, if you use them as a model, are started without the lab's data and
  mirror keys in their environment (`child_env` in `src/mqlab/llm.py`). They still run as you and are not sandboxed: the
  Claude CLI is run with its tools off, but OpenCode may use whatever tools its own configuration allows, so it could
  read `.env` by its path. Use them only if you trust them. HTTP model sources receive only the prompt.

## Model-written code

- Model-written signal code runs only inside a Docker container started by `src/mqlab/experiments/generated.py`.
  There is no fallback: if Docker is missing or fails, the run raises `SandboxError` and nothing executes.
- The flags are: `--network none`, `--read-only`, `--user 65534:65534`, `--cap-drop ALL`,
  `--security-opt no-new-privileges`, `--memory` and `--memory-swap` (512m to 4g), `--cpus 1`, `--pids-limit 48`,
  `--pull never`, `--log-driver none`, `--tmpfs /tmp:rw,noexec,nosuid,nodev`, one read-only bind mount of a temporary
  folder, and proxy variables blanked. Only prices and features go in; only a validated weight matrix comes out.
  Building the image (`integrations/sandbox/Dockerfile`) is the one step that uses the network; the container never does.
- `python -m mqlab submit FILE.json` takes your idea and its code from the file and sends the code through the same container.
- `python -m mqlab app` writes one static HTML file under `data/app/` and opens it. There is no server. Text from models is
  inserted with `textContent`, and the embedded data has `<` escaped.

## Licensed data

CRSP and other WRDS data are licensed for academic use and must not be published, uploaded or shared. The lab writes
them only under `data/` (git-ignored); `fetch_to_parquet` refuses any other destination. The published ledger
(`experiments/ledger.jsonl`) replaces CRSP identifiers with counts. Do not commit anything from `data/`. Delete local copies
when your access ends. Other sources have their own terms: see `THIRD_PARTY_NOTICES.md`.

## Scheduled tasks (Windows)

`python -m mqlab schedule install` registers two Task Scheduler tasks, `mqlab-paper` and `mqlab-research`, as the
current user, only while logged on, without elevation. The research task calls models and Docker every hour. Remove them with
`python -m mqlab schedule remove`.

## Reporting a vulnerability

Use the repository's Security tab, "Report a vulnerability" (a private GitHub advisory). Please do not open a public
issue for a security problem. Do not attach keys or licensed data to a report.
