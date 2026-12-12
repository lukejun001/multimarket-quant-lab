"""Bridge to Microsoft RD-Agent (https://github.com/microsoft/RD-Agent), used as the lab's code-writing proposer.

RD-Agent's loop framework proposes a hypothesis, writes signal code for it and learns from the verdict; the lab
supplies everything else (data, engine, costs, the judge, the experiment database) through the custom scenario in
`integrations/rdagent/mqlab_rdagent`. It is reached through the pipeline: `python -m mqlab ideate --proposer rdagent`.

RD-Agent supports Linux only, so on Windows it lives in a WSL2 distro (`/opt/rdagent`: Miniforge with a Python 3.11
conda env named `rdagent`, plus a working directory) and this module drives it through `wsl.exe`. On Linux the same
commands run directly.

    python -m mqlab rdagent setup      install/upgrade RD-Agent and this repo in the distro, write its .env
    python -m mqlab rdagent health     chat model, embedding model, Docker
    python -m mqlab rdagent status     is a session running, and the tail of its log

Only this lab scenario is supported. RD-Agent's stock Qlib scenarios (China A-shares, its own backtester) were run
once as a proof that the upstream loop works here (see docs/REPORT.md) and are deliberately not wired in: their
results would bypass the lab's data, costs and judge.

Configuration (repo `.env`, all optional except the key):
    NVIDIA_API_KEY          key for https://integrate.api.nvidia.com/v1 (free tier works)
    RDAGENT_CHAT_MODEL      default nvidia/nemotron-3-ultra-550b-a55b
    RDAGENT_EMBEDDING_MODEL default nvidia/nemotron-3.5-embed-1b
    RDAGENT_API_BASE        default https://integrate.api.nvidia.com/v1 (any OpenAI-compatible endpoint)
    RDAGENT_WSL_DISTRO      default Ubuntu-24.04
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath
from typing import Any
from uuid import uuid4

from mqlab.paths import REPO_ROOT, load_env

VERSION = "1.0.0"                       # the RD-Agent release this bridge was written and tested against
ROOT = "/opt/rdagent"                   # inside the Linux side
WORK = f"{ROOT}/mqlab_work"             # .env, session logs, RD-Agent traces
_SECRET = re.compile(r"nvapi-[A-Za-z0-9_\-]+|sk-[A-Za-z0-9_\-]{12,}")


def settings() -> dict[str, str]:
    load_env()
    return {"distro": os.environ.get("RDAGENT_WSL_DISTRO", "Ubuntu-24.04"),
            "chat_model": os.environ.get("RDAGENT_CHAT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            "embedding_model": os.environ.get("RDAGENT_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b"),
            "api_base": os.environ.get("RDAGENT_API_BASE", "https://integrate.api.nvidia.com/v1"),
            "api_key": os.environ.get("NVIDIA_API_KEY", "")}


def linux_path(path: Path) -> str:
    """A Windows path as WSL sees it (C:\\a\\b -> /mnt/c/a/b); a POSIX path unchanged."""
    if os.name != "nt":
        return str(path)
    p = PureWindowsPath(path.resolve())
    return f"/mnt/{p.drive[0].lower()}/" + "/".join(p.parts[1:])


def sh(script: str, *, timeout: float | None = 600.0) -> subprocess.CompletedProcess:
    """Run a bash script on the Linux side (as root in the WSL distro, or locally on Linux). Output has keys masked."""
    # The script travels on stdin, as bytes: wsl.exe re-parses command-line arguments through a second shell (quotes
    # and `$` would be interpreted twice), and a text-mode pipe on Windows would turn every newline into CRLF.
    prefix = ["wsl.exe", "-d", settings()["distro"], "-u", "root", "--"] if os.name == "nt" else []
    body = (f'export PATH="{ROOT}/miniforge/envs/rdagent/bin:{ROOT}/miniforge/bin:$HOME/.local/bin:$PATH" CONDA_DEFAULT_ENV=rdagent\n'
            + script + "\n")
    proc = subprocess.run([*prefix, "bash", "-s"], input=body.encode("utf-8"), capture_output=True, timeout=timeout)
    proc.stdout = _SECRET.sub("***", proc.stdout.decode("utf-8", "replace"))
    proc.stderr = _SECRET.sub("***", proc.stderr.decode("utf-8", "replace"))
    return proc


def env_text(cfg: dict[str, str] | None = None) -> str:
    """The .env RD-Agent reads. Models are addressed through LiteLLM's OpenAI-compatible route (`openai/<id>`)."""
    cfg = cfg or settings()
    if not cfg["api_key"]:
        raise RuntimeError("NVIDIA_API_KEY is not set (put it in the repo's .env)")
    lines = {"BACKEND": "mqlab_rdagent.backend.NvidiaNimBackend",
             "CHAT_MODEL": "openai/" + cfg["chat_model"],
             "EMBEDDING_MODEL": "openai/" + cfg["embedding_model"],
             "OPENAI_API_KEY": cfg["api_key"],
             "OPENAI_API_BASE": cfg["api_base"],
             "MAX_RETRY": "20", "RETRY_WAIT_SECONDS": "15"}       # the free tier rate-limits; wait rather than fail
    return "".join(f"{k}={v}\n" for k, v in lines.items())


def write_env() -> None:
    proc = sh(f"set -e\nmkdir -p {WORK}\numask 077\ntmp=$(mktemp {WORK}/.env.XXXXXX)\n"
              f"cat > \"$tmp\" <<'MQLAB_ENV_EOF'\n{env_text()}MQLAB_ENV_EOF\nmv \"$tmp\" {WORK}/.env")
    if proc.returncode:
        raise RuntimeError(f"could not write {WORK}/.env: {proc.stderr.strip()[:300]}")


def setup() -> dict[str, Any]:
    here = linux_path(REPO_ROOT / "integrations" / "rdagent")
    proc = sh(f"bash {shlex.quote(here + '/setup.sh')} {shlex.quote(here)} {VERSION}", timeout=1800.0)
    ok = proc.returncode == 0
    if ok:
        write_env()
    return {"ok": ok, "output": (proc.stdout + proc.stderr).strip().splitlines()[-8:]}


def health() -> dict[str, Any]:
    """Chat and Docker from RD-Agent's own health check; embeddings through the backend RD-Agent will really use.

    (RD-Agent's embedding test calls LiteLLM directly, skipping the configured BACKEND, so with NVIDIA's asymmetric
    embedding models it reports a failure that the research loop itself never hits.)"""
    write_env()
    out = sh(f"cd {WORK} && rdagent health_check 2>&1", timeout=600.0).stdout
    probe = ("from dotenv import load_dotenv\n"
             "load_dotenv('.env')\n"
             "from rdagent.oai.llm_utils import APIBackend\n"
             "v = APIBackend().create_embedding('Hello world!')\n"
             "print('MQLAB_EMBED_DIM', len(v))\n")
    emb = sh(f"cd {WORK} && python -W ignore - <<'MQLAB_PY_EOF' 2>&1\n{probe}MQLAB_PY_EOF", timeout=300.0).stdout
    dim = re.search(r"MQLAB_EMBED_DIM (\d+)", emb)
    checks = {"chat": "Chat test passed" in out, "embedding": bool(dim and int(dim.group(1)) > 0), "docker": "docker status is normal" in out}
    backend = sh(f"grep -m1 '^BACKEND=' {WORK}/.env | cut -d= -f2").stdout.strip()
    return {"ok": all(checks.values()), **checks, "embedding_dim": int(dim.group(1)) if dim else None, "backend": backend,
            "log": [ln for ln in out.splitlines() if re.search(r"Chat test|docker status|Port", ln)][-4:]
                   + ([] if dim else emb.strip().splitlines()[-4:])}


def research(loops: int = 1, universes: list[str] | None = None) -> dict[str, Any]:
    """Run RD-Agent loops on the lab (propose -> code -> lab verdict -> feedback), in the foreground so WSL stays alive
    until the session finishes. Each loop prints one `MQLAB_VERDICT {json}` line, returned in `output`."""
    if loops < 1:
        raise ValueError("loops must be positive")
    stamp = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
    log = f"{WORK}/runs/{stamp}.log"
    trace = f"{WORK}/log/{stamp}"
    write_env()
    proc = sh(f"""set -e
cd {WORK}
mkdir -p runs
exec 9>run.lock
flock -n 9 || {{ echo 'an RD-Agent session is already running' >&2; exit 1; }}
rm -f run.exit
ln -sfn {log} runs/latest.log
ln -sfn {trace} latest-trace
echo $$ > run.pid
export STEP_SEMAPHORE=1 SUBPROC_STEP=false LOG_TRACE_PATH={trace}
export MQLAB_RDAGENT_UNIVERSES={shlex.quote(','.join(universes or []))}
rc=0
python -m mqlab_rdagent --loops {int(loops)} > {log} 2>&1 < /dev/null || rc=$?
echo "$rc" > run.exit
grep '^MQLAB_' {log} || true
if [ "$rc" -ne 0 ]; then tail -n 12 {log} >&2; fi
exit "$rc" """, timeout=None)
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "log": log, "trace": trace,
            "loops": loops, "universes": universes, "output": proc.stdout.splitlines(),
            **({"error": proc.stderr.strip()} if proc.returncode else {})}


def status(tail: int = 25) -> dict[str, Any]:
    proc = sh(f"""p=$(cat {WORK}/run.pid 2>/dev/null)
rc=$(cat {WORK}/run.exit 2>/dev/null)
state=$(ps -p "$p" -o stat= 2>/dev/null)
if [ -z "$rc" ] && [ -n "$state" ] && [[ "$state" != Z* ]]; then echo RUNNING "$p"; else echo STOPPED; fi
echo "$(readlink -f {WORK}/runs/latest.log 2>/dev/null)"
echo "$rc"
tail -n {max(0, int(tail))} {WORK}/runs/latest.log 2>/dev/null""")
    lines = proc.stdout.splitlines()
    return {"running": bool(lines) and lines[0].startswith("RUNNING"), "log": (lines[1] or None) if len(lines) > 1 else None,
            "exit_code": int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else None, "tail": lines[3:]}


def main(action: str) -> int:
    try:
        result = {"setup": setup, "health": health, "status": status}[action]()
    except (RuntimeError, ValueError) as exc:
        result = {"ok": False, "error": str(exc)}
    print(json.dumps(result, indent=1, default=str))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
