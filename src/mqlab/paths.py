"""Where things live. Fetched data is never committed; override the location with MQLAB_DATA_DIR."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    p = Path(os.environ.get("MQLAB_DATA_DIR") or REPO_ROOT / "data")
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = data_dir() / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


REGISTRY_DIR = REPO_ROOT / "registry"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
#: Where the signal code of every generated idea is archived under its hash (`generated.archive`).
GENERATED_DIR = EXPERIMENTS_DIR / "generated"


def generated_code_file(code_path: str | os.PathLike | None) -> Path:
    """The archived signal file a ledger row names (`experiments/generated/<sha256>.py`), resolved. ValueError when
    the path resolves anywhere outside that folder (`..`, an absolute path, a link out of it): a path read from the
    ledger is data, and is never trusted to choose which file on this machine is read."""
    if not code_path:
        raise ValueError("the ledger names no signal code file")
    folder = os.path.normcase(str(GENERATED_DIR.resolve()))
    target = (REPO_ROOT / str(code_path)).resolve()
    if not os.path.normcase(str(target)).startswith(folder + os.sep):
        raise ValueError(f"the ledger names signal code outside experiments/generated/ ({str(code_path)[:120]!r}); it is not read")
    return target


def load_env() -> None:
    """Load KEY=VALUE lines from the repo's .env into os.environ (existing variables win). No dependency needed."""
    env = REPO_ROOT / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
