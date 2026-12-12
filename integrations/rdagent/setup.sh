#!/usr/bin/env bash
# Install RD-Agent and this lab inside a Linux (WSL2) distro. Idempotent. Run through `python -m mqlab rdagent setup`.
#   $1 = this directory as seen from Linux (e.g. /mnt/c/Users/me/multimarket-quant-lab/integrations/rdagent)
#   $2 = RD-Agent version to pin
set -euo pipefail
HERE="$1"; VERSION="${2:-1.0.0}"
export PATH="$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
ROOT=/opt/rdagent

docker version --format 'docker server {{.Server.Version}}' \
  || { echo "Docker is not reachable from this distro: start Docker Desktop and enable its WSL integration for this distro"; exit 3; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
mkdir -p "$ROOT/mqlab_work"
# RD-Agent expects to live in a conda env (its tooling shells out to `conda run -n $CONDA_DEFAULT_ENV`).
CONDA="$ROOT/miniforge"
if [ ! -x "$CONDA/bin/conda" ]; then
  curl -LsSf -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA" >/dev/null && rm -f /tmp/miniforge.sh
fi
[ -d "$CONDA/envs/rdagent" ] || "$CONDA/bin/conda" create -y -q -n rdagent python=3.11 >/dev/null
PY="$CONDA/envs/rdagent/bin/python"
# pandas is held below 3: pandas 3 removed internals that pandarallel (an RD-Agent dependency) imports.
uv pip install --quiet --python "$PY" "rdagent==$VERSION" "pandas<3"
# Make the lab's RD-Agent scenario importable without copying it out of the repository, and install the lab itself.
SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
printf '%s\n' "$HERE" > "$SITE/mqlab_rdagent.pth"
uv pip install --quiet --python "$PY" --editable "$HERE/../..[dev]" "pandas<3"
"$PY" -W ignore -c "import mqlab, rdagent, mqlab_rdagent.backend, importlib.metadata as m; print('rdagent', m.version('rdagent'), '+ mqlab and backend importable')"
