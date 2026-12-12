"""The RD-Agent bridge. Offline tests cover the parts that are pure functions; the live test talks to the real
install (WSL distro, Docker, the configured LLM endpoint) and is skipped when that install is not present."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from mqlab import rdagent

CFG = {"distro": "X", "chat_model": "vendor/chat", "embedding_model": "vendor/embed", "api_base": "https://example.invalid/v1", "api_key": "nvapi-abcDEF123_-"}


def test_env_text_routes_models_through_the_openai_compatible_backend():
    env = dict(line.split("=", 1) for line in rdagent.env_text(CFG).splitlines())
    assert env["BACKEND"] == "mqlab_rdagent.backend.NvidiaNimBackend"
    assert env["CHAT_MODEL"] == "openai/vendor/chat" and env["EMBEDDING_MODEL"] == "openai/vendor/embed"
    assert env["OPENAI_API_BASE"] == "https://example.invalid/v1" and env["OPENAI_API_KEY"] == CFG["api_key"]
    assert not any(k.startswith(("QLIB_", "MODEL_CoSTEER")) for k in env)      # only the lab scenario is configured


def test_env_text_refuses_to_write_a_config_without_a_key():
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        rdagent.env_text({**CFG, "api_key": ""})


def test_keys_are_masked_in_anything_read_back_from_the_linux_side():
    assert rdagent._SECRET.sub("***", "OPENAI_API_KEY=nvapi-abcDEF123_-xyz rest") == "OPENAI_API_KEY=*** rest"
    assert rdagent._SECRET.sub("***", "no secret here, task-1 sk-short") == "no secret here, task-1 sk-short"


@pytest.mark.skipif(os.name != "nt", reason="path translation only applies on Windows")
def test_linux_path_translates_a_windows_path_with_spaces():
    assert rdagent.linux_path(Path(r"C:\Users\Some One\repo\integrations")) == "/mnt/c/Users/Some One/repo/integrations"


def test_backend_and_setup_script_ship_with_the_repo():
    here = rdagent.REPO_ROOT / "integrations" / "rdagent"
    assert (here / "mqlab_rdagent" / "backend.py").is_file()
    script = (here / "setup.sh").read_bytes()
    assert b"\r\n" not in script, "setup.sh must keep LF line endings or bash on Linux cannot run it"


def _installed() -> bool:
    if os.environ.get("MQLAB_OFFLINE") == "1" or not rdagent.settings()["api_key"]:
        return False
    if os.name == "nt" and not shutil.which("wsl.exe"):
        return False
    try:
        return rdagent.sh(f"test -x {rdagent.ROOT}/miniforge/envs/rdagent/bin/rdagent && "
                          "docker info >/dev/null 2>&1", timeout=60).returncode == 0
    except Exception:
        return False


@pytest.mark.live
@pytest.mark.skipif(not _installed(), reason="live RD-Agent health needs WSL/Linux, Docker and an LLM key")
def test_live_health_chat_embedding_and_docker():
    result = rdagent.health()
    assert result["chat"], result
    assert result["embedding"] and result["embedding_dim"] > 0, result
    assert result["docker"], result
