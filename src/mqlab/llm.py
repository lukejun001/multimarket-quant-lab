"""One interface to any LLM source. Every proposer asks through `complete` / `complete_json`; which model answers is
a string, so it can be changed per command (`--llm`), per machine (`MQLAB_LLM` in `.env`) or in code.

    opencode:<provider>/<model>   the OpenCode CLI, with any model OpenCode can reach (`opencode models` lists them),
                                  e.g. opencode:opencode-go/deepseek-v4-pro, opencode:nvidia/..., opencode:opencode/gpt-5
    claude[:<model>]              the Claude Code CLI under its local login (`claude -p`, tools disabled)
    <host>:<model>                any OpenAI-compatible HTTP endpoint. Known hosts: nvidia, aihubmix, openrouter, openai,
                                  ollama. Any other name works once MQLAB_LLM_<NAME>_BASE_URL (and, if the endpoint
                                  wants one, MQLAB_LLM_<NAME>_API_KEY) is set.

A model is only ever asked for text; what comes back is parsed and validated by the caller, never executed here.
CLI sources are started in an empty scratch directory, with their input on stdin and an environment without the lab's
data and mirror keys (`child_env`), so the lab hands them nothing but the prompt. That limits what they are given, not
what they can reach: they run as this user, so they are not a sandbox. The claude CLI is run with its tools turned
off; the opencode CLI may use whatever tools its own configuration allows, and could read a file such as the lab's
.env by its full path. A model spec may hold only letters, digits and . _ : / @ + - (`parse`): on Windows these CLIs
are .cmd scripts that cmd.exe runs, and the spec reaches their command line. Add a source by registering a function in
`PROVIDERS`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable

import requests

from mqlab.paths import load_env

#: OpenAI-compatible hosts: name -> (base URL, environment variable holding the key, or "" for none)
HOSTS: dict[str, tuple[str, str]] = {
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "aihubmix": ("https://aihubmix.com/v1", "AIHUBMIX_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", ""),
}
DEFAULT_OPENCODE = "opencode:opencode-go/deepseek-v4-pro"
DEFAULT_NVIDIA = "nvidia:nvidia/nemotron-3-ultra-550b-a55b"


#: What a service says when it is momentarily full, as opposed to refusing: worth asking again after a pause.
BUSY = ("HTTP 502", "HTTP 503", "HTTP 504", "Overloaded", "overloaded")
RETRY_AFTER_S = (20.0, 60.0)


class LLMError(RuntimeError):
    """The source could not produce an answer (not installed, refused, timed out, or returned nothing usable)."""


def default_spec() -> str:
    """MQLAB_LLM if set; otherwise the first source that is actually present on this machine."""
    load_env()
    if os.environ.get("MQLAB_LLM"):
        return os.environ["MQLAB_LLM"]
    if shutil.which("opencode"):
        return DEFAULT_OPENCODE
    if shutil.which("claude"):
        return "claude"
    if os.environ.get("NVIDIA_API_KEY"):
        return DEFAULT_NVIDIA
    raise LLMError("no LLM source found: set MQLAB_LLM (see mqlab/llm.py), or install the OpenCode or Claude CLI")


#: The characters a model spec may hold. On Windows the CLI sources are .cmd scripts run through cmd.exe, which gives
#: & | < > ^ % " and spaces their own meaning, and the model name is part of that command line.
SPEC_CHARS = re.compile(r"[A-Za-z0-9._:/@+-]+")


def parse(spec: str | None) -> tuple[str, str]:
    """'opencode:opencode-go/x' -> ('opencode', 'opencode-go/x'); 'claude' -> ('claude', ''). LLMError for a spec with
    any character outside SPEC_CHARS (the spec itself is not repeated: it may come from MQLAB_LLM)."""
    text = (spec or default_spec()).strip()
    if not SPEC_CHARS.fullmatch(text):
        bad = sorted({c for c in text if not SPEC_CHARS.fullmatch(c)})
        raise LLMError("a model spec may contain only letters, digits and . _ : / @ + - (it is passed to a command line); this one also has "
                       + (", ".join(repr(c) for c in bad) if bad else "nothing at all"))
    provider, _, model = text.partition(":")
    return provider.lower(), model.strip()


#: Variables of the data and mirror sections of the lab's .env.example (and the reserved ones), by prefix or name. The
#: CLI sources are started without them: they need PATH, their own logins and the model keys, never the lab's data keys.
CHILD_ENV_DROPPED_PREFIXES = ("ALPACA_", "MASSIVE_", "TIINGO_", "EIA_", "FRED_", "TURSO_", "WRDS_", "PJM_", "ENTSOE_", "USDA_", "COINGECKO_",
                              "ALCHEMY_", "THE_ODDS_", "QUANTCONNECT_", "OANDA_", "DATABENTO_", "THEGRAPH_", "ETHERSCAN_")
CHILD_ENV_DROPPED = ("SEC_CONTACT_EMAIL",)


def child_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a CLI source is started with: this process's (or `environ`), less the lab's data and mirror keys."""
    env = dict(os.environ if environ is None else environ)
    return {k: v for k, v in env.items() if not (k.upper().startswith(CHILD_ENV_DROPPED_PREFIXES) or k.upper() in CHILD_ENV_DROPPED)}


def _scratch_dir() -> str:
    return tempfile.mkdtemp(prefix="mqlab-llm-")


def _run(command: list[str], prompt: str, timeout: float, cwd: str | None = None) -> subprocess.CompletedProcess:
    # CLI sources are shims that start further processes (cmd -> node -> the real binary). On a timeout the whole tree
    # has to go: killing only the shim leaves a grandchild holding the pipes, and the read would then block forever.
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=child_env(),
                                creationflags=flags, start_new_session=os.name != "nt")
    except OSError as exc:
        raise LLMError(f"could not start {command[0]}: {exc}") from exc
    try:
        out, err = proc.communicate(prompt.encode("utf-8"), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, 9)
        try:
            _, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            err = b""
        raise LLMError(f"{os.path.basename(command[0])} gave no answer within {timeout:g}s" + _logged_error(err)) from exc
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


def _logged_error(stderr: bytes) -> str:
    """The reason an agentic CLI wrote to its log (it reports API errors there and may then sit idle)."""
    for line in stderr.decode("utf-8", "replace").splitlines():
        if 'error.error="' in line:
            return ": " + line.split('error.error="', 1)[1].split('"', 1)[0][:300]
    return ""


def _opencode(model: str, prompt: str, system: str, timeout: float) -> str:
    if "/" not in model:                 # a wrong name is said whether or not the CLI is installed
        raise LLMError("an OpenCode model is written provider/model, e.g. opencode:opencode-go/deepseek-v4-pro (see `opencode models`)")
    exe = shutil.which("opencode")
    if not exe:
        raise LLMError("the opencode CLI is not on PATH")
    cwd = _scratch_dir()
    try:
        # The prompt goes on stdin: a long prompt does not fit on a Windows command line, and with stdin closed after
        # it `opencode run` exits when the answer is complete. Errors only reach the log stream, hence --print-logs.
        proc = _run([exe, "run", "-m", model, "--format", "json", "--print-logs", "--log-level", "ERROR"],
                    (system + "\n\n" if system else "") + prompt, timeout, cwd)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    texts: list[str] = []
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "step_start":
            texts = []                       # keep the final step's text: earlier steps are the model thinking aloud
        elif event.get("type") == "text":
            texts.append(str(event.get("part", {}).get("text") or ""))
    answer = "".join(texts).strip()
    if not answer:
        raise LLMError(f"opencode returned no text for {model}" + (_logged_error(proc.stderr) or f" (exit {proc.returncode})"))
    return answer


def _claude(model: str, prompt: str, system: str, timeout: float) -> str:
    exe = shutil.which("claude")
    if not exe:
        raise LLMError("the claude CLI is not on PATH")
    command = [exe, "-p", "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    if system:
        command += ["--system-prompt", system]
    if model:
        command += ["--model", model]
    proc = _run(command, prompt, timeout, _scratch_dir())
    try:
        envelope = json.loads(proc.stdout.decode("utf-8", "replace"))
    except ValueError as exc:
        raise LLMError(f"claude returned no JSON envelope (exit {proc.returncode})") from exc
    if proc.returncode != 0 or envelope.get("is_error"):
        raise LLMError(f"claude call failed (exit {proc.returncode}): {str(envelope.get('result'))[:300]}")
    return str(envelope.get("result") or "").strip()


def _openai_compatible(host: str, temperature: float = 0.7) -> Callable[[str, str, str, float], str]:
    def call(model: str, prompt: str, system: str, timeout: float) -> str:
        load_env()
        base, key_env = HOSTS.get(host, ("", ""))
        base = os.environ.get(f"MQLAB_LLM_{host.upper()}_BASE_URL", base)
        key = os.environ.get(f"MQLAB_LLM_{host.upper()}_API_KEY") or (os.environ.get(key_env, "") if key_env else "")
        if not base:
            raise LLMError(f"unknown LLM source '{host}': set MQLAB_LLM_{host.upper()}_BASE_URL to its OpenAI-compatible endpoint")
        if not model:
            raise LLMError(f"name a model, e.g. {host}:<model>")
        if key_env and not key:
            raise LLMError(f"{key_env} is not set")
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        try:
            resp = requests.post(base.rstrip("/") + "/chat/completions", timeout=timeout, json={"model": model, "messages": messages, "temperature": temperature},
                                 headers={"Authorization": f"Bearer {key}"} if key else {})
            if resp.status_code != 200:
                raise LLMError(f"{host} answered HTTP {resp.status_code}: {resp.text[:300]}")
            return str(resp.json()["choices"][0]["message"]["content"] or "").strip()
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"{host} call failed: {type(exc).__name__}: {exc}"[:400]) from exc
    return call


#: provider name -> function(model, prompt, system, timeout) -> text. Unknown names are treated as OpenAI-compatible hosts.
PROVIDERS: dict[str, Callable[[str, str, str, float], str]] = {"opencode": _opencode, "claude": _claude}


def complete(prompt: str, system: str = "", spec: str | None = None, timeout: float = 600.0, temperature: float | None = None) -> str:
    """Ask the chosen source one question; returns its text. Raises LLMError when no answer came back. `temperature`
    reaches sources called over HTTP (the command-line sources, OpenCode and Claude, choose their own)."""
    provider, model = parse(spec)
    call = PROVIDERS.get(provider, _openai_compatible(provider, 0.7 if temperature is None else temperature))
    for wait in (*RETRY_AFTER_S, None):
        try:
            answer = call(model, prompt, system, timeout)
            break
        except LLMError as exc:                     # a busy service is asked again; a refusal (allowance, billing, bad model) is not
            if wait is None or not any(mark in str(exc) for mark in BUSY):
                raise
            time.sleep(wait)
    if not answer:
        raise LLMError(f"{provider} returned an empty answer")
    return answer


def extract_json(text: str) -> Any:
    """The first JSON object or array in a model's answer (models wrap JSON in prose or code fences)."""
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch in "{[":
            try:
                return decoder.raw_decode(text[start:])[0]
            except ValueError:
                continue
    raise LLMError(f"the answer contained no JSON: {text[:200]!r}")


def complete_json(prompt: str, system: str = "", spec: str | None = None, timeout: float = 600.0) -> Any:
    return extract_json(complete(prompt, system, spec, timeout))


def describe(spec: str | None = None) -> dict[str, Any]:
    """What a spec resolves to, and one real round trip to prove it answers."""
    try:
        spec = spec or default_spec()
    except LLMError as exc:                 # nothing configured: said in one line, not a traceback
        return {"spec": None, "ok": False, "error": f"{exc}. A model is optional: it is needed only by the spec and code proposers and "
                                                     "`daily`; see .env.example"}
    try:
        provider, model = parse(spec)
    except LLMError as exc:                 # a spec that cannot be passed on safely: said, never run
        return {"spec": None, "ok": False, "error": str(exc)}
    out: dict[str, Any] = {"spec": spec, "provider": provider, "model": model}
    try:
        out.update(ok=True, answer=complete_json('Reply with exactly this JSON and nothing else: {"ok": true}', spec=spec, timeout=90.0))
    except LLMError as exc:
        out.update(ok=False, error=str(exc))
    return out
