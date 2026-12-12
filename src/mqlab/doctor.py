"""`python -m mqlab doctor`: is this machine ready, what is unlocked, and what to do next.

Read-only and free: it makes no model call, builds no Docker image, sends no key anywhere and prints key NAMES only,
never values. Paths are shown with the home folder as "~", so the output can be pasted into a bug report.

    python -m mqlab doctor            # text report; exit code 0 when the keyless path works here
    python -m mqlab doctor --json     # the same as JSON
    python -m mqlab doctor --offline  # skip the network check
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MIN_PYTHON = (3, 11)

#: Every variable `.env.example` lists, by tier. (name, tier, what it adds). Tiers: free_key (a free sign-up unlocks
#: research universes), optional (more data or inputs, no universe of its own), model, owner (mirror, WRDS),
#: reserved (read by no code yet: kept for adapters that are only declared in registry/declared.yaml).
KEYS: tuple[tuple[str, str, str], ...] = (
    ("ALPACA_API_KEY", "free_key", "Alpaca paper account (free, email only, no card): 7 US stock and ETF universes"),
    ("ALPACA_API_SECRET", "free_key", "the secret that goes with ALPACA_API_KEY"),
    ("TIINGO_API_KEY", "free_key", "Tiingo (free): 1 universe of 30+ years of daily bars"),
    ("SEC_CONTACT_EMAIL", "optional", "insider-transaction inputs from sec.gov (your contact email, sent to sec.gov only)"),
    ("MASSIVE_API_KEY", "optional", "Massive (formerly Polygon): minute bars, not used by research universes"),
    ("EIA_API_KEY", "optional", "EIA energy series, not used by research universes"),
    ("FRED_API_KEY", "optional", "not used: the fred adapter needs no key"),
    ("MQLAB_LLM", "model", "which model proposes ideas (spec and code proposers)"),
    ("NVIDIA_API_KEY", "model", "NVIDIA hosted models (free tier); also RD-Agent"),
    ("OPENROUTER_API_KEY", "model", "OpenRouter models"),
    ("OPENAI_API_KEY", "model", "OpenAI models"),
    ("AIHUBMIX_API_KEY", "model", "AIHubMix models"),
    ("TURSO_DATABASE_URL", "owner", "optional off-machine mirror of the ledger (python -m mqlab sync)"),
    ("TURSO_AUTH_TOKEN", "owner", "token for that one Turso database"),
    ("WRDS_USERNAME", "owner", "WRDS university account (licensed CRSP data)"),
    ("PJM_API_KEY", "reserved", ""), ("ENTSOE_API_TOKEN", "reserved", ""), ("USDA_MARS_API_KEY", "reserved", ""),
    ("COINGECKO_DEMO_API_KEY", "reserved", ""), ("ALCHEMY_API_KEY", "reserved", ""), ("THE_ODDS_API_KEY", "reserved", ""),
    ("QUANTCONNECT_USER_ID", "reserved", ""), ("QUANTCONNECT_API_TOKEN", "reserved", ""), ("OANDA_PRACTICE_TOKEN", "reserved", ""),
    ("OANDA_PRACTICE_ACCOUNT_ID", "reserved", ""), ("DATABENTO_API_KEY", "reserved", ""), ("THEGRAPH_API_KEY", "reserved", ""),
    ("ETHERSCAN_API_KEY", "reserved", ""),
)
#: Hosts the keyless path reads from (quickstart uses the first). Any HTTP answer counts as reachable.
NETWORK_HOSTS = ("https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=5d&interval=1d", "https://www.okx.com/api/v5/public/time")
#: Universes that exist only with licensed CRSP data from a WRDS university subscription.
INSTITUTIONAL = {"crsp/sp500_pit": "research and forward tests", "crsp/sp500_1995": "replication only"}


def _home(path: Any) -> str:
    """A path with the home folder written as "~" (no user name in a pasted report)."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if home and text.lower().startswith(home.lower()) else text


def _python() -> dict[str, Any]:
    ok = sys.version_info[:2] >= MIN_PYTHON
    out = {"ok": ok, "version": platform.python_version(), "os": f"{platform.system()} {platform.release()}", "machine": platform.machine()}
    if not ok:
        mac = ""
        if platform.system() == "Darwin":                # Apple's python3 is usually older than 3.11
            mac = (" On macOS the built-in python3 is often older: install a current Python from python.org, or run "
                   "`brew install python@3.12`, then make a new environment with `python3.12 -m venv .venv`.")
        out["fix"] = (f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is needed; install it and make a new virtual environment." + mac)
    return out


def _imports() -> dict[str, Any]:
    core, optional, missing = {}, {}, []
    for name in ("pandas", "numpy", "pyarrow", "requests", "yaml"):
        try:
            core[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception as exc:
            missing.append(f"{name} ({type(exc).__name__})")
    for name, extra in (("nautilus_trader", "nautilus"), ("psycopg2", "wrds"), ("pytest", "dev")):
        try:
            optional[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception:
            optional[name] = f"not installed (optional: pip install -e \".[{extra}]\")"
    out = {"ok": not missing, "core": core, "optional": optional}
    if missing:
        out.update(missing=missing, fix='install the package from the repository folder: python -m pip install -e ".[dev]"')
    return out


def _checkout() -> dict[str, Any]:
    from mqlab import paths
    root = paths.REPO_ROOT
    ok = (root / "lab.toml").is_file() and (root / "src" / "mqlab").is_dir()
    data = Path(os.environ.get("MQLAB_DATA_DIR") or root / "data")
    writable, why = True, ""
    try:
        data.mkdir(parents=True, exist_ok=True)
        probe = data / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        writable, why = False, f"{type(exc).__name__}: {exc}"[:200]
    from mqlab.experiments.db import describe_ledger, ledger_line
    ledger = data / "experiments.sqlite"
    state: dict[str, Any] = {"state": "empty", "ideas": 0, "judged": 0}
    if ledger.is_file():
        conn = None
        try:                                                     # read-only: the doctor never writes the ledger
            conn = sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            state = describe_ledger(conn)
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()
    out = {"ok": ok and writable, "repository": _home(root), "data_dir": _home(data), "data_dir_writable": writable,
           "ledger_ideas": state["ideas"], "ledger_judged": state["judged"], "ledger_state": state["state"], "ledger": ledger_line(state),
           "env_file": (root / ".env").is_file()}
    if not ok:
        out["fix"] = ("mqlab is not running from a clone of the repository (no lab.toml next to src/). Clone it and install it "
                      'editable from that folder: python -m pip install -e ".[dev]"')
    elif not writable:
        out["fix"] = f"cannot write to the data folder ({why}); set MQLAB_DATA_DIR to a folder you can write to"
    if os.name == "nt" and len(str(root)) > 100:
        out["warning"] = ("the repository path is long; Windows limits paths to 260 characters unless long paths are enabled, which "
                          "can break `pip install` (numpy) and the data cache. A short folder such as C:\\src\\mqlab avoids it")
    return out


def _network(offline: bool) -> dict[str, Any]:
    if offline or os.environ.get("MQLAB_OFFLINE") == "1":
        return {"ok": None, "checked": False, "note": "not checked (offline)"}
    import requests

    def probe(url: str) -> tuple[str, str]:
        host = url.split("/")[2]
        try:
            requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0 (compatible; mqlab-research/0.1)"})
            return host, ""
        except requests.RequestException as exc:
            return host, type(exc).__name__
    with ThreadPoolExecutor(max_workers=len(NETWORK_HOSTS)) as pool:
        results = dict(pool.map(probe, NETWORK_HOSTS))
    failed = {h: e for h, e in results.items() if e}
    out: dict[str, Any] = {"ok": not failed, "checked": True, "reachable": sorted(h for h, e in results.items() if not e)}
    if failed:
        out["unreachable"] = failed
        out["fix"] = ("no connection to the public data sources: " + ", ".join(f"{h} ({e})" for h, e in failed.items())
                      + ". Check the internet connection, a proxy (HTTPS_PROXY) or a firewall")
    return out


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _docker() -> dict[str, Any]:
    from mqlab.experiments.generated import IMAGE
    exe = shutil.which("docker")
    if not exe:
        return {"installed": False, "running": False, "needed_for": "the code proposer and `submit` (your code runs in a no-network container)",
                "fix": "install Docker Desktop (Windows, macOS) or Docker Engine (Linux), then start it"}
    info = _run(["docker", "info", "--format", "{{.ServerVersion}}"], 20)
    running = bool(info and info.returncode == 0 and info.stdout.strip())
    out: dict[str, Any] = {"installed": True, "running": running}
    if not running:
        out["fix"] = "Docker is installed but not running: start Docker Desktop (or the docker service) and run this again"
        return out
    image = _run(["docker", "image", "inspect", IMAGE], 20)
    out["sandbox_image"] = "built" if image and image.returncode == 0 else f"not built yet: {IMAGE} is built on first use (about a minute, needs the network)"
    return out


def _model() -> dict[str, Any]:
    from mqlab import llm
    from mqlab.paths import load_env
    load_env()
    clis = {name: bool(shutil.which(name)) for name in ("opencode", "claude")}
    keys = sorted(k for k in ("NVIDIA_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "AIHUBMIX_API_KEY") if os.environ.get(k))
    try:
        default = llm.default_spec()
    except llm.LLMError:
        default = None
    if os.environ.get("MQLAB_LLM"):          # a setting from .env or the environment: named, never echoed
        would_use, set_by = "the model named in MQLAB_LLM", "MQLAB_LLM is set"
    else:
        would_use, set_by = default, ("found on this machine; a model is called only by commands that need one" if default else None)
    out = {"configured": default is not None, "would_use": would_use, "set_by": set_by, "clis_on_path": [k for k, v in clis.items() if v], "model_keys_set": keys,
           "needed_for": "the spec and code proposers, `daily`, and the optional novelty check of `submit`"}
    if default is None:
        out["fix"] = ("no model is configured (optional). Set MQLAB_LLM in .env, e.g. openrouter:<model> with OPENROUTER_API_KEY, "
                      "nvidia:<model> with NVIDIA_API_KEY, or ollama:<model> for a local model; `python -m mqlab llm` tests it")
    return out


def _keys() -> dict[str, Any]:
    from mqlab.paths import load_env
    load_env()
    tiers: dict[str, dict[str, list[str]]] = {}
    for name, tier, _ in KEYS:
        tiers.setdefault(tier, {"set": [], "not_set": []})["set" if os.environ.get(name) else "not_set"].append(name)
    return tiers


def _universes() -> dict[str, Any]:
    """Which research universes this machine can use, grouped by what they need. No network: availability is whether
    the adapter's keys are present; whether a universe is open today is the live probe of `python -m mqlab universes`."""
    from mqlab import adapters, settings
    from mqlab.experiments import workflow
    works, closed, by_key, elsewhere = [], [], {}, {}
    for adapter_id in adapters.adapter_ids():
        a = adapters.get(adapter_id)
        if not any(k.value == "bars" for k in a.kinds) or getattr(a, "backtest_only", False) is True or adapter_id == "crsp":
            continue
        names = [f"{adapter_id}/{n}" for n, u in (a.research_universes or {}).items() if u.get("interval", "1d") in a.intervals]
        if not names:
            continue
        ok, why = a.available()
        if ok:
            for key in names:
                u = a.research_universes[key.split("/", 1)[1]]
                members = list(u.get("instruments") or [f"{adapter_id}:{s}" for s in u.get("symbols", [])])
                (closed if settings.closed_to_owner(members) else works).append(key)
        elif a.env_keys and any(not os.environ.get(k) for k in a.env_keys):
            by_key.setdefault(" + ".join(a.env_keys), []).extend(names)
        else:                                               # keyless, but something this machine lacks (a program, a cache)
            elsewhere.update({key: str(why)[:160] for key in names})
    for name, u in workflow.CROSS_UNIVERSES.items():
        members = {i.split(":", 1)[0] for i in u["instruments"]}
        if all(adapters.get(m).available()[0] for m in members):
            (closed if settings.closed_to_owner(u["instruments"]) else works).append(f"cross/{name}")
        else:
            needed = sorted({k for m in members for k in adapters.get(m).env_keys if not os.environ.get(k)})
            if needed:
                by_key.setdefault(" + ".join(needed), []).append(f"cross/{name}")
            else:
                elsewhere[f"cross/{name}"] = "; ".join(str(adapters.get(m).available()[1]) for m in sorted(members) if not adapters.get(m).available()[0])[:160]
    crsp_ready = False
    try:
        crsp_ready = adapters.get("crsp").available()[0]
    except Exception:
        pass
    if crsp_ready:
        works.append("crsp (licensed CRSP cache present)")
    free = {}
    for keys, names in sorted(by_key.items()):
        what = next((w for n, t, w in KEYS if n == keys.split(" + ")[0]), "")
        free[keys] = {"universes": sorted(names), "what": what}
    return {"works_now": sorted(works), "closed_by_lab_toml": sorted(closed), "needs_free_key": free, "cannot_run_here": elsewhere,
            "needs_institutional_account": {} if crsp_ready else dict(INSTITUTIONAL),
            "note": "open today also depends on lab.toml and a live probe: `python -m mqlab universes` (its first run takes about 10 minutes)"}


def check(offline: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {"python": _python(), "imports": _imports()}
    if not report["imports"]["ok"]:
        return {**report, "keyless_path_ok": False, "next_step": report["imports"]["fix"]}
    report.update(checkout=_checkout(), network=_network(offline), docker=_docker(), model=_model(), keys=_keys())
    try:
        report["universes"] = _universes()
    except Exception as exc:                                # the doctor reports; it never stops on its own failure
        report["universes"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    report["keyless_path_ok"] = bool(report["python"]["ok"] and report["checkout"]["ok"] and report["network"]["ok"] is not False)
    report["next_step"] = _next_step(report)
    return report


def _next_step(r: dict[str, Any]) -> str:
    for part in ("python", "checkout", "network"):
        if r[part].get("fix") and r[part].get("ok") is False:
            return r[part]["fix"]
    if not r["checkout"]["ledger_judged"]:
        return ("load the published ledger and reproduce one of its results in under a minute, with no key, model or Docker: "
                "python -m mqlab quickstart")
    if "ALPACA_API_KEY" in r["keys"].get("free_key", {}).get("not_set", []):
        return ("unlock 7 US stock and ETF universes with a free Alpaca paper account (email only, no card): put ALPACA_API_KEY and "
                "ALPACA_API_SECRET in .env (copy .env.example)")
    if not r["docker"].get("running"):
        return "write and test your own signal code: " + r["docker"].get("fix", "start Docker")
    if not r["model"]["configured"]:
        return "let a model propose ideas: " + r["model"]["fix"]
    return "everything optional is set up: python -m mqlab run --proposer code --n 1"


def render(r: dict[str, Any]) -> str:
    mark = lambda ok: "ok  " if ok else ("--  " if ok is None else "FIX ")  # noqa: E731
    lines = ["mqlab doctor (key names only, never values)", ""]
    p = r["python"]
    lines.append(f"{mark(p['ok'])}Python {p['version']} on {p['os']} ({p['machine']})" + ("" if p["ok"] else f"  -> {p['fix']}"))
    i = r["imports"]
    lines.append(f"{mark(i['ok'])}core packages: " + ", ".join(f"{k} {v}" for k, v in i["core"].items())
                 + ("" if i["ok"] else f"; missing {', '.join(i['missing'])}  -> {i['fix']}"))
    if "checkout" not in r:
        return "\n".join(lines + ["", "Next step: " + r["next_step"]])
    lines.append("    optional: " + ", ".join(f"{k} {v}" for k, v in i["optional"].items()))
    c = r["checkout"]
    lines.append(f"{mark(c['ok'])}repository {c['repository']}; data in {c['data_dir']}" + ("" if c["data_dir_writable"] else " (NOT writable)")
                 + f"; ledger: {c['ledger']}; .env {'found' if c['env_file'] else 'not found (optional)'}")
    if c.get("fix"):
        lines.append(f"    -> {c['fix']}")
    if c.get("warning"):
        lines.append(f"    note: {c['warning']}")
    n = r["network"]
    lines.append(f"{mark(n['ok'])}network: " + (n.get("note") or ("reaches " + ", ".join(n["reachable"]) if n["ok"] else n["fix"])))
    d = r["docker"]
    lines.append(f"{mark(d.get('running') or None)}Docker: " + ("running; sandbox image " + d.get("sandbox_image", "") if d.get("running") else
                                                     ("installed, not running" if d["installed"] else "not installed"))
                 + ("" if d.get("running") else f" (optional, {d.get('needed_for', 'needed for the code proposer and submit')})  -> {d['fix']}"))
    m = r["model"]
    lines.append(f"{mark(m['configured'] or None)}model: " + (("configured (MQLAB_LLM is set)" if m["set_by"] == "MQLAB_LLM is set" else f"{m['would_use']} ({m['set_by']})")
                                                        if m["configured"] else "none (optional)  -> " + m["fix"]))
    k = r["keys"]
    set_names = sorted(n for t in k.values() for n in t["set"])
    lines.append("    keys set: " + (", ".join(set_names) if set_names else "none (none is required)"))
    u = r.get("universes", {})
    if "error" in u:
        lines.append(f"--  universes: could not be listed ({u['error']})")
    else:
        lines += ["", f"Research universes ({u['note']}):",
                  f"  works now, no key:          {len(u['works_now'])}" + (f" (+{len(u['closed_by_lab_toml'])} closed by [access] in lab.toml)" if u["closed_by_lab_toml"] else "")]
        for keys, v in u["needs_free_key"].items():
            lines.append(f"  needs {keys}: {len(v['universes'])}  ({v['what']})")
        for key, why in u["cannot_run_here"].items():
            lines.append(f"  no key needed, but cannot run on this machine: {key} ({why})")
        if u["needs_institutional_account"]:
            lines.append("  needs an institutional WRDS/CRSP subscription (not available to the public): "
                         + ", ".join(f"{name} ({use})" for name, use in u["needs_institutional_account"].items()))
    lines += ["", f"Keyless path: {'works' if r['keyless_path_ok'] else 'NOT working'}", "Next step: " + r["next_step"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="mqlab doctor", description="Check this machine and say what is unlocked (key names only).")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--offline", action="store_true", help="skip the network check")
    args = parser.parse_args(argv)
    report = check(args.offline)
    print(json.dumps(report, indent=1, default=str) if args.json else render(report), flush=True)
    return 0 if report["keyless_path_ok"] else 1
