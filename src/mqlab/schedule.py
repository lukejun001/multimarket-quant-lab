"""Keep the lab running without a terminal open: two recurring operating-system tasks.

    mqlab-paper      every `[forward] schedule_minutes` (lab.toml): one forward step for every live test, the risk
                     rules, the monitoring report, then `record` (`python -m mqlab paper`, `monitor`, `record`):
                     the hourly funding rate of Coinbase's US perpetuals, which the venue keeps no public history of
    mqlab-research   every hour: `python -m mqlab daily`, which runs a few ideas through the whole research pipeline on the free
                     models listed in lab.toml, until the day's limit of ideas is reached. If no free model answers
                     (allowance used up, service down, Docker not running) that hour's call fails and the next
                     hour's tries again.

    python -m mqlab schedule install [--every MINUTES]
    python -m mqlab schedule status
    python -m mqlab schedule remove

On Windows these are Task Scheduler tasks run as the current user while logged on, through launchers written to
`data/schedule/`; each run appends to a log there. On other systems `install` prints the crontab lines instead of
touching anything. Both commands are idempotent, so running them more often than needed costs almost nothing.

A task made by `schtasks` alone is wrong for a laptop: it does not start on battery, it is killed when the charger is
unplugged, a run missed while the machine slept is not made up, and a run that hangs blocks every later one for three
days. `install` changes all four. Nothing here wakes a sleeping machine or runs while nobody is logged on.
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

from mqlab import settings
from mqlab.paths import REPO_ROOT, data_dir

TASKS = {"mqlab-paper": ("paper_step", ["paper", "monitor", "record"]), "mqlab-research": ("research_daily", ["daily"])}
#: A run still going after this many minutes is stopped, so that it cannot block the runs after it.
LIMIT_MINUTES = {"mqlab-paper": 12, "mqlab-research": 180}


def _laptop_settings(name: str) -> str:
    """Run on battery, keep running when unplugged, make up a run missed while asleep, never two at once, and stop a
    run that hangs. Returns the error text, or "" when the settings were applied."""
    script = ("$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable "
              f"-MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes {LIMIT_MINUTES[name]}); "
              f"Set-ScheduledTask -TaskName '{name}' -Settings $s -ErrorAction Stop | Out-Null")
    proc = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, text=True)
    return "" if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[:300]


def _folder():
    folder = data_dir() / "schedule"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cron_when(minutes: int) -> str:
    """The cron time fields for "every `minutes` minutes": */N within the hour below 60, whole hours from 60 on."""
    if minutes < 60:
        return f"*/{minutes} * * * *"
    hours = max(1, round(minutes / 60))
    return "0 * * * *" if hours == 1 else f"0 */{hours} * * *"


def cron_lines(every: dict[str, int], folder) -> list[str]:
    """One crontab line per task, with every path quoted (a checkout path may contain spaces)."""
    import shlex
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    return [f"{_cron_when(every[name])} cd {q(REPO_ROOT)} && " + " && ".join(f"PYTHONPATH=src {q(sys.executable)} -m mqlab {c}" for c in commands)
            + f" >> {q(folder / (stem + '.log'))} 2>&1" for name, (stem, commands) in TASKS.items()]


def _query(name: str) -> subprocess.CompletedProcess:
    return subprocess.run(["schtasks", "/Query", "/TN", name, "/FO", "LIST", "/V"], capture_output=True, text=True)


def _belongs_here(query_output: str, launcher) -> bool:
    """Whether a task's details name this checkout's launcher. The task names are fixed, so a second checkout on the same
    machine would otherwise take over (or report as its own) the first checkout's tasks."""
    return str(launcher).lower() in query_output.lower()


def install(every_minutes: int | None = None, force: bool = False) -> dict[str, Any]:
    every = {"mqlab-paper": int(every_minutes or settings.get("forward", "schedule_minutes")), "mqlab-research": 60}
    if every["mqlab-paper"] < 1:
        raise ValueError("--every must be at least 1 minute")
    folder, out = _folder(), {"ok": True, "tasks": {}}
    if os.name != "nt":
        return {"ok": True, "installed": False,
                "note": "this system has no Windows Task Scheduler, so nothing was installed. Add these two lines with `crontab -e` "
                        "(or run the same commands on any timer: `paper`, `monitor` and `record` every few minutes, `daily` every hour). "
                        "`daily` needs Docker and a model; without them it reports why and does nothing.",
                "crontab": cron_lines(every, folder)}
    if not force:                                           # never take over tasks another checkout installed
        foreign = [name for name, (stem, _) in TASKS.items()
                   if (q := _query(name)).returncode == 0 and not _belongs_here(q.stdout, folder / f"{stem}.cmd")]
        if foreign:
            return {"ok": False, "installed": False, "tasks_of_another_checkout": foreign,
                    "error": f"{', '.join(foreign)} already exist(s) and run(s) another copy of the lab on this machine (`schtasks /Query /TN "
                             f"{foreign[0]} /V /FO LIST` shows which). Nothing was changed. Remove them there with `python -m mqlab schedule remove`, "
                             "or pass --force to point them at this checkout instead."}
    for name, (stem, commands) in TASKS.items():
        launcher, log = folder / f"{stem}.cmd", folder / f"{stem}.log"
        body = [f'@echo off', f'cd /d "{REPO_ROOT}"', "set PYTHONPATH=src", "set PYTHONIOENCODING=utf-8", f'echo ---- %DATE% %TIME% >> "{log}"']
        body += [f'"{sys.executable}" -m mqlab {command} >> "{log}" 2>&1' for command in commands]
        launcher.write_text("\r\n".join(body) + "\r\n", encoding="ascii")
        # conhost --headless runs the launcher without a console window appearing on screen every time it fires.
        proc = subprocess.run(["schtasks", "/Create", "/F", "/SC", "MINUTE", "/MO", str(every[name]), "/TN", name,
                               "/TR", f'conhost.exe --headless "{launcher}"'], capture_output=True, text=True)
        problem = _laptop_settings(name) if proc.returncode == 0 else ""
        out["tasks"][name] = {"installed": proc.returncode == 0, "every_minutes": every[name], "runs": [f"mqlab {c}" for c in commands], "log": str(log),
                              "runs_on_battery_and_catches_up_after_sleep": proc.returncode == 0 and not problem, "stopped_after_minutes": LIMIT_MINUTES[name],
                              **({} if proc.returncode == 0 else {"error": (proc.stderr or proc.stdout).strip()[:300]}),
                              **({"settings_error": problem} if problem else {})}
        out["ok"] = out["ok"] and proc.returncode == 0 and not problem
    return out


def remove(force: bool = False) -> dict[str, Any]:
    if os.name != "nt":
        return {"ok": True, "note": "not Windows: remove the lines with `crontab -e`"}
    out, folder = {}, _folder()
    for name, (stem, _) in TASKS.items():
        query = _query(name)
        if query.returncode == 0 and not force and not _belongs_here(query.stdout, folder / f"{stem}.cmd"):
            out[name] = "left alone: it runs another copy of the lab on this machine (--force removes it anyway)"
            continue
        proc = subprocess.run(["schtasks", "/Delete", "/F", "/TN", name], capture_output=True, text=True)
        out[name] = "removed" if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[:200]
    return {"ok": True, "tasks": out}


def status() -> dict[str, Any]:
    folder, out = _folder(), {}
    for name, (stem, _) in TASKS.items():
        log = folder / f"{stem}.log"
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-5:] if log.is_file() else []
        if os.name != "nt":
            out[name] = {"installed": None, "note": "not Windows: see `crontab -l`", "log_tail": tail}
            continue
        proc = _query(name)
        if proc.returncode != 0:
            out[name] = {"installed": False, "log_tail": tail}
            continue
        if not _belongs_here(proc.stdout, folder / f"{stem}.cmd"):
            out[name] = {"installed": False, "note": "a task of this name exists but runs another copy of the lab on this machine, not this checkout"}
            continue
        fields = dict(line.split(":", 1) for line in proc.stdout.splitlines() if ":" in line)
        pick = lambda key: next((v.strip() for k, v in fields.items() if k.strip().lower() == key), None)  # noqa: E731
        out[name] = {"installed": True, "state": pick("status"), "next_run": pick("next run time"), "last_run": pick("last run time"),
                     "last_result": pick("last result"), "log": str(log), "log_tail": tail}
    return out
