"""Offline release hygiene: nothing personal, secret or licensed in anything that would be published.

The owner's own identifiers are NOT written in this file (it is published too), and they are not guessed from the
machine either (a login that is a common word would fail every file). They are read, case-insensitively, from the
git-ignored file `.hygiene-terms` (one per line; `#` starts a comment) and from the environment variable
MQLAB_HYGIENE_TERMS (comma separated): a name, a login, a state or a city, a university, a WRDS username. Such a term
is allowed only inside a GitHub URL that names it as the account (github.com/<term>/<repository>), and inside the
project URLs in pyproject.toml. With neither source (CI, a contributor's clone) only the generic patterns run.
Which files are publishable is git's answer: the tests that need it are skipped outside a git checkout.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from mqlab.experiments.db import redact_ids

ROOT = Path(__file__).resolve().parents[1]

WINDOWS_USER_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"'<>]+", re.I)
POSIX_HOME_PATH = re.compile(r"(?<![\w.])/(?:Users|home)/(?!me\b|user\b|runner\b|example\b|you\b|someone\b)[A-Za-z0-9._-]+")
SHORT_PATH = re.compile(r"\b[A-Z0-9]{5,8}~\d\b")                        # Windows 8.3 form of a profile folder
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
WORKSPACE_ID = re.compile(r"wrk_(?!REDACTED)[A-Za-z0-9]+")
PRIVATE_IP = re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b")
TURSO_HOST = re.compile(r"(?<![A-Za-z0-9-])(?!example)[A-Za-z0-9-]+\.turso\.io\b")
LICENSED_ID = re.compile(r"crsp:(?!9\d{4}\b)\d+")                       # synthetic test ids are 9xxxx; a real permno is not
SECRET_SHAPES = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "nvidia key": re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"),
    "openai-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "aws key id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"),
    "credentials in url": re.compile(r"://[^/\s:@\"']+:[^/\s@\"']+@"),
}
FORBIDDEN_SUFFIXES = (".parquet", ".sqlite", ".sqlite3", ".db", ".pem", ".key", ".pkl", ".pickle", ".npy", ".npz", ".env")
SHOULD_BE_IGNORED = (".env", ".env.local", ".hygiene-terms", "data/x.parquet", "data/experiments.sqlite", "ledger.sqlite", "pgpass.conf",
                     "wrds_access.json", "run.log")

# Named, deliberate exceptions: (relative path, check) -> why it is not personal data.
ALLOWED = {
    # A made-up path ("Some One") that tests the Windows-to-WSL path translation.
    ("tests/test_rdagent_bridge.py", "windows_path"),
    # This file spells out the patterns it searches for.
    ("tests/test_release_hygiene.py", "windows_path"),
    ("tests/test_release_hygiene.py", "email"),
    ("tests/test_release_hygiene.py", "workspace_id"),
    ("tests/test_release_hygiene.py", "secret:private key"),
    ("tests/test_release_hygiene.py", "secret:credentials in url"),
}
ALLOWED_EMAILS = re.compile(r"noreply|no-reply|example\.(com|org)|@(types|babel|pytest)\b", re.I)


def _owner_terms(root: Path = ROOT) -> list[str]:
    """The owner's terms: `.hygiene-terms` in `root` and MQLAB_HYGIENE_TERMS. Nothing is read from the machine."""
    terms = {t.strip() for t in os.environ.get("MQLAB_HYGIENE_TERMS", "").split(",")}
    local = root / ".hygiene-terms"
    if local.is_file():
        terms.update(line.split("#", 1)[0].strip() for line in local.read_text(encoding="utf-8").splitlines())
    return sorted(t for t in terms if t)


def _project_urls(root: Path = ROOT) -> list[str]:
    """The URLs pyproject.toml publishes for the project ([project.urls]): they name the account it lives under."""
    try:
        data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    urls = (data.get("project") or {}).get("urls") or {}
    return sorted({str(u).rstrip("/") for u in urls.values() if str(u).strip()}, key=len, reverse=True)


def _without_allowed_urls(text: str, terms: list[str], urls: list[str]) -> str:
    """`text` with the places an owner term may appear taken out: the project's own URLs (and their .git form), and a
    GitHub URL whose account is the term itself."""
    for url in urls:
        text = re.sub(re.escape(url) + r"(?:\.git)?", " ", text, flags=re.I)
    for term in terms:
        text = re.sub(rf"github\.com[:/]+{re.escape(term)}/[A-Za-z0-9._-]+", " ", text, flags=re.I)
        text = re.sub(rf"{re.escape(term)}\.github\.io/[A-Za-z0-9._-]+", " ", text, flags=re.I)      # its GitHub Pages site
    return text


def _publishable_files(root: Path = ROOT) -> list[Path]:
    def git(*args: str) -> list[str]:
        out = subprocess.run(["git", *args, "-z"], cwd=root, capture_output=True, check=True).stdout
        return [p for p in out.decode("utf-8").split("\0") if p]

    try:                       # which files would be published is git's answer; a download without .git cannot be checked
        names = set(git("ls-files")) | set(git("ls-files", "--others", "--exclude-standard"))
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (or git is not installed): which files are publishable cannot be told")
    return [root / n for n in sorted(names) if ".venv" not in Path(n).parts and (root / n).is_file()]


def _text(path: Path) -> str | None:
    data = path.read_bytes()
    return None if b"\0" in data else data.decode("utf-8", errors="replace")      # a non-UTF-8 text file is still scanned


def _findings(root: Path = ROOT) -> list[str]:
    found = []
    terms, urls = _owner_terms(root), _project_urls(root)
    for path in _publishable_files(root):
        text = _text(path)
        if text is None:
            continue
        rel = path.relative_to(root).as_posix()
        scanned = _without_allowed_urls(text, terms, urls).lower() if terms else ""
        checks = {
            "windows_path": WINDOWS_USER_PATH.findall(text),
            "posix_home_path": POSIX_HOME_PATH.findall(text),
            "short_path": SHORT_PATH.findall(text),
            "owner_term": [t for t in terms if t.lower() in scanned],
            "email": [m for m in EMAIL.findall(text) if not ALLOWED_EMAILS.search(m)],
            "workspace_id": WORKSPACE_ID.findall(text),
            "private_ip": PRIVATE_IP.findall(text),
            "turso_host": TURSO_HOST.findall(text),
            "licensed_id": LICENSED_ID.findall(text),
            **{f"secret:{name}": pattern.findall(text) for name, pattern in SECRET_SHAPES.items()},
        }
        for check, hits in checks.items():
            if hits and (rel, check) not in ALLOWED:
                found.append(f"{rel}: {check} x{len(hits)}")          # never print the match itself
    return found


def test_no_personal_or_secret_data_in_publishable_files():
    assert _findings() == []


def test_no_data_files_are_tracked_or_publishable():
    bad = [p.relative_to(ROOT).as_posix() for p in _publishable_files()
           if p.name.lower().endswith(FORBIDDEN_SUFFIXES) or p.name.startswith(".env") and p.name != ".env.example"]
    assert bad == []


def test_private_paths_are_git_ignored():
    _publishable_files()                                                       # skips outside a git checkout
    not_ignored = [p for p in SHOULD_BE_IGNORED if subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode != 0]
    assert not_ignored == []


def test_published_ledger_has_no_licensed_identifiers():
    assert not LICENSED_ID.search((ROOT / "experiments" / "ledger.jsonl").read_text(encoding="utf-8"))


def test_redact_ids_on_synthetic_row():
    row = '{"error": "see https://opencode.ai/console/wrk_01ABCxyz789/billing and wrk_Q1 again", "n": 3}'
    out = redact_ids(row)
    assert out.count("wrk_REDACTED") == 2
    assert not WORKSPACE_ID.search(out)
    assert "https://opencode.ai/console/wrk_REDACTED/billing" in out
    assert redact_ids("no ids here") == "no ids here"


# ---- the owner-term mechanism, on a synthetic term in a temporary tree --------------------------------------------------
SYNTHETIC = "Qzxwvut"                     # no real name: a made-up word that appears nowhere else


def test_owner_terms_come_only_from_the_terms_file_and_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("MQLAB_HYGIENE_TERMS", raising=False)
    assert _owner_terms(tmp_path) == []                                        # nothing from git, the OS user or the host name
    (tmp_path / ".hygiene-terms").write_text(f"# the owner's terms\n{SYNTHETIC}\n\n  Second Term  # a comment after it\n", encoding="utf-8")
    monkeypatch.setenv("MQLAB_HYGIENE_TERMS", " third , ,fourth")
    assert _owner_terms(tmp_path) == sorted([SYNTHETIC, "Second Term", "third", "fourth"])


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_a_synthetic_term_is_found_case_insensitively_except_in_its_github_url(tmp_path, monkeypatch):
    account = SYNTHETIC.lower() + "001"                                         # the term is part of the account name
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\n[project.urls]\nHomepage = "https://github.com/{account}/some-repo"\n',
                                             encoding="utf-8")
    (tmp_path / "README.md").write_text(f"git clone https://github.com/{account}/some-repo.git\nsee https://github.com/{SYNTHETIC}/other\n",
                                        encoding="utf-8")
    (tmp_path / "notes.txt").write_text(f"written by {SYNTHETIC.upper()} on a train\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text(f"https://gitlab.com/{SYNTHETIC}/x is not a GitHub account URL\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.setenv("MQLAB_HYGIENE_TERMS", SYNTHETIC)
    assert _findings(tmp_path) == ["notes.txt: owner_term x1", "other.txt: owner_term x1"]
    monkeypatch.delenv("MQLAB_HYGIENE_TERMS")
    assert _findings(tmp_path) == []                                            # no terms set: the generic patterns only
