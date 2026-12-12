"""The strategy and experiment database. Everything that is tried is written down — including what failed.

SQLite file under the data directory (not committed), plus `export_jsonl()` which writes a diffable ledger to
`experiments/ledger.jsonl` (committed). Three tables:

  hypotheses   an idea before it is tested: who proposed it (template / llm / manual), the market, the rationale
  experiments  one concrete run of a hypothesis: instruments, strategy, parameters, engine, data manifests, metrics
  verdicts     the judgement on a hypothesis after its experiments: promising / negative / inconclusive / error, and why

Negative results are first-class: a verdict row is always written, and `prior_results()` feeds them back into
hypothesis generation so the same dead end is not proposed twice.

A fresh clone can start from the published ledger instead of from nothing: `import_jsonl()` loads an export into an
empty database (`python -m mqlab quickstart` does it), so the luck test counts every idea already tried there.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from mqlab.metrics import to_py
from mqlab.paths import EXPERIMENTS_DIR, REPO_ROOT, data_dir

VERDICTS = ("promising", "negative", "inconclusive", "error")

# Service workspace ids (OpenCode console URLs in error text) identify the owner's account: never export them.
_WORKSPACE_ID = re.compile(r"wrk_[A-Za-z0-9]+")


def redact_ids(text: str) -> str:
    """Replace every `wrk_<letters/digits>` workspace id in exported text with `wrk_REDACTED`."""
    return _WORKSPACE_ID.sub("wrk_REDACTED", text)


# Identifiers of licensed data (CRSP permnos: `crsp:90101`) may be kept in the local database but never published.
_LICENSED_ID = re.compile(r"crsp:\d+")


def instrument_list(value: Any) -> list[str]:
    """The instruments a stored spec or experiment names, always as a list. An idea loaded from the published ledger
    whose instruments were all licensed holds one label string in their place ("crsp:(1251 instruments, licensed)",
    see `redact_licensed`): that label is the one instrument it names."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _licensed_id(value: Any) -> bool:
    return isinstance(value, str) and _LICENSED_ID.fullmatch(value) is not None


def _licensed_manifest(value: Any) -> bool:
    """A data manifest of a licensed file (its symbol and path name the permno)."""
    return isinstance(value, dict) and value.get("adapter") == "crsp"


def redact_licensed(value: Any) -> Any:
    """`value` (any JSON-like structure) with licensed identifiers taken out, for the published ledger: a list's CRSP
    ids become one label, "crsp:(N instruments, licensed)" (the label alone when the list held nothing else), and its
    CRSP data manifests one "crsp:(N data files, licensed)"; entries of a mapping keyed by CRSP ids (per-instrument
    betas) become one "crsp:(N instruments, licensed)" entry; any CRSP id left inside text becomes "crsp:(licensed)"."""
    if isinstance(value, str):
        return _LICENSED_ID.sub("crsp:(licensed)", value)
    if isinstance(value, (list, tuple)):
        ids = sum(1 for v in value if _licensed_id(v))
        files = sum(1 for v in value if _licensed_manifest(v))
        kept = [redact_licensed(v) for v in value if not _licensed_id(v) and not _licensed_manifest(v)]
        labels = ([f"crsp:({ids} instruments, licensed)"] if ids else []) + ([f"crsp:({files} data files, licensed)"] if files else [])
        if labels and not kept and len(labels) == 1:
            return labels[0]
        return kept + labels
    if isinstance(value, dict):
        if _licensed_manifest(value):
            return {**{k: value[k] for k in ("adapter", "kind", "interval") if k in value}, "licensed": True}
        out, hidden = {}, 0
        for k, v in value.items():
            if _licensed_id(k):
                hidden += 1
                continue
            out[redact_licensed(k) if isinstance(k, str) else k] = redact_licensed(v)
        if hidden:
            out[f"crsp:({hidden} instruments, licensed)"] = "withheld"
        return out
    return value

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, source TEXT NOT NULL, family TEXT NOT NULL,
    market_type TEXT NOT NULL, title TEXT NOT NULL, rationale TEXT NOT NULL, spec TEXT NOT NULL, spec_key TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, hypothesis_id INTEGER NOT NULL REFERENCES hypotheses(id), created_at TEXT NOT NULL,
    engine TEXT NOT NULL, fidelity TEXT NOT NULL, strategy TEXT NOT NULL, params TEXT NOT NULL, instruments TEXT NOT NULL,
    interval TEXT NOT NULL, start TEXT, end TEXT, status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '',
    metrics_full TEXT NOT NULL DEFAULT '{}', metrics_train TEXT NOT NULL DEFAULT '{}', metrics_test TEXT NOT NULL DEFAULT '{}',
    costs TEXT NOT NULL DEFAULT '{}', n_trades INTEGER NOT NULL DEFAULT 0, data_manifests TEXT NOT NULL DEFAULT '[]', meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, hypothesis_id INTEGER NOT NULL REFERENCES hypotheses(id), created_at TEXT NOT NULL,
    verdict TEXT NOT NULL, reason TEXT NOT NULL, best_experiment_id INTEGER, n_trials INTEGER NOT NULL DEFAULT 0,
    deflated_sharpe REAL, details TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS experiments_by_hypothesis ON experiments(hypothesis_id);
CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, hypothesis_id INTEGER NOT NULL REFERENCES hypotheses(id), created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', account TEXT NOT NULL UNIQUE, capital REAL NOT NULL, config TEXT NOT NULL,
    baseline TEXT NOT NULL DEFAULT '{}', note TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS paper_marks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, deployment_id INTEGER NOT NULL REFERENCES deployments(id), ts TEXT NOT NULL,
    bar TEXT NOT NULL, equity REAL NOT NULL, cash REAL NOT NULL, positions TEXT NOT NULL DEFAULT '{}',
    n_fills INTEGER NOT NULL DEFAULT 0, fees REAL NOT NULL DEFAULT 0, carry REAL NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT '',
    UNIQUE (deployment_id, bar));
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


#: Set only in a ledger that was started from a published export (`ExperimentDB.import_jsonl`): which file, its
#: sha256, when, and the highest ids it held. Created by the import itself, so no other ledger gains the table.
SEED_TABLE = "ledger_seed"
_SEED_INTS = ("ideas", "experiments", "verdicts", "max_hypothesis_id", "max_experiment_id", "max_verdict_id")


def read_seed(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The seed record of the ledger behind `conn` (any connection, read-only ones included), or None."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (SEED_TABLE,)).fetchone():
        return None
    seed: dict[str, Any] = {str(k): v for k, v in conn.execute(f"SELECT key, value FROM {SEED_TABLE}").fetchall()}
    if not seed:
        return None
    for key in _SEED_INTS:
        seed[key] = int(seed.get(key) or 0)
    return seed


def describe_ledger(conn: sqlite3.Connection) -> dict[str, Any]:
    """Where the ledger behind `conn` stands: state "empty" (no idea at all), "seeded" (started from the published
    ledger; how many ideas came from it and how many were judged here since) or "own" (built up on this machine)."""
    one = lambda sql, args=(): conn.execute(sql, args).fetchone()[0]  # noqa: E731
    ideas, judged = one("SELECT COUNT(*) FROM hypotheses"), one("SELECT COUNT(DISTINCT hypothesis_id) FROM verdicts")
    seed = read_seed(conn)
    if seed:
        return {"state": "seeded", "ideas": ideas, "judged": judged, "published_ideas": seed["ideas"],
                "ideas_added_here": one("SELECT COUNT(*) FROM hypotheses WHERE id > ?", (seed["max_hypothesis_id"],)),
                "judged_here": one("SELECT COUNT(DISTINCT hypothesis_id) FROM verdicts WHERE id > ?", (seed["max_verdict_id"],)),
                "seeded_from": seed.get("file"), "sha256": seed.get("sha256"), "loaded_at": seed.get("loaded_at")}
    return {"state": "empty" if ideas == 0 else "own", "ideas": ideas, "judged": judged}


def published_ideas(path: str | Path | None = None) -> int:
    """How many ideas a published ledger file holds (its non-empty lines); 0 when there is no such file."""
    path = Path(path) if path else EXPERIMENTS_DIR / "ledger.jsonl"
    try:
        with open(path, "rb") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def ledger_line(state: dict[str, Any]) -> str:
    """`describe_ledger` in one line, for `status`, `app` and `doctor`."""
    if state["state"] == "seeded":
        return f"{state['published_ideas']} ideas from the published ledger, {state['judged_here']} judged here"
    if state["state"] == "empty":
        n = published_ideas()
        return ("the ledger is empty: `python -m mqlab quickstart` loads the published one"
                + (f" ({n} ideas already judged, from experiments/ledger.jsonl)" if n else ""))
    return f"{state['ideas']} ideas, {state['judged']} judged"


def _j(value: Any) -> str:
    return json.dumps(to_py(value), sort_keys=True, default=str)


class ExperimentDB:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else data_dir() / "experiments.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---- writes -------------------------------------------------------------------------------------------
    def add_hypothesis(self, *, source: str, family: str, market_type: str, title: str, rationale: str, spec: dict[str, Any]) -> tuple[int, bool]:
        """Store a hypothesis; returns (id, created). The same spec is never stored twice."""
        key = _j(spec)
        cur = self.conn.execute(
            "INSERT INTO hypotheses (created_at, source, family, market_type, title, rationale, spec, spec_key)"
            " VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(spec_key) DO NOTHING",
            (_now(), source, family, market_type, title, rationale, key, key))
        self.conn.commit()
        if cur.rowcount:
            return int(cur.lastrowid), True
        row = self.conn.execute("SELECT id FROM hypotheses WHERE spec_key = ?", (key,)).fetchone()
        return int(row["id"]), False

    def add_experiment(self, hypothesis_id: int, *, engine: str, fidelity: str, strategy: str, params: dict, instruments: list[str],
                       interval: str, start: Any, end: Any, status: str, error: str = "", metrics_full: dict | None = None,
                       metrics_train: dict | None = None, metrics_test: dict | None = None, costs: dict | None = None,
                       n_trades: int = 0, data_manifests: list | None = None, meta: dict | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO experiments (hypothesis_id, created_at, engine, fidelity, strategy, params, instruments, interval, start, end, status, error,"
            " metrics_full, metrics_train, metrics_test, costs, n_trades, data_manifests, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (hypothesis_id, _now(), engine, fidelity, strategy, _j(params), _j(instruments), interval, str(start), str(end), status, error[:2000],
             _j(metrics_full or {}), _j(metrics_train or {}), _j(metrics_test or {}), _j(costs or {}), n_trades, _j(data_manifests or []), _j(meta or {})))
        self.conn.commit()
        return int(cur.lastrowid)

    def add_verdict(self, hypothesis_id: int, verdict: str, reason: str, *, best_experiment_id: int | None = None, n_trials: int = 0,
                    deflated_sharpe: float | None = None, details: dict | None = None) -> int:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        cur = self.conn.execute(
            "INSERT INTO verdicts (hypothesis_id, created_at, verdict, reason, best_experiment_id, n_trials, deflated_sharpe, details) VALUES (?,?,?,?,?,?,?,?)",
            (hypothesis_id, _now(), verdict, reason, best_experiment_id, n_trials, to_py(deflated_sharpe), _j(details or {})))
        self.conn.commit()
        return int(cur.lastrowid)

    # ---- reads --------------------------------------------------------------------------------------------
    # ---- paper-trading stage: an idea promoted to a forward test, and its marks ---------------------------
    def add_deployment(self, hypothesis_id: int, *, account: str, capital: float, config: dict, baseline: dict, note: str = "") -> int:
        cur = self.conn.execute("INSERT INTO deployments (hypothesis_id, created_at, account, capital, config, baseline, note) VALUES (?,?,?,?,?,?,?)",
                                (hypothesis_id, _now(), account, float(capital), _j(config), _j(baseline), note))
        self.conn.commit()
        return int(cur.lastrowid)

    def deployments(self, status: str | None = "active", hypothesis_id: int | None = None) -> list[dict[str, Any]]:
        where, args = [], []
        if status:
            where.append("d.status = ?"), args.append(status)
        if hypothesis_id is not None:
            where.append("d.hypothesis_id = ?"), args.append(hypothesis_id)
        return self.rows("SELECT d.*, h.title, h.source FROM deployments d JOIN hypotheses h ON h.id = d.hypothesis_id"
                         + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY d.id", tuple(args))

    def update_deployment_config(self, deployment_id: int, changes: dict) -> None:
        row = self.rows("SELECT config FROM deployments WHERE id = ?", (deployment_id,))[0]
        self.conn.execute("UPDATE deployments SET config = ? WHERE id = ?", (_j({**row["config"], **changes}), deployment_id))
        self.conn.commit()

    def set_deployment_status(self, deployment_id: int, status: str, note: str = "") -> None:
        self.conn.execute("UPDATE deployments SET status = ?, note = CASE WHEN ? = '' THEN note ELSE ? END WHERE id = ?", (status, note, note, deployment_id))
        self.conn.commit()

    def add_paper_mark(self, deployment_id: int, *, bar: str, equity: float, cash: float, positions: dict, n_fills: int, fees: float,
                       carry: float = 0.0, note: str = "") -> bool:
        """One mark per completed bar; a second mark for the same bar is ignored. Returns whether it was stored."""
        cur = self.conn.execute("INSERT OR IGNORE INTO paper_marks (deployment_id, ts, bar, equity, cash, positions, n_fills, fees, carry, note)"
                                " VALUES (?,?,?,?,?,?,?,?,?,?)", (deployment_id, _now(), bar, float(equity), float(cash), _j(positions), int(n_fills), float(fees), float(carry), note))
        self.conn.commit()
        return bool(cur.rowcount)

    def paper_marks(self, deployment_id: int) -> list[dict[str, Any]]:
        return self.rows("SELECT * FROM paper_marks WHERE deployment_id = ? ORDER BY bar", (deployment_id,))

    def untested(self) -> list[dict[str, Any]]:
        """Hypotheses that have been proposed but never judged."""
        return self.rows("SELECT h.* FROM hypotheses h WHERE NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.hypothesis_id = h.id) ORDER BY h.id")

    def hypothesis(self, hypothesis_id: int) -> dict[str, Any]:
        rows = self.rows("SELECT * FROM hypotheses WHERE id = ?", (hypothesis_id,))
        if not rows:
            raise KeyError(f"no hypothesis {hypothesis_id}")
        return rows[0]

    def latest_verdict(self, hypothesis_id: int) -> dict[str, Any] | None:
        rows = self.rows("SELECT * FROM verdicts WHERE hypothesis_id = ? ORDER BY id DESC LIMIT 1", (hypothesis_id,))
        return rows[0] if rows else None

    def rows(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        out = []
        for row in self.conn.execute(sql, args).fetchall():
            d = dict(row)
            for key in ("spec", "params", "instruments", "metrics_full", "metrics_train", "metrics_test", "costs", "data_manifests", "meta", "details", "config", "baseline", "positions"):
                if key in d and isinstance(d[key], str):
                    d[key] = json.loads(d[key])
            d.pop("spec_key", None)
            out.append(d)
        return out

    def hypotheses(self) -> list[dict[str, Any]]:
        return self.rows("SELECT * FROM hypotheses ORDER BY id")

    def experiments(self, hypothesis_id: int | None = None) -> list[dict[str, Any]]:
        if hypothesis_id is None:
            return self.rows("SELECT * FROM experiments ORDER BY id")
        return self.rows("SELECT * FROM experiments WHERE hypothesis_id = ? ORDER BY id", (hypothesis_id,))

    def verdicts(self, verdict: str | None = None) -> list[dict[str, Any]]:
        sql = ("SELECT v.*, h.title, h.family, h.market_type, h.source, h.spec FROM verdicts v JOIN hypotheses h ON h.id = v.hypothesis_id"
               " WHERE v.id IN (SELECT MAX(id) FROM verdicts GROUP BY hypothesis_id)")
        return self.rows(sql + (" AND v.verdict = ? ORDER BY v.id" if verdict else " ORDER BY v.id"), (verdict,) if verdict else ())

    def tested(self, spec: dict[str, Any]) -> bool:
        row = self.conn.execute("SELECT h.id FROM hypotheses h JOIN verdicts v ON v.hypothesis_id = h.id WHERE h.spec_key = ? LIMIT 1", (_j(spec),)).fetchone()
        return row is not None

    def prior_results(self, limit: int | None = 40) -> list[dict[str, Any]]:
        """Compact history (negatives included) for hypothesis generators."""
        verdicts = self.verdicts()
        if limit is not None:
            verdicts = verdicts[max(len(verdicts) - limit, 0):]
        forward = {}
        for d in self.deployments(status=None):     # what the forward (paper) test of a promoted idea has shown so far
            marks = self.paper_marks(d["id"])
            if d["status"] == "rejected":
                forward.setdefault(d["hypothesis_id"], {"status": "rejected at promotion", "reason": d["note"]})
                continue
            forward[d["hypothesis_id"]] = {"status": d["status"], "marks": len(marks),
                                           "return": (marks[-1]["equity"] / d["capital"] - 1.0) if marks else None}
        return [{"title": v["title"], "family": v["family"], "market_type": v["market_type"], "verdict": v["verdict"], "reason": v["reason"],
                 "deflated_sharpe": v["deflated_sharpe"], "spec": v["spec"],
                 **({"forward_test": forward[v["hypothesis_id"]]} if v["hypothesis_id"] in forward else {})} for v in verdicts]

    def counts(self) -> dict[str, Any]:
        one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        by = {r["verdict"]: r["n"] for r in self.rows(
            "SELECT verdict, COUNT(*) AS n FROM verdicts WHERE id IN (SELECT MAX(id) FROM verdicts GROUP BY hypothesis_id) GROUP BY verdict")}
        return {"hypotheses": one("SELECT COUNT(*) FROM hypotheses"), "experiments": one("SELECT COUNT(*) FROM experiments"),
                "failed_experiments": one("SELECT COUNT(*) FROM experiments WHERE status != 'ok'"), "verdicts": by}

    def export_jsonl(self, path: str | Path | None = None, allow_shrink: bool = True) -> Path:
        """Write the committed, diffable ledger: one line per hypothesis with its verdict and experiments. Licensed
        identifiers (CRSP permnos) are replaced by labels (`redact_licensed`); this database keeps them.

        `allow_shrink=False` (the `ledger` command's default) refuses, with ValueError, to replace the DEFAULT file
        (experiments/ledger.jsonl) when it holds more ideas than this ledger: a new user's small ledger must not
        silently overwrite the published one. An explicit `path` is never refused."""
        if not allow_shrink and not path:
            here, there = self.conn.execute("SELECT COUNT(*) FROM hypotheses").fetchone()[0], published_ideas()
            if there > here:
                raise ValueError(f"experiments/ledger.jsonl has {there} ideas and your ledger has {here}: exporting would replace the "
                                 "published ledger with a smaller one. Use `ledger --force` to do it anyway, or "
                                 "`git checkout experiments/ledger.jsonl` to restore the file afterwards.")
        path = Path(path) if path else EXPERIMENTS_DIR / "ledger.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn:
            # One snapshot, with publication serialized against other writers and ledger exports.
            self.conn.execute("BEGIN IMMEDIATE")
            latest = {v["hypothesis_id"]: v for v in self.verdicts()}
            fh = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="\n")
            tmp = Path(fh.name)
            try:
                with fh:
                    for hyp in self.hypotheses():
                        verdict = latest.get(hyp["id"])
                        fields = ("id", "engine", "fidelity", "strategy", "params", "instruments", "interval", "start", "end", "status",
                                  "error", "metrics_full", "metrics_train", "metrics_test", "costs", "n_trades")
                        if hyp["source"] == "rdagent":
                            fields += ("meta", "data_manifests")
                        experiments = [{k: e[k] for k in fields} for e in self.experiments(hyp["id"])]
                        record = redact_licensed({"hypothesis": hyp, "verdict": verdict and {k: verdict[k] for k in (
                            "verdict", "reason", "n_trials", "deflated_sharpe", "best_experiment_id", "created_at", "details")},
                            "experiments": experiments})
                        fh.write(redact_ids(_LICENSED_ID.sub("crsp:(licensed)", json.dumps(record, sort_keys=True, default=str))) + "\n")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        return path

    # ---- starting from the published ledger ---------------------------------------------------------------------
    def import_jsonl(self, path: str | Path | None = None) -> dict[str, Any]:
        """Load a ledger export (`export_jsonl`, by default the published experiments/ledger.jsonl) into this ledger,
        which must be EMPTY: ValueError otherwise, and for a file that is not an export. All of it or nothing is
        loaded (one transaction). Returns the seed record, which is also stored in the table `ledger_seed`.

        Kept exactly as exported: every idea (hypothesis) with its id; every experiment with its id and every field the
        export carries; the exported verdict (each idea's latest) with its created_at. So `export_jsonl` writes the
        same file back, byte for byte, and new ids continue after the highest loaded one.
        Not in the export, so not recreated or given a stand-in:
          * an experiment's `created_at` is the created_at of its idea's exported verdict (the idea's own when it has
            none): the time by which the run had been made, not the time it was made;
          * `meta` and `data_manifests` are {} and [] except for RD-Agent ideas, whose export carries them. So a loaded
            idea has no locked-holdout record and no code path: it can be shown, counted and re-tested, not promoted;
          * verdict ids are new (numbered in idea order) and earlier verdicts of an idea are not in the export;
          * deployments and forward-test marks are not exported at all.
        Licensed identifiers stay the labels the export put in their place ("crsp:(1251 instruments, licensed)"); an
        experiment whose instruments were all licensed names that one label instead of a list (`instrument_list`)."""
        path = Path(path) if path else EXPERIMENTS_DIR / "ledger.jsonl"
        raw = path.read_bytes()
        records = []
        for n, line in enumerate(raw.decode("utf-8").split("\n"), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name} line {n} is not JSON ({exc}): nothing was loaded") from None
            if not (isinstance(record, dict) and isinstance(record.get("hypothesis"), dict) and isinstance(record.get("experiments"), list)
                    and (record.get("verdict") is None or isinstance(record["verdict"], dict))):
                raise ValueError(f"{path.name} line {n} is not a ledger record (hypothesis, verdict, experiments): nothing was loaded")
            records.append((n, record))
        if not records:
            raise ValueError(f"{path.name} holds no ideas: nothing was loaded")
        try:
            where = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            where = path.name                                  # a file outside the repository: its name only, no user's path
        info: dict[str, Any] = {"file": where, "sha256": hashlib.sha256(raw).hexdigest(), "loaded_at": _now()}
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            held = {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("hypotheses", "experiments", "verdicts", "deployments", "paper_marks")}
            if any(held.values()):
                raise ValueError("the ledger is not empty (" + ", ".join(f"{n} {t}" for t, n in held.items() if n)
                                 + "): a published ledger is loaded only into an empty one, so nothing was loaded")
            n_exp = n_ver = 0
            for n, record in records:
                h, verdict = record["hypothesis"], record["verdict"]
                try:
                    self.conn.execute(
                        "INSERT INTO hypotheses (id, created_at, source, family, market_type, title, rationale, spec, spec_key) VALUES (?,?,?,?,?,?,?,?,?)",
                        (int(h["id"]), h["created_at"], h["source"], h["family"], h["market_type"], h["title"], h["rationale"], _j(h["spec"]), _j(h["spec"])))
                    ran_by = (verdict or {}).get("created_at") or h["created_at"]
                    for e in record["experiments"]:
                        self.conn.execute(
                            "INSERT INTO experiments (id, hypothesis_id, created_at, engine, fidelity, strategy, params, instruments, interval, start, end, status,"
                            " error, metrics_full, metrics_train, metrics_test, costs, n_trades, data_manifests, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (int(e["id"]), int(h["id"]), ran_by, e["engine"], e["fidelity"], e["strategy"], _j(e["params"]), _j(e["instruments"]), e["interval"],
                             e["start"], e["end"], e["status"], e["error"], _j(e["metrics_full"]), _j(e["metrics_train"]), _j(e["metrics_test"]),
                             _j(e["costs"]), int(e["n_trades"]), _j(e.get("data_manifests") or []), _j(e.get("meta") or {})))
                        n_exp += 1
                    if verdict is not None:
                        if verdict["verdict"] not in VERDICTS:
                            raise ValueError(f"verdict must be one of {VERDICTS}")
                        self.conn.execute(
                            "INSERT INTO verdicts (hypothesis_id, created_at, verdict, reason, best_experiment_id, n_trials, deflated_sharpe, details) VALUES (?,?,?,?,?,?,?,?)",
                            (int(h["id"]), verdict["created_at"], verdict["verdict"], verdict["reason"], verdict["best_experiment_id"], int(verdict["n_trials"]),
                             verdict["deflated_sharpe"], _j(verdict["details"])))
                        n_ver += 1
                except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as exc:
                    raise ValueError(f"{path.name} line {n} cannot be loaded ({type(exc).__name__}: {exc}): nothing was loaded") from None
            one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
            info.update(ideas=len(records), experiments=n_exp, verdicts=n_ver, max_hypothesis_id=one("SELECT MAX(id) FROM hypotheses"),
                        max_experiment_id=one("SELECT COALESCE(MAX(id), 0) FROM experiments"), max_verdict_id=one("SELECT COALESCE(MAX(id), 0) FROM verdicts"))
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS {SEED_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self.conn.execute(f"DELETE FROM {SEED_TABLE}")
            self.conn.executemany(f"INSERT INTO {SEED_TABLE} (key, value) VALUES (?, ?)", [(k, str(v)) for k, v in info.items()])
        return info

    def seed_info(self) -> dict[str, Any] | None:
        """The seed record when this ledger was started from a published export (`import_jsonl`), else None."""
        return read_seed(self.conn)

    def ledger_state(self) -> dict[str, Any]:
        return describe_ledger(self.conn)

    def imported(self, hypothesis_id: int) -> bool:
        """Whether the idea was loaded from the published ledger (not proposed on this machine)."""
        seed = self.seed_info()
        return bool(seed) and int(hypothesis_id) <= seed["max_hypothesis_id"]

    def imported_experiment(self, experiment_id: int | None) -> bool:
        """Whether the experiment was loaded from the published ledger, so carries no holdout record or code path."""
        seed = self.seed_info()
        return bool(seed) and experiment_id is not None and int(experiment_id) <= seed["max_experiment_id"]
