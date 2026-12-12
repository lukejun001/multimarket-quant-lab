"""One-way backup of the local experiment ledger to a hosted Turso (libSQL) database over its plain HTTP API.

The local SQLite file stays the source of truth; the remote is a mirror that is safe to lose and rebuild. Design:

  * Only `requests` is used: `POST {base}/v2/pipeline` with `execute` statements and a final `close`. No explicit
    transactions are used (the docs give a 5 s transaction window and do not say `BEGIN..COMMIT` may share one body);
    every statement is an idempotent upsert / delete, so a half-applied request is simply resent next time.
  * Change detection: a small local state file keeps a content hash per (table, id). A sync upserts rows whose hash is
    new or changed and deletes remote rows that no longer exist locally. Rows are marked synced only after the remote
    confirmed the request that carried them, so a failure mid-way resumes cleanly.
  * Self-healing: remote `count(*)` is compared with what the state file believes was sent; on a mismatch (remote
    recreated, rows lost or added by hand) the remote ids are listed and the difference is resent / deleted.
  * The ledger is opened read-only and only briefly (one read transaction for the snapshot, then short reads per
    chunk), so the lab can keep writing and nothing here holds a lock across a network call.
  * The auth token is only ever put in the Authorization header and scrubbed from every message raised or returned.

`sync_quietly()` never raises and is what a scheduler should call; `main()` backs `python -m mqlab sync`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import requests

from mqlab.http import USER_AGENT
from mqlab.paths import data_dir, load_env

ENV_URL = "TURSO_DATABASE_URL"
ENV_TOKEN = "TURSO_AUTH_TOKEN"
MAX_REQUEST_BYTES = 1_000_000     # the docs state no body limit; stay conservative
MAX_REQUEST_ROWS = 200
DELETE_IDS_PER_STMT = 100
MASS_DELETE_ROWS = 20             # deleting more rows than this AND over half a mirrored table needs --allow-deletes
_RETRY_STATUS = {429, 500, 502, 503, 504}
_FLOAT_MAX = 1.7976931348623157e308


class LedgerSyncError(RuntimeError):
    """Any failure of a sync; the message never contains the auth token."""


# ---- settings ---------------------------------------------------------------------------------------------
def _normalise_url(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)                                   # drops any ?authToken=... query a libsql URL may carry
    return f"https://{parts.netloc}" if parts.netloc else ""


def _settings(url: str | None = None, token: str | None = None) -> tuple[str, str] | None:
    load_env()
    url = _normalise_url(url if url is not None else os.environ.get(ENV_URL, ""))
    token = (token if token is not None else os.environ.get(ENV_TOKEN, "")).strip()
    return (url, token) if url and token else None


def configured() -> bool:
    return _settings() is not None


def _scrub(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token else text


# ---- value encoding ---------------------------------------------------------------------------------------
def encode_value(v: Any) -> dict[str, Any]:
    if v is None:
        return {"type": "null"}
    if isinstance(v, bool):
        return {"type": "integer", "value": str(int(v))}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}        # always a string, so 64-bit values survive JSON
    if isinstance(v, float):
        if math.isnan(v):
            return {"type": "null"}                        # SQLite stores NaN as NULL anyway
        if math.isinf(v):
            v = _FLOAT_MAX if v > 0 else -_FLOAT_MAX       # JSON cannot carry inf; clamp to the largest finite double
        return {"type": "float", "value": v}
    if isinstance(v, (bytes, bytearray, memoryview)):
        return {"type": "blob", "base64": base64.b64encode(bytes(v)).decode("ascii")}
    return {"type": "text", "value": str(v)}


def decode_value(d: dict[str, Any]) -> Any:
    t = d.get("type")
    if t == "null":
        return None
    if t == "integer":
        return int(d["value"])
    if t == "float":
        return float(d["value"])
    if t == "blob":
        return base64.b64decode(d.get("base64", ""))
    return d.get("value")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _row_hash(cols: tuple[str, ...], row: tuple) -> str:
    return hashlib.sha256(repr((cols, tuple(row))).encode("utf-8", "replace")).hexdigest()


# ---- remote -----------------------------------------------------------------------------------------------
class _Remote:
    def __init__(self, base: str, token: str, session: Any, retries: int, sleep: Callable[[float], None], timeout: tuple[float, float]):
        self.url, self.token, self.session = base + "/v2/pipeline", token, session
        self.retries, self.sleep, self.timeout = retries, sleep, timeout
        self.requests_sent = 0

    def _fail(self, msg: str) -> LedgerSyncError:
        return LedgerSyncError(_scrub(msg, self.token))

    def _post(self, reqs: list[dict[str, Any]]) -> dict[str, Any]:
        last = "no attempt made"
        for attempt in range(self.retries + 1):
            self.requests_sent += 1
            try:
                resp = self.session.post(self.url, json={"requests": reqs}, headers={"Authorization": f"Bearer {self.token}"}, timeout=self.timeout)
            except requests.RequestException as exc:
                last = f"network error ({type(exc).__name__})"      # the exception text is dropped on purpose
            else:
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                    except ValueError:
                        raise self._fail("remote returned invalid JSON") from None
                    if not isinstance(body, dict):
                        raise self._fail("remote returned an unexpected response")
                    return body
                if resp.status_code not in _RETRY_STATUS:
                    raise self._fail(f"HTTP {resp.status_code}: {(resp.text or '')[:200]}")
                last = f"HTTP {resp.status_code}"
            if attempt < self.retries:
                self.sleep(min(2.0 ** attempt, 15.0))
        raise self._fail(f"{last} after {self.retries + 1} attempts")

    @staticmethod
    def _message(err: Any) -> str:
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or err)
        return str(err)

    def run(self, stmts: list[tuple[str, list[Any]]], tolerate_first: bool = False) -> list[list[list[Any]]]:
        """Execute statements in one pipeline; returns decoded rows per statement. Any error result raises."""
        reqs: list[dict[str, Any]] = [{"type": "execute", "stmt": {"sql": s, "args": [encode_value(a) for a in args]}} for s, args in stmts]
        reqs.append({"type": "close"})
        return self.run_raw(reqs, len(stmts), tolerate_first)

    def run_raw(self, reqs: list[dict[str, Any]], n: int, tolerate_first: bool = False) -> list[list[list[Any]]]:
        body = self._post(reqs)
        if "results" not in body:
            raise self._fail(f"API error: {self._message(body.get('error') or body)}"[:300])
        results = body["results"]
        out: list[list[list[Any]]] = []
        for i in range(n):
            r = results[i] if i < len(results) else {"type": "error", "error": "missing result"}
            if r.get("type") == "error":
                if tolerate_first and i == 0:
                    out.append([])
                    continue
                raise self._fail(f"API error: {self._message(r.get('error'))}"[:300])
            res = (r.get("response") or {}).get("result") or {}
            out.append([[decode_value(c) for c in row] for row in res.get("rows") or []])
        return out


# ---- local state file ---------------------------------------------------------------------------------------
class _State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.executescript("CREATE TABLE IF NOT EXISTS synced (tbl TEXT NOT NULL, id INTEGER NOT NULL, hash TEXT NOT NULL, PRIMARY KEY (tbl, id));"
                                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);")

    def load(self, table: str) -> dict[int, str]:
        return {int(i): h for i, h in self.conn.execute("SELECT id, hash FROM synced WHERE tbl = ?", (table,))}

    def mark(self, table: str, items: list[tuple[int, str]]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO synced (tbl, id, hash) VALUES (?,?,?)", [(table, i, h) for i, h in items])
        self.conn.commit()

    def forget(self, table: str, ids: list[int]) -> None:
        self.conn.executemany("DELETE FROM synced WHERE tbl = ? AND id = ?", [(table, i) for i in ids])
        self.conn.commit()

    def clear(self, table: str | None = None) -> None:
        self.conn.execute("DELETE FROM synced" + (" WHERE tbl = ?" if table else ""), (table,) if table else ())
        self.conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, value))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


# ---- local ledger (read-only) -------------------------------------------------------------------------------
def _open_ro(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise LedgerSyncError("ledger file not found")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30, isolation_level=None)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    return conn


def _snapshot(path: Path) -> dict[str, Any]:
    """Schema plus {table: {id: hash}} from one read transaction; the connection is closed before any network use."""
    conn = _open_ro(path)
    try:
        conn.execute("BEGIN")
        tables: dict[str, dict[str, Any]] = {}
        skipped: list[str] = []
        for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY rowid").fetchall():
            if sql.lstrip()[:20].upper().startswith("CREATE VIRTUAL"):
                skipped.append(name)
                continue
            info = conn.execute(f"PRAGMA table_info({_q(name)})").fetchall()      # cid, name, type, notnull, dflt, pk
            pks = [c for c in info if c[5] > 0]
            if len(pks) != 1:
                skipped.append(name)
                continue
            cols = tuple(c[1] for c in info)
            pk_i = cols.index(pks[0][1])
            hashes = {int(row[pk_i]): _row_hash(cols, row) for row in conn.execute(f"SELECT * FROM {_q(name)}")}
            tables[name] = {"sql": sql, "info": info, "cols": cols, "pk": pks[0][1], "hashes": hashes}
        indexes = [(n, t, s) for n, t, s in conn.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY rowid")
                   if t in tables]
        conn.execute("ROLLBACK")
    finally:
        conn.close()
    return {"tables": tables, "indexes": indexes, "skipped": skipped}


# ---- schema mirror ------------------------------------------------------------------------------------------
def _ensure_schema(remote: _Remote, snap: dict[str, Any]) -> None:
    existing = {n for _, n in remote.run([("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'", [])])[0]}
    ddl: list[tuple[str, list[Any]]] = [(t["sql"], []) for n, t in snap["tables"].items() if n not in existing]
    ddl += [(s, []) for n, _, s in snap["indexes"] if n not in existing]
    present = [n for n in snap["tables"] if n in existing]
    if present:
        rows = remote.run([("SELECT name FROM pragma_table_info(?)", [n]) for n in present])
        for n, r in zip(present, rows):
            have = {c[0] for c in r}
            for _, cname, ctype, _nn, dflt, pk in snap["tables"][n]["info"]:
                if cname not in have and not pk:
                    ddl.append((f"ALTER TABLE {_q(n)} ADD COLUMN {_q(cname)} {ctype or ''}" + (f" DEFAULT {dflt}" if dflt is not None else ""), []))
    if ddl:
        remote.run(ddl)


def _remote_counts(remote: _Remote, tables: list[str]) -> dict[str, int]:
    if not tables:
        return {}
    rows = remote.run([(f"SELECT count(*) FROM {_q(t)}", []) for t in tables])
    return {t: int(r[0][0]) for t, r in zip(tables, rows)}


# ---- the sync -----------------------------------------------------------------------------------------------
def _chunks(items: list[tuple[str, list[Any], int, Any]], max_bytes: int, max_rows: int):
    """Group (sql, args, size, tag) items by row count and payload bytes; an oversized item travels alone."""
    cur: list[Any] = []
    size = 0
    for it in items:
        if cur and (len(cur) >= max_rows or size + it[2] > max_bytes):
            yield cur
            cur, size = [], 0
        cur.append(it)
        size += it[2]
    if cur:
        yield cur


def _stmt_size(sql: str, args: list[dict[str, Any]]) -> int:
    return len(json.dumps({"type": "execute", "stmt": {"sql": sql, "args": args}}, separators=(",", ":")))


def sync(db_path: str | Path | None = None, state_path: str | Path | None = None, *, url: str | None = None, token: str | None = None,
         full: bool = False, max_bytes: int = MAX_REQUEST_BYTES, max_rows: int = MAX_REQUEST_ROWS, retries: int = 3,
         deadline_s: float = 600.0, session: Any = None, sleep: Callable[[float], None] = time.sleep,
         allow_mass_delete: bool = False) -> dict[str, Any]:
    """Mirror the ledger to the remote. Returns a summary dict; raises LedgerSyncError on failure (see sync_quietly)."""
    settings = _settings(url, token)
    if settings is None:
        return {"skipped": "not configured"}
    base, tok = settings
    t0 = time.monotonic()
    db_path = Path(db_path) if db_path else data_dir() / "experiments.sqlite"
    state = _State(Path(state_path) if state_path else data_dir() / "ledger_sync_state.sqlite")
    try:
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": USER_AGENT})
        remote = _Remote(base, tok, session, retries, sleep, (10.0, 60.0))
        if full:
            state.clear()
        snap = _snapshot(db_path)
        tables: dict[str, Any] = snap["tables"]
        _ensure_schema(remote, snap)
        counts = _remote_counts(remote, list(tables))
        summary_tables: dict[str, dict[str, Any]] = {}
        row_statements = 0
        src: sqlite3.Connection | None = None
        for name, t in tables.items():
            local: dict[int, str] = t["hashes"]
            synced = state.load(name)
            extras: set[int] = set()
            if counts[name] != len(synced) or full:        # remote differs from what we believe we sent: reconcile by id
                remote_ids = {int(r[0]) for r in remote.run([(f"SELECT {_q(t['pk'])} FROM {_q(name)}", [])])[0]}
                state.forget(name, [i for i in synced if i not in remote_ids])
                synced = {i: h for i, h in synced.items() if i in remote_ids}
                extras = remote_ids - set(local)
            gone = sorted(({i for i in synced if i not in local}) | extras)
            if not allow_mass_delete and len(gone) > MASS_DELETE_ROWS and len(gone) > 0.5 * max(counts[name], len(synced)):
                # the ledger only grows; losing most of a table means this is some other ledger (a test's, a fresh folder's)
                raise LedgerSyncError(f"refusing to delete {len(gone)} of the {counts[name]} mirrored rows of {name}: the local ledger "
                                      "looks like a different one. Nothing was changed. If it is meant, run: python -m mqlab sync --allow-deletes")
            changed = sorted(i for i, h in local.items() if synced.get(i) != h)
            pk, cols = t["pk"], t["cols"]
            deleted = upserted = 0
            items: list[tuple[str, list[Any], int, Any]] = []
            for k in range(0, len(gone), DELETE_IDS_PER_STMT):
                ids = gone[k:k + DELETE_IDS_PER_STMT]
                args = [encode_value(i) for i in ids]
                sql = f"DELETE FROM {_q(name)} WHERE {_q(pk)} IN ({','.join('?' * len(ids))})"
                items.append((sql, args, _stmt_size(sql, args), ("del", ids)))
            if changed:
                src = src or _open_ro(db_path)                 # autocommit reads: no lock is held while talking to the network
                sql = (f"INSERT INTO {_q(name)} ({','.join(map(_q, cols))}) VALUES ({','.join('?' * len(cols))})"
                       f" ON CONFLICT({_q(pk)}) DO UPDATE SET " + ",".join(f"{_q(c)} = excluded.{_q(c)}" for c in cols if c != pk))
                if len(cols) == 1:
                    sql = sql.split(" ON CONFLICT")[0] + f" ON CONFLICT({_q(pk)}) DO NOTHING"
                pk_i = cols.index(pk)
                for k in range(0, len(changed), 50):
                    ids = changed[k:k + 50]
                    rows = src.execute(f"SELECT * FROM {_q(name)} WHERE {_q(pk)} IN ({','.join('?' * len(ids))})", ids).fetchall()
                    for row in rows:
                        args = [encode_value(v) for v in row]
                        items.append((sql, args, _stmt_size(sql, args), ("up", int(row[pk_i]), _row_hash(cols, row))))
            for chunk in _chunks(items, max_bytes, max_rows):
                if time.monotonic() - t0 > deadline_s:
                    raise LedgerSyncError("time budget exhausted; will resume next run")
                # foreign keys off so replacing/deleting parents never trips on children; a server that rejects the pragma is tolerated
                reqs: list[dict[str, Any]] = [{"type": "execute", "stmt": {"sql": "PRAGMA foreign_keys = OFF"}}]
                reqs += [{"type": "execute", "stmt": {"sql": s, "args": a}} for s, a, _, _ in chunk] + [{"type": "close"}]
                remote.run_raw(reqs, len(chunk) + 1, tolerate_first=True)
                row_statements += len(chunk)
                ups = [(tag[1], tag[2]) for _, _, _, tag in chunk if tag[0] == "up"]
                dels = [i for _, _, _, tag in chunk if tag[0] == "del" for i in tag[1]]
                if ups:
                    state.mark(name, ups)
                    upserted += len(ups)
                if dels:
                    state.forget(name, dels)
                    deleted += len(dels)
            summary_tables[name] = {"upserted": upserted, "deleted": deleted, "local": len(local)}
        if src is not None:
            src.close()
        final = _remote_counts(remote, list(tables))
        ok = True
        for name in tables:
            summary_tables[name]["remote"] = final[name]
            summary_tables[name]["ok"] = final[name] == summary_tables[name]["local"]
            ok = ok and summary_tables[name]["ok"]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state.set_meta("last_sync", now)
        state.set_meta("last_ok", "1" if ok else "0")
        return {"ok": ok, "seconds": round(time.monotonic() - t0, 2), "tables": summary_tables, "row_statements": row_statements,
                "requests": remote.requests_sent, "skipped_tables": snap["skipped"], "last_sync": now}
    except LedgerSyncError:
        raise
    except Exception as exc:                                  # sqlite / unexpected: keep the message token-free
        raise LedgerSyncError(_scrub(f"{type(exc).__name__}: {exc}", tok)[:300]) from None
    finally:
        state.close()


def sync_quietly(**kwargs: Any) -> dict[str, Any]:
    """Never raises: `{"ok": False, "error": ...}` on any failure. This is what the scheduler calls."""
    tok = None
    try:
        s = _settings(kwargs.get("url"), kwargs.get("token"))
        tok = s[1] if s else None
        return sync(**kwargs)
    except BaseException as exc:                              # noqa: BLE001 - the lab must never be broken by the mirror
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return {"ok": False, "error": _scrub(f"{type(exc).__name__}: {exc}", tok)[:200]}


def status(db_path: str | Path | None = None, state_path: str | Path | None = None, *, url: str | None = None, token: str | None = None,
           session: Any = None, retries: int = 1, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Configured?, local vs remote row counts and last sync time. Transfers no rows."""
    settings = _settings(url, token)
    out: dict[str, Any] = {"configured": settings is not None}
    db_path = Path(db_path) if db_path else data_dir() / "experiments.sqlite"
    conn = _open_ro(db_path)
    try:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY rowid")]
        out["local"] = {n: conn.execute(f"SELECT count(*) FROM {_q(n)}").fetchone()[0] for n in names}
    finally:
        conn.close()
    sp = Path(state_path) if state_path else data_dir() / "ledger_sync_state.sqlite"
    out["last_sync"] = None
    if sp.is_file():
        st = _State(sp)
        out["last_sync"] = st.get_meta("last_sync")
        st.close()
    if settings:
        base, tok = settings
        try:
            sess = session or requests.Session()
            if session is None:
                sess.headers.update({"User-Agent": USER_AGENT})
            remote = _Remote(base, tok, sess, retries, sleep, (10.0, 30.0))
            have = {n for _, n in remote.run([("SELECT type, name FROM sqlite_master WHERE type = 'table'", [])])[0]}
            counts = _remote_counts(remote, [n for n in names if n in have])
            out["remote"] = {n: counts.get(n) for n in names}
        except LedgerSyncError as exc:
            out["remote_error"] = str(exc)[:200]
    return out


def _print_summary(res: dict[str, Any]) -> None:
    if "skipped" in res:
        print(f"ledger sync skipped: {res['skipped']}")
        return
    if not res.get("ok"):
        print(f"ledger sync FAILED: {res.get('error', 'remote and local counts differ')}")
    else:
        print(f"ledger sync ok in {res['seconds']}s ({res['row_statements']} row statements, {res['requests']} requests)")
    for name, t in (res.get("tables") or {}).items():
        print(f"  {name:<12} +{t['upserted']} -{t['deleted']}  local {t['local']}  remote {t['remote']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mqlab sync", description="Mirror the local experiment ledger to Turso (one way).")
    ap.add_argument("--status", action="store_true", help="show configuration, local vs remote counts and last sync; transfer nothing")
    ap.add_argument("--full", action="store_true", help="forget the sync state and resend every row")
    ap.add_argument("--allow-deletes", action="store_true", help="let a sync remove most of a mirrored table (normally refused: the ledger only grows)")
    args = ap.parse_args(argv)
    if args.status:
        try:
            st = status()
        except LedgerSyncError as exc:
            print(f"ledger sync status failed: {exc}")
            return 1
        print(f"configured: {st['configured']}   last sync: {st['last_sync'] or 'never'}")
        for n, c in st["local"].items():
            print(f"  {n:<12} local {c}  remote {(st.get('remote') or {}).get(n, '-')}")
        if "remote_error" in st:
            print(f"  remote unreachable: {st['remote_error']}")
            return 1
        return 0
    res = sync_quietly(full=args.full, allow_mass_delete=args.allow_deletes)
    _print_summary(res)
    return 0 if res.get("skipped") or res.get("ok") else 1
