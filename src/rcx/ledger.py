"""Local computational ledger (SQLite).

Provider-reported numbers (balance, burn rate, active assignments from
`colab usage`) are stored with source='provider'. Everything rcx derives
(per-job consumption, monthly totals) is an estimate and labelled as such.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from rcx import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_samples(
  ts REAL, account TEXT, balance REAL, rate_hourly REAL, assignments INTEGER, source TEXT);
CREATE INDEX IF NOT EXISTS usage_acct_ts ON usage_samples(account, ts);
CREATE TABLE IF NOT EXISTS rate_observations(
  ts REAL, account TEXT, accelerator TEXT, shape TEXT, rate_hourly REAL, method TEXT);
CREATE TABLE IF NOT EXISTS availability(
  ts REAL, account TEXT, accelerator TEXT, ok INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS gpu_observations(
  ts REAL, account TEXT, accelerator TEXT, gpu_name TEXT, mem_mb INTEGER, driver TEXT, cuda TEXT);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, created REAL, updated REAL, state TEXT, account TEXT, target TEXT,
  accelerator TEXT, session TEXT, repo TEXT, snapshot_hash TEXT, est_cu REAL, budget_cu REAL,
  max_hours REAL, approval TEXT, pid INTEGER, spec TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS grant_usage(ts REAL, grant_id TEXT, jobs INTEGER, cu REAL);
CREATE TABLE IF NOT EXISTS runtimes(
  account TEXT, session TEXT, accelerator TEXT, endpoint TEXT, job_id TEXT, source TEXT,
  created REAL, stopped REAL, rate_hourly REAL, rate_source TEXT, est_cu REAL,
  PRIMARY KEY(account, session, created));
CREATE TABLE IF NOT EXISTS events(
  ts REAL, level TEXT, job_id TEXT, account TEXT, kind TEXT, message TEXT, data TEXT);
"""


_INIT_PATHS: set[str] = set()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    paths.STATE.mkdir(parents=True, exist_ok=True)
    key = str(paths.LEDGER)
    need_init = key not in _INIT_PATHS or not paths.LEDGER.exists()
    con = sqlite3.connect(paths.LEDGER, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        if need_init:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)
            _INIT_PATHS.add(key)
        yield con
        con.commit()
    finally:
        con.close()


def event(kind: str, message: str, *, level: str = "info", job_id: str | None = None,
          account: str | None = None, data: Any = None) -> None:
    with connect() as con:
        con.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                    (time.time(), level, job_id, account, kind, message,
                     json.dumps(data, default=str) if data is not None else None))


def record_usage(account: str, balance: float, rate: float, assignments: int) -> None:
    with connect() as con:
        con.execute("INSERT INTO usage_samples VALUES(?,?,?,?,?,?)",
                    (time.time(), account, balance, rate, assignments, "provider"))


def last_usage(account: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute("SELECT * FROM usage_samples WHERE account=? ORDER BY ts DESC LIMIT 1",
                           (account,)).fetchone()


def usage_history(account: str, since: float) -> list[sqlite3.Row]:
    with connect() as con:
        return con.execute("SELECT * FROM usage_samples WHERE account=? AND ts>=? ORDER BY ts",
                           (account, since)).fetchall()


def record_rate(account: str, accelerator: str, shape: str, rate: float, method: str) -> None:
    with connect() as con:
        con.execute("INSERT INTO rate_observations VALUES(?,?,?,?,?,?)",
                    (time.time(), account, accelerator.upper(), shape, rate, method))


def observed_rate(accelerator: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute(
            "SELECT * FROM rate_observations WHERE accelerator=? ORDER BY ts DESC LIMIT 1",
            (accelerator.upper(),)).fetchone()


def record_availability(account: str, accelerator: str, ok: bool, detail: str = "") -> None:
    with connect() as con:
        con.execute("INSERT INTO availability VALUES(?,?,?,?,?)",
                    (time.time(), account, accelerator.upper(), int(ok), detail[:500]))


def last_availability(account: str, accelerator: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute(
            "SELECT * FROM availability WHERE account=? AND accelerator=? ORDER BY ts DESC LIMIT 1",
            (account, accelerator.upper())).fetchone()


def availability_streak(account: str, accelerator: str, hours: float = 24) -> dict:
    """Consecutive most-recent allocation outcomes of one kind within `hours`: {'ok', 'count', 'since'}."""
    with connect() as con:
        rows = con.execute("SELECT ts, ok FROM availability WHERE account=? AND accelerator=? AND ts>=? "
                           "ORDER BY ts DESC", (account, accelerator.upper(), time.time() - hours * 3600)).fetchall()
    if not rows:
        return {"ok": None, "count": 0, "since": None}
    n = 0
    for r in rows:
        if r["ok"] != rows[0]["ok"]:
            break
        n += 1
    return {"ok": bool(rows[0]["ok"]), "count": n, "since": rows[n - 1]["ts"]}


def record_gpu(account: str, accelerator: str, gpu: dict) -> None:
    with connect() as con:
        con.execute("INSERT INTO gpu_observations VALUES(?,?,?,?,?,?,?)",
                    (time.time(), account, accelerator.upper(), gpu.get("name"),
                     gpu.get("memory_total_mb"), gpu.get("driver"), gpu.get("cuda")))


def observed_gpu(accelerator: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute("SELECT * FROM gpu_observations WHERE accelerator=? ORDER BY ts DESC LIMIT 1",
                           (accelerator.upper(),)).fetchone()


# ----------------------------------------------------------------- jobs ----

JOB_COLUMNS = ("id", "created", "updated", "state", "account", "target", "accelerator", "session",
               "repo", "snapshot_hash", "est_cu", "budget_cu", "max_hours", "approval", "pid",
               "spec", "result")


def upsert_job(job: dict[str, Any]) -> None:
    row = {k: job.get(k) for k in JOB_COLUMNS}
    row["updated"] = time.time()
    for k in ("spec", "result", "approval"):
        if row[k] is not None and not isinstance(row[k], str):
            row[k] = json.dumps(row[k], default=str)
    with connect() as con:
        con.execute(
            f"INSERT INTO jobs({','.join(JOB_COLUMNS)}) VALUES({','.join('?' * len(JOB_COLUMNS))}) "
            f"ON CONFLICT(id) DO UPDATE SET "
            + ",".join(f"{k}=excluded.{k}" for k in JOB_COLUMNS if k not in ("id", "created")),
            tuple(row[k] for k in JOB_COLUMNS))


def update_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated"] = time.time()
    for k in ("spec", "result", "approval"):
        if k in fields and fields[k] is not None and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], default=str)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {','.join(f'{k}=?' for k in fields)} WHERE id=?",
                    (*fields.values(), job_id))


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute("SELECT * FROM jobs WHERE id=? OR id LIKE ? ORDER BY created DESC LIMIT 1",
                          (job_id, f"%{job_id}")).fetchone()
    return _job_dict(row) if row else None


def list_jobs(states: tuple[str, ...] | None = None, limit: int = 50) -> list[dict[str, Any]]:
    with connect() as con:
        if states:
            rows = con.execute(
                f"SELECT * FROM jobs WHERE state IN ({','.join('?' * len(states))}) "
                "ORDER BY created DESC LIMIT ?", (*states, limit)).fetchall()
        else:
            rows = con.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    return [_job_dict(r) for r in rows]


def _job_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in ("spec", "result", "approval"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except (TypeError, json.JSONDecodeError):
                pass
    return d


# ------------------------------------------------------------- runtimes ----

def runtime_started(account: str, session: str, accelerator: str, job_id: str | None, source: str,
                    rate: float | None = None, rate_source: str | None = None,
                    endpoint: str | None = None, created: float | None = None) -> float:
    created = created or time.time()
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO runtimes VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (account, session, accelerator.upper(), endpoint, job_id, source, created,
                     None, rate, rate_source, None))
    return created


def runtime_update(account: str, session: str, **fields: Any) -> None:
    if not fields:
        return
    with connect() as con:
        con.execute(f"UPDATE runtimes SET {','.join(f'{k}=?' for k in fields)} "
                    "WHERE account=? AND session=? AND stopped IS NULL",
                    (*fields.values(), account, session))


def runtime_stopped(account: str, session: str) -> None:
    now = time.time()
    with connect() as con:
        rows = con.execute("SELECT * FROM runtimes WHERE account=? AND session=? AND stopped IS NULL",
                           (account, session)).fetchall()
        for r in rows:
            est = (r["rate_hourly"] or 0) * (now - r["created"]) / 3600
            con.execute("UPDATE runtimes SET stopped=?, est_cu=? WHERE account=? AND session=? AND created=?",
                        (now, est, account, session, r["created"]))


def open_runtimes(account: str | None = None) -> list[sqlite3.Row]:
    with connect() as con:
        if account:
            return con.execute("SELECT * FROM runtimes WHERE stopped IS NULL AND account=?",
                               (account,)).fetchall()
        return con.execute("SELECT * FROM runtimes WHERE stopped IS NULL").fetchall()


def month_start(ts: float | None = None) -> float:
    d = datetime.fromtimestamp(ts or time.time())
    return datetime(d.year, d.month, 1).timestamp()


def estimated_month_cu(account: str) -> float:
    """Locally estimated CU consumed this calendar month (closed + open runtimes)."""
    start, now = month_start(), time.time()
    total = 0.0
    with connect() as con:
        rows = con.execute("SELECT * FROM runtimes WHERE account=? AND (stopped IS NULL OR stopped>=?)",
                           (account, start)).fetchall()
    for r in rows:
        begin = max(r["created"], start)
        end = r["stopped"] or now
        total += (r["rate_hourly"] or 0) * max(0.0, end - begin) / 3600
    return total


def record_grant_use(grant_id: str, jobs: int, cu: float) -> None:
    with connect() as con:
        con.execute("INSERT INTO grant_usage VALUES(?,?,?,?)", (time.time(), grant_id, int(jobs), float(cu)))


def grant_used(grant_id: str) -> tuple[int, float]:
    """Consumption of a grant according to the append-only ledger (defeats rolled-back grant files)."""
    with connect() as con:
        r = con.execute("SELECT COALESCE(SUM(jobs),0) j, COALESCE(SUM(cu),0) c FROM grant_usage WHERE grant_id=?",
                        (grant_id,)).fetchone()
    return int(r["j"]), float(r["c"])
