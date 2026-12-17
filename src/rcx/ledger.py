"""Local computational ledger (SQLite, WAL mode).

Provider-reported numbers (balance, burn rate, active assignments from
`colab usage`) are stored with source='provider'. Everything rcx derives
(per-job consumption, monthly totals) is an estimate and labelled as such.

All schema extensions are strictly additive (`CREATE TABLE IF NOT EXISTS` and
`CREATE INDEX IF NOT EXISTS`) so older rcx versions continue reading newer ledgers.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from rcx import paths, util

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_samples(
  ts REAL, account TEXT, balance REAL, rate_hourly REAL, assignments INTEGER, source TEXT);
CREATE INDEX IF NOT EXISTS usage_acct_ts ON usage_samples(account, ts);
CREATE TABLE IF NOT EXISTS rate_observations(
  ts REAL, account TEXT, accelerator TEXT, shape TEXT, rate_hourly REAL, method TEXT);
CREATE TABLE IF NOT EXISTS availability(
  ts REAL, account TEXT, accelerator TEXT, ok INTEGER, detail TEXT);
CREATE INDEX IF NOT EXISTS avail_acct_acc_ts ON availability(account, accelerator, ts);
CREATE TABLE IF NOT EXISTS gpu_observations(
  ts REAL, account TEXT, accelerator TEXT, gpu_name TEXT, mem_mb INTEGER, driver TEXT, cuda TEXT);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, created REAL, updated REAL, state TEXT, account TEXT, target TEXT,
  accelerator TEXT, session TEXT, repo TEXT, snapshot_hash TEXT, est_cu REAL, budget_cu REAL,
  max_hours REAL, approval TEXT, pid INTEGER, spec TEXT, result TEXT);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
CREATE TABLE IF NOT EXISTS grant_usage(ts REAL, grant_id TEXT, jobs INTEGER, cu REAL);
CREATE TABLE IF NOT EXISTS runtimes(
  account TEXT, session TEXT, accelerator TEXT, endpoint TEXT, job_id TEXT, source TEXT,
  created REAL, stopped REAL, rate_hourly REAL, rate_source TEXT, est_cu REAL,
  PRIMARY KEY(account, session, created));
CREATE INDEX IF NOT EXISTS runtimes_open ON runtimes(account, stopped);
CREATE TABLE IF NOT EXISTS events(
  ts REAL, level TEXT, job_id TEXT, account TEXT, kind TEXT, message TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS reservations(
  id TEXT PRIMARY KEY, job_id TEXT, account TEXT, accelerator TEXT, reserved_cu REAL,
  slots INTEGER, state TEXT, created REAL, expires REAL, updated REAL);
CREATE INDEX IF NOT EXISTS res_acct_state ON reservations(account, state);
CREATE INDEX IF NOT EXISTS res_job ON reservations(job_id);
CREATE TABLE IF NOT EXISTS queue(
  job_id TEXT PRIMARY KEY, account TEXT, provider TEXT, accelerator TEXT, priority INTEGER,
  state TEXT, created REAL, not_before REAL, attempts INTEGER, claimed_by INTEGER,
  claimed_at REAL, reason TEXT, metadata TEXT);
CREATE INDEX IF NOT EXISTS queue_state_prio ON queue(state, priority, created);
CREATE TABLE IF NOT EXISTS circuit_breakers(
  scope_key TEXT PRIMARY KEY, account TEXT, accelerator TEXT, state TEXT,
  failure_count INTEGER, last_failure_kind TEXT, last_failure_detail TEXT,
  opened_at REAL, open_until REAL, updated REAL);
CREATE TABLE IF NOT EXISTS account_health(
  account TEXT PRIMARY KEY, provider TEXT, health TEXT, auth_ok INTEGER, auth_detail TEXT,
  balance REAL, rate_hourly REAL, assignments INTEGER, eligible_json TEXT,
  ineligible_json TEXT, last_sync REAL, last_error TEXT, failure_kind TEXT);
CREATE TABLE IF NOT EXISTS availability_cache(
  account TEXT, accelerator TEXT, status TEXT, failure_kind TEXT, detail TEXT,
  observed_at REAL, expires_at REAL, PRIMARY KEY(account, accelerator));
CREATE TABLE IF NOT EXISTS scheduling_decisions(
  id TEXT PRIMARY KEY, ts REAL, job_id TEXT, mode TEXT, target TEXT,
  selected_account TEXT, selected_accelerator TEXT, payload TEXT);
CREATE INDEX IF NOT EXISTS sched_ts ON scheduling_decisions(ts);
"""

_INIT_PATHS: set[str] = set()
_INIT_LOCK = threading.Lock()

JOB_COLUMNS = ("id", "created", "updated", "state", "account", "target", "accelerator", "session",
               "repo", "snapshot_hash", "est_cu", "budget_cu", "max_hours", "approval", "pid",
               "spec", "result")
_JOB_COLUMN_SET = frozenset(JOB_COLUMNS)
_RUNTIME_UPDATABLE = frozenset({"accelerator", "endpoint", "job_id", "stopped", "rate_hourly",
                                "rate_source", "est_cu"})


def _ensure_init(con: sqlite3.Connection, key: str) -> None:
    if key in _INIT_PATHS and paths.LEDGER.exists():
        return
    with _INIT_LOCK:
        if key in _INIT_PATHS and paths.LEDGER.exists():
            return
        for attempt in range(8):
            try:
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("PRAGMA synchronous=NORMAL")
                con.executescript(SCHEMA)
                _INIT_PATHS.add(key)
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e).lower() or attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    paths.STATE.mkdir(parents=True, exist_ok=True)
    key = str(paths.LEDGER)
    con = sqlite3.connect(paths.LEDGER, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    try:
        _ensure_init(con, key)
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """Exclusive write transaction (`BEGIN IMMEDIATE`) safe under multi-process concurrency."""
    paths.STATE.mkdir(parents=True, exist_ok=True)
    key = str(paths.LEDGER)
    con = sqlite3.connect(paths.LEDGER, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    try:
        _ensure_init(con, key)
        con.execute("BEGIN IMMEDIATE")
        yield con
        con.execute("COMMIT")
    except BaseException:
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        con.close()


def event(kind: str, message: str, *, level: str = "info", job_id: str | None = None,
          account: str | None = None, data: Any = None) -> None:
    safe_msg = util.redact_secrets(message)
    safe_data = json.dumps(util.redact_obj(data), default=str) if data is not None else None
    with connect() as con:
        con.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                    (time.time(), level, job_id, account, kind, safe_msg, safe_data))


def recent_events(*, kind: str | None = None, account: str | None = None,
                  job_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    clauses, params = [], []
    if kind:
        clauses.append("kind=?")
        params.append(kind)
    if account:
        clauses.append("account=?")
        params.append(account)
    if job_id:
        clauses.append("job_id=?")
        params.append(job_id)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    with connect() as con:
        rows = con.execute(f"SELECT * FROM events {where} ORDER BY ts DESC LIMIT ?", params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if d.get("data"):
            try:
                d["data"] = json.loads(d["data"])
            except (TypeError, json.JSONDecodeError):
                pass
        out.append(d)
    return out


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


def observed_rate(accelerator: str, *, account: str | None = None) -> sqlite3.Row | None:
    acc = accelerator.upper()
    with connect() as con:
        if account:
            row = con.execute(
                "SELECT * FROM rate_observations WHERE account=? AND accelerator=? ORDER BY ts DESC LIMIT 1",
                (account, acc)).fetchone()
            if row:
                return row
        return con.execute(
            "SELECT * FROM rate_observations WHERE accelerator=? ORDER BY ts DESC LIMIT 1",
            (acc,)).fetchone()


def record_availability(account: str, accelerator: str, ok: bool, detail: str = "") -> None:
    with connect() as con:
        con.execute("INSERT INTO availability VALUES(?,?,?,?,?)",
                    (time.time(), account, accelerator.upper(), int(ok), util.redact_secrets(detail)[:500]))


def last_availability(account: str, accelerator: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute(
            "SELECT * FROM availability WHERE account=? AND accelerator=? ORDER BY ts DESC LIMIT 1",
            (account, accelerator.upper())).fetchone()


def availability_history(account: str, accelerator: str | None = None,
                         hours: float = 24, limit: int = 100) -> list[dict[str, Any]]:
    since = time.time() - hours * 3600
    with connect() as con:
        if accelerator:
            rows = con.execute(
                "SELECT * FROM availability WHERE account=? AND accelerator=? AND ts>=? ORDER BY ts DESC LIMIT ?",
                (account, accelerator.upper(), since, int(limit))).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM availability WHERE account=? AND ts>=? ORDER BY ts DESC LIMIT ?",
                (account, since, int(limit))).fetchall()
    return [dict(r) for r in rows]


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


def availability_reliability(account: str, accelerator: str, hours: float = 72) -> dict[str, Any]:
    """Return windowed success rate and sample count for scheduling reliability scoring."""
    since = time.time() - hours * 3600
    with connect() as con:
        rows = con.execute(
            "SELECT ok, ts FROM availability WHERE account=? AND accelerator=? AND ts>=? ORDER BY ts DESC LIMIT 50",
            (account, accelerator.upper(), since)).fetchall()
    if not rows:
        return {"score": 0.5, "samples": 0, "successes": 0, "failures": 0}
    # Exponentially weighted moving reliability (recent outcomes weigh more) with Laplace smoothing.
    w_ok = 1.0
    w_tot = 2.0
    for idx, r in enumerate(rows):
        w = 0.85 ** idx
        w_tot += w
        if r["ok"]:
            w_ok += w
    succ = sum(1 for r in rows if r["ok"])
    return {
        "score": round(w_ok / w_tot, 4),
        "samples": len(rows),
        "successes": succ,
        "failures": len(rows) - succ,
    }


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

def upsert_job(job: dict[str, Any]) -> None:
    row = {k: job.get(k) for k in JOB_COLUMNS}
    row["updated"] = time.time()
    for k in ("spec", "result", "approval"):
        if row[k] is not None and not isinstance(row[k], str):
            row[k] = json.dumps(util.redact_obj(row[k]), default=str)
    with connect() as con:
        con.execute(
            f"INSERT INTO jobs({','.join(JOB_COLUMNS)}) VALUES({','.join('?' * len(JOB_COLUMNS))}) "
            f"ON CONFLICT(id) DO UPDATE SET "
            + ",".join(f"{k}=excluded.{k}" for k in JOB_COLUMNS if k not in ("id", "created")),
            tuple(row[k] for k in JOB_COLUMNS))


# States an engine writes while it works. An external `rcx stop` (state "stopped"/"cancelled") must never be
# overwritten by one of them, or a stop that lands during a long allocation round is silently lost.
_LIVE_STATES = frozenset({"queued", "approved", "waiting", "provisioning", "uploading", "launching", "running",
                          "finishing", "fetching", "datasets"})
# Result keys written from OUTSIDE the engine (`rcx adopt`). The engine rewrites the whole result from memory, so
# these are carried over from the stored row unless the new result sets them; clear_result_key() removes them.
_EXTERNAL_RESULT_KEYS = ("adopt_request",)


def update_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    bad = set(fields) - _JOB_COLUMN_SET
    if bad:
        raise ValueError(f"invalid job column(s): {', '.join(sorted(bad))}")
    fields["updated"] = time.time()
    for k in ("spec", "result", "approval"):
        if k in fields and fields[k] is not None and not isinstance(fields[k], str):
            fields[k] = json.dumps(util.redact_obj(fields[k]), default=str)
    sets, vals = [], []
    for k, v in fields.items():
        if k == "state" and v in _LIVE_STATES:
            sets.append("state=CASE WHEN state IN ('stopped','cancelled') THEN state ELSE ? END")
            vals.append(v)
        elif k == "result" and isinstance(v, str):
            expr = "?"
            vals_r: list[Any] = [v]
            for key in _EXTERNAL_RESULT_KEYS:
                path = f"$.{key}"
                expr = (f"CASE WHEN json_valid(result) AND json_valid({expr}) "
                        f"AND json_type(result,'{path}') IS NOT NULL AND json_type({expr},'{path}') IS NULL "
                        f"THEN json_set({expr},'{path}',json(json_extract(result,'{path}'))) ELSE {expr} END")
                vals_r = vals_r * 4
            sets.append(f"result={expr}")
            vals.extend(vals_r)
        else:
            sets.append(f"{k}=?")
            vals.append(v)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {','.join(sets)} WHERE id=?", (*vals, job_id))


def clear_result_key(job_id: str, key: str) -> None:
    """Remove one externally written result key (e.g. a consumed `adopt_request`) from the stored row."""
    with connect() as con:
        con.execute("UPDATE jobs SET result=json_remove(result, ?), updated=? WHERE id=? AND json_valid(result)",
                    (f"$.{key}", time.time(), job_id))


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute("SELECT * FROM jobs WHERE id=? OR id LIKE ? ORDER BY created DESC LIMIT 1",
                          (job_id, f"%{job_id}")).fetchone()
    return _job_dict(row) if row else None


def list_jobs(states: tuple[str, ...] | None = None, limit: int = 50,
              account: str | None = None) -> list[dict[str, Any]]:
    clauses, params = [], []
    if states:
        clauses.append(f"state IN ({','.join('?' * len(states))})")
        params.extend(states)
    if account:
        clauses.append("account=?")
        params.append(account)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    with connect() as con:
        rows = con.execute(f"SELECT * FROM jobs {where} ORDER BY created DESC LIMIT ?", params).fetchall()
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
    bad = set(fields) - _RUNTIME_UPDATABLE
    if bad:
        raise ValueError(f"invalid runtime column(s): {', '.join(sorted(bad))}")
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


# -------------------------------------------- health, breakers & scheduling ----

def upsert_account_health(rec: dict[str, Any]) -> None:
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO account_health VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec["account"], rec.get("provider", "colab"), rec.get("health", "unknown"),
                int(bool(rec.get("auth_ok"))), rec.get("auth_detail"),
                rec.get("balance"), rec.get("rate_hourly"), rec.get("assignments"),
                json.dumps(rec.get("eligible") or []), json.dumps(rec.get("ineligible") or []),
                rec.get("last_sync") or time.time(),
                util.redact_secrets(rec.get("last_error") or "")[:400] if rec.get("last_error") else None,
                rec.get("failure_kind"),
            ),
        )


def get_account_health(account: str) -> dict[str, Any] | None:
    with connect() as con:
        r = con.execute("SELECT * FROM account_health WHERE account=?", (account,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["auth_ok"] = bool(d["auth_ok"])
    d["eligible"] = json.loads(d.pop("eligible_json") or "[]")
    d["ineligible"] = json.loads(d.pop("ineligible_json") or "[]")
    return d


def record_scheduling_decision(decision_id: str, *, job_id: str | None, mode: str, target: str,
                               selected_account: str | None, selected_accelerator: str | None,
                               payload: dict[str, Any]) -> None:
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO scheduling_decisions VALUES(?,?,?,?,?,?,?,?)",
            (decision_id, time.time(), job_id, mode, target, selected_account, selected_accelerator,
             json.dumps(util.redact_obj(payload), default=str)),
        )


def list_scheduling_decisions(limit: int = 30) -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute("SELECT * FROM scheduling_decisions ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if d.get("payload"):
            try:
                d["payload"] = json.loads(d["payload"])
            except (TypeError, json.JSONDecodeError):
                pass
        out.append(d)
    return out
