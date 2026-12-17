"""Atomic resource reservations and persistent priority job queue (SQLite BEGIN IMMEDIATE).

Prevents concurrent agent processes from over-allocating runtime slots, double-executing jobs,
or over-committing compute units past per-account reserves even when Google's integer CU balance
lags behind active usage.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

from rcx import config, failures, ledger, util

ACTIVE_RES_STATES = ("reserved", "active")
ACTIVE_QUEUE_STATES = ("queued", "claimed")


def _reservation_ttl() -> float:
    return float(config.resilience().get("reservation_ttl_seconds", 1800) or 1800)


# ----------------------------------------------------------- reservations ----

def reclaim_stale_reservations(*, now_ts: float | None = None,
                               terminal_states: tuple[str, ...] = ()) -> int:
    """Expire stale un-provisioned reservations (crash recovery) and reservations of terminal jobs."""
    ts = time.time() if now_ts is None else now_ts
    reclaimed = 0
    with ledger.transaction() as con:
        cur = con.execute(
            "UPDATE reservations SET state='expired', updated=? "
            "WHERE state='reserved' AND expires IS NOT NULL AND expires <= ?",
            (ts, ts),
        )
        reclaimed += cur.rowcount
        if terminal_states:
            ph = ",".join("?" * len(terminal_states))
            cur2 = con.execute(
                f"UPDATE reservations SET state='released', updated=? "
                f"WHERE state IN ('reserved','active') AND job_id IN "
                f"(SELECT id FROM jobs WHERE state IN ({ph}))",
                (ts, *terminal_states),
            )
            reclaimed += cur2.rowcount
    return reclaimed


def active_reservations(account: str | None = None, *, now_ts: float | None = None) -> list[dict[str, Any]]:
    ts = time.time() if now_ts is None else now_ts
    with ledger.connect() as con:
        if account:
            rows = con.execute(
                "SELECT * FROM reservations WHERE account=? AND state IN ('reserved','active') "
                "AND (state='active' OR expires IS NULL OR expires > ?) ORDER BY created",
                (account, ts),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM reservations WHERE state IN ('reserved','active') "
                "AND (state='active' OR expires IS NULL OR expires > ?) ORDER BY created",
                (ts,),
            ).fetchall()
    return [dict(r) for r in rows]


def reserved_summary(account: str | None = None, *, exclude_job_id: str | None = None,
                     now_ts: float | None = None) -> dict[str, Any]:
    """Summarize in-flight reserved slots and CU across active reservations."""
    rows = active_reservations(account, now_ts=now_ts)
    if exclude_job_id:
        rows = [r for r in rows if r["job_id"] != exclude_job_id]
    total_slots = sum(int(r["slots"] or 1) for r in rows)
    pending_slots = sum(int(r["slots"] or 1) for r in rows if r["state"] == "reserved")
    total_cu = sum(float(r["reserved_cu"] or 0.0) for r in rows)
    by_acct: dict[str, dict[str, Any]] = {}
    for r in rows:
        a = by_acct.setdefault(r["account"], {"slots": 0, "pending_slots": 0, "cu": 0.0, "jobs": []})
        s = int(r["slots"] or 1)
        a["slots"] += s
        if r["state"] == "reserved":
            a["pending_slots"] += s
        a["cu"] += float(r["reserved_cu"] or 0.0)
        a["jobs"].append(r["job_id"])
    return {
        "slots": total_slots,
        "pending_slots": pending_slots,
        "cu": round(total_cu, 4),
        "by_account": by_acct,
    }


def acquire_reservation(
    job_id: str,
    account: str,
    accelerator: str,
    reserved_cu: float,
    *,
    slots: int = 1,
    provider_balance: float | None = None,
    provider_assignments: int = 0,
    max_concurrent: int | None = None,
    reserve_cu: float | None = None,
    monthly_cap: float = 0.0,
    month_est_cu: float = 0.0,
    global_max_concurrent: int | None = None,
    ttl_s: float | None = None,
    now_ts: float | None = None,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Atomically reserve concurrency slot(s) and CU headroom inside a SQLite BEGIN IMMEDIATE tx."""
    ts = time.time() if now_ts is None else now_ts
    eff = config.effective_budget(account)
    acct_max = int(eff["max_concurrent_per_account"] if max_concurrent is None else max_concurrent)
    acct_reserve = float(eff["reserve_cu"] if reserve_cu is None else reserve_cu)
    glob_cap = int((config.scheduling().get("global_max_concurrent", 0) or 0)
                   if global_max_concurrent is None else global_max_concurrent)
    ttl = float(_reservation_ttl() if ttl_s is None else ttl_s)
    acc = (accelerator or "CPU").upper()

    with ledger.transaction() as con:
        # Expire stale pending reservations atomically first.
        con.execute(
            "UPDATE reservations SET state='expired', updated=? "
            "WHERE state='reserved' AND expires IS NOT NULL AND expires <= ?",
            (ts, ts),
        )
        # Idempotent: reuse if this job already holds an active reservation on THIS SAME account;
        # if it switched accounts (failover), release the old reservation and validate the new account.
        existing = con.execute(
            "SELECT * FROM reservations WHERE job_id=? AND state IN ('reserved','active') LIMIT 1",
            (job_id,),
        ).fetchone()
        if existing:
            if existing["account"] == account:
                con.execute(
                    "UPDATE reservations SET accelerator=?, reserved_cu=?, expires=?, updated=? WHERE id=?",
                    (acc, float(reserved_cu), ts + ttl if existing["state"] == "reserved" else None, ts, existing["id"]),
                )
                row = con.execute("SELECT * FROM reservations WHERE id=?", (existing["id"],)).fetchone()
                return True, dict(row), None
            con.execute(
                "UPDATE reservations SET state='released', updated=? WHERE id=?",
                (ts, existing["id"]),
            )

        # Global concurrency check across all accounts.
        if glob_cap > 0:
            all_res = con.execute(
                "SELECT COALESCE(SUM(slots), 0) s FROM reservations WHERE state IN ('reserved','active')"
            ).fetchone()
            open_unreserved = con.execute(
                "SELECT COUNT(*) c FROM runtimes WHERE stopped IS NULL AND "
                "(job_id IS NULL OR job_id NOT IN (SELECT job_id FROM reservations WHERE state IN ('reserved','active')))"
            ).fetchone()
            global_used = int(all_res["s"]) + int(open_unreserved["c"])
            if global_used + slots > glob_cap:
                return False, None, (
                    f"global concurrency limit reached ({global_used}/{glob_cap} active/reserved across fleet)"
                )

        # Per-account concurrency check: provider active assignments + in-flight un-provisioned reservations.
        acct_rows = con.execute(
            "SELECT state, slots, reserved_cu FROM reservations WHERE account=? AND state IN ('reserved','active')",
            (account,),
        ).fetchall()
        pending_slots = sum(int(r["slots"] or 1) for r in acct_rows if r["state"] == "reserved")
        active_res_slots = sum(int(r["slots"] or 1) for r in acct_rows if r["state"] == "active")
        effective_used = max(int(provider_assignments), active_res_slots) + pending_slots
        if effective_used + slots > acct_max:
            return False, None, (
                f"{effective_used} runtime(s) already active/reserved on {account}; limit is {acct_max}"
            )

        # Per-account CU reserve & monthly cap accounting (protects against integer/lagging balances).
        other_reserved_cu = sum(float(r["reserved_cu"] or 0.0) for r in acct_rows)
        if provider_balance is not None:
            if provider_balance <= 0:
                return False, None, f"{account} has no compute units; Colab would revert to free-tier rules"
            projected_remaining = provider_balance - other_reserved_cu - float(reserved_cu)
            if projected_remaining < acct_reserve - 1e-9:
                return False, None, (
                    f"balance {provider_balance:.1f} - reserved {other_reserved_cu:.1f} - planned {reserved_cu:.1f} "
                    f"would drop below the reserve of {acct_reserve:g} CU on {account}"
                )
        if monthly_cap and monthly_cap > 0:
            if month_est_cu + other_reserved_cu + float(reserved_cu) > monthly_cap + 1e-9:
                return False, None, (
                    f"monthly cap for {account} ({monthly_cap:g} CU) would be exceeded "
                    f"(~{month_est_cu:.1f} used + {other_reserved_cu:.1f} reserved + {reserved_cu:.1f} planned)"
                )

        rid = util.new_id("res-")
        con.execute(
            "INSERT INTO reservations VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rid, job_id, account, acc, float(reserved_cu), int(slots), "reserved", ts, ts + ttl, ts),
        )
        row = con.execute("SELECT * FROM reservations WHERE id=?", (rid,)).fetchone()
    return True, dict(row), None


def activate_reservation(job_id: str, *, accelerator: str | None = None,
                         actual_cu: float | None = None) -> None:
    """Promote a pending reservation to active once the provider runtime is provisioned."""
    ts = time.time()
    with ledger.transaction() as con:
        row = con.execute(
            "SELECT * FROM reservations WHERE job_id=? AND state IN ('reserved','active') LIMIT 1",
            (job_id,),
        ).fetchone()
        if not row:
            return
        acc = (accelerator or row["accelerator"]).upper()
        cu = float(row["reserved_cu"] if actual_cu is None else actual_cu)
        con.execute(
            "UPDATE reservations SET state='active', accelerator=?, reserved_cu=?, expires=NULL, updated=? WHERE id=?",
            (acc, cu, ts, row["id"]),
        )


def release_reservation(job_id: str, *, state: str = "released") -> int:
    ts = time.time()
    with ledger.transaction() as con:
        cur = con.execute(
            "UPDATE reservations SET state=?, updated=? WHERE job_id=? AND state IN ('reserved','active')",
            (state, ts, job_id),
        )
        return cur.rowcount


# ------------------------------------------------------- persistent queue ----

def enqueue(
    job_id: str,
    *,
    account: str,
    provider: str = "colab",
    accelerator: str = "auto",
    priority: int = 50,
    not_before: float = 0.0,
    reason: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a job into the durable priority queue."""
    ts = time.time()
    prio = max(0, min(100, int(priority)))
    meta_json = json.dumps(util.redact_obj(metadata or {}), default=str)
    with ledger.transaction() as con:
        con.execute(
            "INSERT INTO queue(job_id,account,provider,accelerator,priority,state,created,not_before,"
            "attempts,claimed_by,claimed_at,reason,metadata) VALUES(?,?,?,?,?,?,?,?,0,NULL,NULL,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET account=excluded.account, accelerator=excluded.accelerator, "
            "priority=excluded.priority, state='queued', not_before=excluded.not_before, "
            "claimed_by=NULL, claimed_at=NULL, reason=excluded.reason, metadata=excluded.metadata",
            (job_id, account, provider, (accelerator or "auto").upper(), prio, "queued", ts,
             float(not_before or 0.0), util.redact_secrets(reason)[:300], meta_json),
        )
        row = con.execute("SELECT * FROM queue WHERE job_id=?", (job_id,)).fetchone()
    return _queue_dict(row)


def _queue_dict(row) -> dict[str, Any]:
    d = dict(row)
    if d.get("metadata"):
        try:
            d["metadata"] = json.loads(d["metadata"])
        except (TypeError, json.JSONDecodeError):
            pass
    return d


def list_queue(*, states: tuple[str, ...] = ACTIVE_QUEUE_STATES,
               account: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    clauses, params = [], []
    if states:
        clauses.append(f"state IN ({','.join('?' * len(states))})")
        params.extend(states)
    if account:
        clauses.append("account=?")
        params.append(account)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    with ledger.connect() as con:
        rows = con.execute(
            f"SELECT * FROM queue {where} ORDER BY priority DESC, created ASC LIMIT ?",
            params,
        ).fetchall()
    return [_queue_dict(r) for r in rows]


def get_queue_item(job_id: str) -> dict[str, Any] | None:
    with ledger.connect() as con:
        row = con.execute("SELECT * FROM queue WHERE job_id=?", (job_id,)).fetchone()
    return _queue_dict(row) if row else None


def cancel_queued(job_id: str) -> bool:
    """Cancel a queued/claimed job and release any reservation it holds."""
    release_reservation(job_id, state="cancelled")
    with ledger.transaction() as con:
        cur = con.execute(
            "UPDATE queue SET state='cancelled', claimed_by=NULL WHERE job_id=? AND state IN ('queued','claimed')",
            (job_id,),
        )
        return cur.rowcount > 0


def complete_queue_item(job_id: str, *, state: str = "dispatched") -> None:
    with ledger.transaction() as con:
        con.execute("UPDATE queue SET state=?, claimed_by=NULL WHERE job_id=?", (state, job_id))


def requeue_item(job_id: str, *, not_before: float = 0.0, reason: str = "") -> None:
    with ledger.transaction() as con:
        con.execute(
            "UPDATE queue SET state='queued', not_before=?, claimed_by=NULL, claimed_at=NULL, reason=? WHERE job_id=?",
            (float(not_before), util.redact_secrets(reason)[:300], job_id),
        )


def reclaim_dead_claims(pid_alive: Callable[[int | None], bool], *, max_claim_age_s: float = 300.0,
                        now_ts: float | None = None) -> list[str]:
    """Requeue jobs whose claiming process died before spawning/completing."""
    ts = time.time() if now_ts is None else now_ts
    reclaimed: list[str] = []
    with ledger.transaction() as con:
        rows = con.execute("SELECT * FROM queue WHERE state='claimed'").fetchall()
        for r in rows:
            pid = r["claimed_by"]
            age = ts - float(r["claimed_at"] or 0.0)
            if (pid and not pid_alive(int(pid))) or age > max_claim_age_s:
                con.execute(
                    "UPDATE queue SET state='queued', claimed_by=NULL, claimed_at=NULL, "
                    "reason='reclaimed after dead claimer' WHERE job_id=?",
                    (r["job_id"],),
                )
                reclaimed.append(r["job_id"])
    return reclaimed


def claim_next(
    *,
    max_claims: int = 1,
    fairness: str | None = None,
    account: str | None = None,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Atomically claim up to `max_claims` eligible queued jobs respecting priority, fairness,
    enabled accounts, circuit breakers, and global/per-account concurrency caps."""
    ts = time.time() if now_ts is None else now_ts
    sched_cfg = config.scheduling()
    fair = (fairness or sched_cfg.get("fairness", "round_robin") or "round_robin").lower()
    glob_cap = int(sched_cfg.get("global_max_concurrent", 0) or 0)
    enabled_accts = config.enabled_accounts()

    claimed: list[dict[str, Any]] = []
    with ledger.transaction() as con:
        # Expire stale reservations first.
        con.execute(
            "UPDATE reservations SET state='expired', updated=? "
            "WHERE state='reserved' AND expires IS NOT NULL AND expires <= ?",
            (ts, ts),
        )
        # Count current global & per-account active occupancy (active reservations + open unreserved runtimes).
        res_rows = con.execute(
            "SELECT account, slots FROM reservations WHERE state IN ('reserved','active')"
        ).fetchall()
        rt_rows = con.execute(
            "SELECT account FROM runtimes WHERE stopped IS NULL AND "
            "(job_id IS NULL OR job_id NOT IN (SELECT job_id FROM reservations WHERE state IN ('reserved','active')))"
        ).fetchall()
        acct_used: dict[str, int] = {}
        for r in res_rows:
            acct_used[r["account"]] = acct_used.get(r["account"], 0) + int(r["slots"] or 1)
        for r in rt_rows:
            acct_used[r["account"]] = acct_used.get(r["account"], 0) + 1
        global_used = sum(acct_used.values())

        # Recent executed dispatches per account (excluding still-queued items) for fair_share ordering.
        recent_counts: dict[str, int] = {}
        if fair in ("round_robin", "fair_share"):
            since = ts - 3600.0
            for r in con.execute(
                "SELECT account, COUNT(*) c FROM jobs WHERE created >= ? AND account IS NOT NULL "
                "AND state NOT IN ('queued','cancelled') GROUP BY account",
                (since,),
            ).fetchall():
                recent_counts[r["account"]] = int(r["c"])

        params: list[Any] = [ts]
        acct_clause = ""
        if account:
            acct_clause = " AND q.account = ?"
            params.append(account)
        candidates = con.execute(
            f"SELECT q.* FROM queue q JOIN jobs j ON q.job_id = j.id "
            f"WHERE q.state='queued' AND q.not_before <= ? AND j.state NOT IN ('stopped','cancelled','succeeded','failed') "
            f"{acct_clause} ORDER BY q.priority DESC, q.created ASC",
            params,
        ).fetchall()

        pool = list(candidates)
        while pool and len(claimed) < max_claims:
            if glob_cap > 0 and global_used >= glob_cap:
                break
            if fair == "fifo":
                key_fn = lambda r: float(r["created"])  # noqa: E731
            elif fair == "priority":
                key_fn = lambda r: (-int(r["priority"]), float(r["created"]))  # noqa: E731
            elif fair == "fair_share":
                key_fn = lambda r: (  # noqa: E731
                    acct_used.get(r["account"], 0) + recent_counts.get(r["account"], 0),
                    -int(r["priority"]),
                    float(r["created"]),
                )
            else:  # round_robin: balance current active/claimed slots across accounts, then priority
                key_fn = lambda r: (  # noqa: E731
                    acct_used.get(r["account"], 0),
                    -int(r["priority"]),
                    recent_counts.get(r["account"], 0),
                    float(r["created"]),
                )
            pool.sort(key=key_fn)
            picked = None
            for idx, r in enumerate(pool):
                acct_name = r["account"]
                if acct_name not in enabled_accts:
                    continue
                eff_max = int(config.effective_budget(acct_name)["max_concurrent_per_account"])
                if acct_used.get(acct_name, 0) >= eff_max:
                    continue
                b_acct = failures.breaker_status(acct_name, None, now_ts=ts)
                if b_acct["state"] == "open":
                    continue
                picked = pool.pop(idx)
                break
            if picked is None:
                break
            acct_name = picked["account"]
            con.execute(
                "UPDATE queue SET state='claimed', claimed_by=?, claimed_at=?, attempts=attempts+1 WHERE job_id=? AND state='queued'",
                (os.getpid(), ts, picked["job_id"]),
            )
            if con.total_changes:
                acct_used[acct_name] = acct_used.get(acct_name, 0) + 1
                global_used += 1
                recent_counts[acct_name] = recent_counts.get(acct_name, 0) + 1
                updated = con.execute("SELECT * FROM queue WHERE job_id=?", (picked["job_id"],)).fetchone()
                claimed.append(_queue_dict(updated))
    return claimed
