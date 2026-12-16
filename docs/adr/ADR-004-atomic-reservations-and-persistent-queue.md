# ADR-004: Atomic SQLite Reservations and Persistent Multi-Agent Priority Queue

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/queue_mgr.py`, `src/rcx/ledger.py`, `src/rcx/budget.py`, `src/rcx/jobs.py`, `src/rcx/reaper.py`

## Context

Multiple autonomous coding agents (Claude Code, Codex, Antigravity) may submit jobs concurrently from separate processes, repositories, working directories, and `$HOME` environments. Previously:

1. Concurrency and CU balance checks relied on read-then-act checks against provider `colab usage` plus per-account file locks only during `provision()`, leaving a race window where concurrent submissions could over-commit CU reserves (because Colab's reported balance lags behind active burn) or exceed a global concurrency budget.
2. There was no durable priority queue for staging overflow jobs when concurrency slots were full.
3. Unsynchronized first-time SQLite WAL initialization could transiently fail under simultaneous multi-thread/multi-process connections.

## Decision

1. **Additive SQLite WAL tables with `BEGIN IMMEDIATE` transactions (`ledger.transaction()`):**
   - `reservations(id, job_id, account, accelerator, reserved_cu, slots, state, created, expires, updated)`
   - `queue(job_id, account, provider, accelerator, priority, state, created, not_before, attempts, claimed_by, claimed_at, reason, metadata)`
   - `PRAGMA busy_timeout = 30000` on every connection plus serialized `_INIT_LOCK` + retry on first-boot WAL initialization.
2. **Atomic reservation lifecycle (`queue_mgr.py`):**
   - `acquire_reservation()` runs inside a single `BEGIN IMMEDIATE` transaction that expires stale pending reservations, sums existing `reserved`/`active` slots and CU commitments, enforces global concurrency cap (`[scheduling] global_max_concurrent`), per-account concurrency cap (`max_concurrent_per_account`), CU reserve (`balance - reserved_cu - request_cu >= reserve_cu`), and optional monthly CU cap.
   - Reservations transition `reserved` -> `active` (with measured burn-rate projection) -> `released` (only after verified provider termination!) or `expired`/`cancelled`.
3. **Durable priority queue with pluggable fairness:**
   - Supports `fifo`, `priority`, `round_robin`, and `fair_share` policies during atomic `claim_next()`.
   - `round_robin` and `fair_share` dynamically re-rank remaining candidates inside the claim transaction so no single account starves peers when global slots open.
   - `reclaim_dead_claims()` (called by `reaper.py` and `rcx queue dispatch`) returns orphaned `claimed` items to `queued` if a claiming process crashes before spawning its engine.
4. **Cross-process / cross-HOME consistency:**
   - `paths.py` anchors `STATE` and `LEDGER` to the real user home (`pwd.getpwuid`) rather than `$HOME`, so processes running under distinct wrapper `$HOME` directories share one authoritative ledger and reservation table.

## Consequences

- **Positive:** Zero slot over-allocations, zero reserve violations, and zero lock errors measured under 16-thread contention stress tests (1,343 ops/sec, p50 0.13 ms); seamless multi-agent queueing and crash recovery.
- **Trade-offs:** Reservations are local to the host's SQLite ledger; manual runtimes started outside RCX are still detected at fresh provider `colab usage` / `sessions` probes rather than through reservations.
