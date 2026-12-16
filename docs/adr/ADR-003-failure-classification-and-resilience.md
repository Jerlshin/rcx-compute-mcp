# ADR-003: Ten-Class Failure Classification and Provisioning Resilience

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/failures.py`, `src/rcx/provider.py`, `src/rcx/jobs.py`, `src/rcx/ledger.py`

## Context

Google Colab provisioning errors frequently manifest as HTTP 503, 412, 429, 403, 401, 400, or `ReadTimeout`. Treating every HTTP 503 as unrestricted transient GPU scarcity caused two operational problems:

1. First-time or unaccepted-ToS accounts also surface HTTP 503 (`google-colab-cli` 0.8.1 warns that newly entitled accounts must accept Colab ToS once in a browser), causing blind retry loops for hours without actionable hints.
2. HTTP 412 (`TooManyAssignmentsError`) can mean either hitting active session concurrency limits or accelerator unavailability; `ReadTimeout` can occur *after* Google already allocated a VM, risking duplicate leaked runtimes if retried blindly.
3. Account restriction (`403`) or auth expiry (`401`) should fail fast instead of burning retry deadlines.

## Decision

1. **Canonical 10-class `FailureKind` taxonomy (`src/rcx/failures.py`):**
   - `transient_capacity` — confirmed transient capacity scarcity (retryable, same-account fallback allowed).
   - `ambiguous_provider` — ambiguous HTTP 503 (e.g., ToS caveat on an account with no prior successful allocation) or unrecognized provider responses (bounded retry cap `ambiguous_503_max_retries`, actionable ToS hint).
   - `auth_failure` — HTTP 401 / expired or revoked token / Keychain lock / identity mismatch (fail fast, opens account breaker).
   - `insufficient_cu` — 0 CU balance or below reserve (fail fast; never purchase CUs).
   - `accelerator_ineligible` — HTTP 400 / no plan entitlement for that accelerator (no retry on same GPU; same-account fallback allowed).
   - `account_restricted` — HTTP 403 / suspected abuse / block (fail fast, opens long account breaker).
   - `rate_limited` — HTTP 429 / quota throttled (retryable with cooldown; opens account cooldown).
   - `concurrency_limit` — HTTP 412 with active sessions at cap or concurrency message (retryable after slot frees; no same-account GPU fallback).
   - `network_failure` — `ReadTimeout` / DNS / TLS / connection reset (`reconcile_required = True`).
   - `permanent_config` — unknown/disabled account, invalid config, snapshot blocked (fail fast).
2. **Persistent resilience state in SQLite (`ledger.sqlite`):**
   - `circuit_breakers`: per-account (`account:*`) and per-(account, accelerator) (`account:ACCEL`) breakers tracking `closed` -> `open` -> `half_open` -> `closed` transitions across restarts.
   - `availability_cache`: TTL-bounded recent availability observations (`available`, `busy`, `ineligible`, `restricted`) used by inventory and scheduler ordering.
3. **Provisioning loop & cross-account failover (`jobs.py` & `provider.py`):**
   - Sequential cross-account failover across all enabled candidate accounts when `--account` is
     not pinned and `allow_account_failover = true`: each failed account immediately releases its
     atomic reservation and updates its breaker/cache before the next account is tried, selecting
     the first account that grants access.
   - Exponential backoff with deterministic/bounded jitter (`compute_backoff`) and configurable
     retry deadlines when all candidate accounts fail with retryable errors.
   - Cancellation-aware sleep (`_sleep_unless_stopped` polling <= 1 s) releases reservations
     immediately when stopped.
   - Timeout session reconciliation (`ColabProvider._reconcile_session` + `Engine.provision`
     multi-account adoption check) inspects `colab sessions` before retrying after a `ReadTimeout`
     or engine crash, preventing duplicate VM allocations.

## Consequences

- **Positive:** Eliminates blind retry storms on auth/restriction/ToS errors, prevents duplicate runtimes on timeout/crash recovery, surfaces machine-readable `failure_classification` and `retry_status` in `rcx status --json`.
- **Trade-offs:** Accounts that have never succeeded before and encounter HTTP 503 stop earlier (`ambiguous_503_max_retries`, default 3) until one allocation succeeds or the operator resolves ToS acceptance.
