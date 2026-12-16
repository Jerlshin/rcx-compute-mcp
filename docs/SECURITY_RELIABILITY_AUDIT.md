# Security and Reliability Audit (Generalized Multi-Account RCX)

- **Audit Date:** 2026-12-16
- **Scope:** Full codebase (`src/rcx/`, `src/rcx_keyring/`, `src/rcx/remote/runner.py`, `bin/`),
  configuration schema v2, concurrency control, storage synchronization, Drive API token handling,
  Colab policy enforcement, and automated test verification.

---

## 1. Executive Summary

The transition from a two-account layout to an arbitrary N-account orchestration platform closed
nine architectural, security, and concurrency findings discovered during the repository audit while
preserving all existing isolation guarantees and backwards compatibility.

| Area | Status | Key Hardening Implemented |
|---|---|---|
| Account & Credential Isolation | **Verified (fakes + Keychain profile unit tests)** | Arbitrary aliases isolated per Keychain service + per-account session JSON; disabled accounts rejected by CLI & `colab` guard; zero ambient ADC leakage. |
| Direct Drive API Token Boundary | **Reconciled & Hardened** | Documented short-lived primary-only access token truthfully; added `is_primary` defense-in-depth (`PermissionError` on non-primary), `0600` file mode, secret redaction, and `finally:` token value scrubbing on VM exit. |
| Secret Redaction | **Hardened** | Centralized `util.redact_secrets()` / `util.redact_obj()` applied to `rcx.log`, `runner.log`, ledger `events`, notifications, JSON CLI outputs, and MCP server responses. |
| Config Injection & Corruption | **Hardened** | Strict alias regex validation, escaped TOML serializer with `tomllib.loads()` round-trip check, `state/config.lock` exclusive lock, atomic writes, automatic `0600` backups. |
| Concurrency & Multi-Process Safety | **Verified (16-thread + 6-process stress tests)** | `BEGIN IMMEDIATE` atomic SQLite reservations (`queue_mgr.py`), serialized WAL init (`_INIT_LOCK` + retry), local APFS locks for `datasets.json` & `drive_ids.json`, atomic copies (`os.replace`), FD leak fix in `reaper.py`. |
| Provisioning Resilience | **Verified (fault-injection tests)** | 10-class failure taxonomy, smart 503/412 disambiguation, bounded ambiguous-503 retries with ToS hints, timeout session reconciliation, persistent circuit breakers, cancellation-aware retry loop (`<= 1 s`). |
| Multi-Account Failover & Pinning | **Verified (e2e + fault-injection tests)** | Configurable `allow_multi_account` / `allow_account_failover` (default `true`): sequential failover across enabled accounts on HTTP 503/usage/quota/concurrency errors with immediate reservation release and zero primary token leakage to secondaries; explicit `--account` pin and `allow_account_failover = false` opt-out honored strictly. |
| Checkpoint & Artifact Integrity | **Hardened** | Resume checkpoint SHA-256 verification against `_rcx/files.json` inside `runner.py:stage()`; bounded chunk error retries in `_api_upload()`; idempotent `to_primary_storage()`. |
| Runtime Release Verification | **Hardened** | `Engine.release()` only sets `_released = True` and closes ledger + reservation once `release_verified` confirms provider termination (`verified=True`). |

---

## 2. Critical Security Audit Finding & Resolution: Drive API Short-Lived Access Token

### Finding
During the initial repository audit, a contradiction was identified between the security
documentation and runtime implementation:
- `SECURITY.md`, `README.md`, `docs/ARCHITECTURE.md`, and `src/rcx/gdrive.py` claimed that no Drive
  OAuth token is ever written to a job file or sent to any runtime.
- In reality, `src/rcx/jobs.py` (`setup_drive_api()` and `_push_token()`) intentionally uploads a
  short-lived (~1 hour) **primary-account OAuth access token** (`drive_token.json`) to
  **primary-account runtimes** when `[autonomy] drive_api_upload = true` and Google Drive is not
  mounted, refreshing it every 30 minutes from the laptop so large checkpoints upload at
  Google-internal speed without laptop relay bottlenecks.
- Refresh tokens and OAuth client secrets **never** left the macOS Keychain, and **secondary
  runtimes never received any Drive token**.

### Resolution (Code + Docs Reconciled)
1. **Defense-in-depth enforcement:** Both `Engine.setup_drive_api()` and `Engine._push_token()` now
   verify `self.acct == config.primary_account() and config.account(self.acct).is_primary`; attempting
   to invoke `_push_token()` on any secondary account raises `PermissionError`.
2. **Tighter runtime hygiene (`src/rcx/remote/runner.py`):**
   - `drive_token.json` permissions are restricted to `0600`.
   - `runner.py` scrubs `drive_token.json` atomically to `{"access_token": "", "expiry": 0}` in its
     `finally:` block immediately after final Drive metadata sync completes (wiping the live bearer
     secret from VM disk before release).
   - `runner.py` redacts bearer tokens, `ya29.*`, `1//0*`, and `GOCSPX-*` patterns before writing to
     `runner.log`.
3. **Documentation reconciliation:** `SECURITY.md`, `README.md`, `docs/ARCHITECTURE.md`,
   `src/rcx/gdrive.py`, and [ADR-005](adr/ADR-005-primary-storage-and-short-lived-drive-tokens.md)
   now document the exact token scope, opt-out toggle (`[autonomy] drive_api_upload = false`), and
   strict zero-primary-credential guarantee for secondary accounts.

---

## 3. Concurrency, State-Management & Reliability Fixes Verified

1. **First-Boot SQLite WAL Race (`src/rcx/ledger.py`):**
   - *Hazard:* Simultaneous threads/processes opening a fresh `ledger.sqlite` (e.g. concurrent
     `rcx capacity --live` probes) concurrently executed `PRAGMA journal_mode=WAL` and
     `executescript(SCHEMA)`, causing sporadic `sqlite3.OperationalError: database is locked`.
   - *Fix:* Serialized schema initialization behind `_INIT_LOCK` with bounded backoff retry on lock
     contention plus `PRAGMA busy_timeout=30000` on every connection.
2. **Concurrent Reservation & Reserve Overruns (`src/rcx/queue_mgr.py`, `src/rcx/budget.py`):**
   - *Hazard:* Concurrent submissions across agents could read stale provider balances before either
     allocated, breaching `reserve_cu` or global concurrency limits.
   - *Fix:* Atomic `BEGIN IMMEDIATE` reservation acquisition checking global cap, per-account cap,
     spendable CU after active/pending reservations, and optional monthly cap.
3. **Unverified Release Retry Suppression (`src/rcx/jobs.py:Engine.release`):**
   - *Hazard:* Setting `self._released = True` unconditionally even when `release_verified` returned
     `verified=False` prevented subsequent `release()` calls from retrying.
   - *Fix:* Only mark `self._released = True`, close the ledger runtime row, and release the atomic
     reservation when `rel["verified"] is True`.
4. **Silent Resume Checkpoint Corruption (`src/rcx/remote/runner.py:stage`):**
   - *Hazard:* Resume copied checkpoints from Drive/relay without checking SHA-256 against
     `_rcx/files.json`.
   - *Fix:* Verify every restored checkpoint file present in `_rcx/files.json` and raise loudly on
     any SHA-256 mismatch.
5. **Reaper Lock FD Leak & Disabled-Account Orphan Blindness (`src/rcx/reaper.py`):**
   - *Hazard:* `reaper.py` leaked its flock file descriptor on every invocation and could miss open
     runtimes on recently disabled accounts.
   - *Fix:* Switched to `util.try_file_lock()` context manager; reaper iterates all enabled accounts
     plus any disabled account that still has open ledger runtimes.
6. **Non-Atomic Eligibility Cache & Unlocked Shared JSON Files:**
   - *Fixes:* `colabcli.eligibility()` now uses atomic `util.write_json()`; `storage.py` locks
     `datasets.json` mutations via local APFS `state/dataset-registry.lock`; `gdrive.py` locks
     `drive_ids.json` via `state/drive-ids.lock`; `to_primary_storage()` uses atomic file replace.
7. **Unbounded Chunk Upload Retries & Root Folder Recursion (`src/rcx/remote/runner.py`):**
   - *Fixes:* Bounded `_api_upload()` streaming chunk error retries (`max_chunk_errors = 8`) and
     added base-case handling in `_api_folder("")` to eliminate recursion on empty relative paths.
8. **Dynamic Queue Fairness Skew (`src/rcx/queue_mgr.py:claim_next`):**
   - *Fix:* `round_robin` and `fair_share` re-rank remaining queued items dynamically inside the
     atomic claim transaction and exclude still-queued items from historical execution counts,
     preventing a bursty account from starving peers.

---

## 4. Automated Verification Summary

- **Full test suite:** `132 passed, 0 failed` (`pytest -q -p no:cacheprovider tests`),
  covering 1, 2, 4, and 10 accounts, disabled/invalid primary configs, all 10 failure classes,
  circuit breakers, TTL cache, timeout reconciliation, seamless HTTP 503 / usage-limit cross-account
  failover & explicit pinning/opt-out, atomic reservations, priority queue fairness & crash recovery,
  concurrent dataset registry/Drive ID locking, primary token scrubbing, secondary zero-token
  enforcement, corrupted checkpoint detection, failed termination handling, cross-`$HOME` concurrent
  CLI execution, v1->v2 migration/rollback, and MCP JSON-RPC protocol.
- **Static analysis & privacy hygiene:** `ruff check --select E9,F` (0 errors), `scripts/privacy_check.py` (0 findings), POSIX shell syntax validation (`sh -n`) on `install.sh`, `bin/rcx`, `bin/colab`.

---

## 5. Honest Residual Limitations & Unverified Live Behaviors

1. **Cooperative Host Trust Boundary (Not an OS Sandbox):** As documented in `SECURITY.md`, every
   agent runs under the same macOS user account. RCX stops accidental overspending, secret leaks,
   wrong-account operations, and policy circumvention by cooperating agents; it does not isolate
   against a malicious process that deliberately bypasses `rcx` to access the user's Keychain or
   private `venv/`.
2. **Primary Direct Drive API Token Scope:** When `[autonomy] drive_api_upload = true`, a primary
   runtime holds a short-lived (~1 h) primary-account `drive` scope access token in memory/disk
   (`0600`, scrubbed on exit) while running, which matches the scope of a primary Colab Drive mount.
   Operators wanting zero Drive tokens on primary runtimes can set `drive_api_upload = false` to
   fall back to Drive mount or laptop relay.
3. **No Live Cloud Execution in This Branch Verification:** Per safety policy, no live Google Colab
   runtimes, live Keychain profiles, or live `config.toml` files were created, modified, or billed
   during development and testing. Live provider behavior for 3+ concurrent real Google accounts,
   real HTTP 429/403/503 responses, and real `google-colab-cli` timeout reconciliation must be
   confirmed by the operator following [docs/LIVE_ACCEPTANCE.md](LIVE_ACCEPTANCE.md).
4. **Local-Only Reservations:** Atomic SQLite reservations coordinate all processes on the same Mac
   host. Runtimes started manually from a web browser or another machine are not in the local
   reservation table and are observed at the next live `colab usage` / `colab sessions` probe.
5. **macOS-Only Host Assumptions:** Login Keychain (`rcx_keyring`), `osascript` approval dialogs,
   `caffeinate`, `launchd` reaper, and Drive for desktop paths remain macOS-specific.
