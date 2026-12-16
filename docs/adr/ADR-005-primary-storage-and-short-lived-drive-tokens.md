# ADR-005: Centralized Primary Storage Architecture and Direct Drive API Token Boundary

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/storage.py`, `src/rcx/gdrive.py`, `src/rcx/jobs.py`, `src/rcx/remote/runner.py`

## Context

As RCX scales from 2 to N compute accounts:

1. All authoritative research data (versioned content-addressed datasets, registry metadata, run artifacts, checkpoints, models, HF cache, exports, archives) must remain consolidated under **one** authoritative primary Google Drive account (`ResearchCompute/`), regardless of which secondary compute account executed a job.
2. Concurrent dataset additions, multi-account shares (`record_share`), Drive ID cache updates (`drive_ids.json`), and concurrent secondary-to-primary artifact archival risked lost updates or partial file writes without explicit file locking and atomic replacement.
3. **Security Audit Discrepancy Discovered:** Previous documentation (`SECURITY.md`, `README.md`, `docs/ARCHITECTURE.md`, and `gdrive.py` docstring) stated that no Drive OAuth token ever reaches any runtime. Code audit revealed that `jobs.py:setup_drive_api()` / `_push_token()` sends a **short-lived (~1 hour) primary-account OAuth access token** (`drive_token.json`) — never the refresh token or OAuth client secret — to **primary-account runtimes only** when `[autonomy] drive_api_upload = true` and Drive is not mounted. Secondary runtimes were already excluded from receiving any Drive token.

## Decision

1. **Authoritative single primary Drive hierarchy:**
   - Standardize `ResearchCompute/{datasets,registry,runs,checkpoints,models,hf-cache,exports,archives}`.
   - Secondary accounts remain compute execution identities: they read authorized datasets only via per-version least-privilege Viewer shares (+ Drive shortcuts) or laptop relay, and all outputs/checkpoints are sha256-verified and archived atomically into the primary Drive tree.
2. **Concurrency & integrity hardening:**
   - Guard `registry/datasets.json` mutations (`dataset_add`, `record_share`, `forget_share`) with a local APFS exclusive lock (`state/dataset-registry.lock`, avoiding unreliable DriveFS locks) and atomic writes.
   - Guard `state/drive_ids.json` with `state/drive-ids.lock` and key the primary cache by the primary account alias (with legacy `"primary"` fallback).
   - Use `storage.atomic_copy_file()` (write sibling temp + `os.replace`) and skip already-verified matching files in `Engine.to_primary_storage()` for idempotent concurrent archival.
   - Verify resume checkpoint SHA-256 digests against `_rcx/files.json` inside `runner.py:stage()` before copying into `RCX_CKPT_DIR`, refusing corrupted checkpoints loudly.
   - Bound resumable upload chunk retry errors in `runner.py:_api_upload()` (`max_chunk_errors = 8`) to prevent infinite upload hangs.
3. **Explicit reconciliation and hardening of the Drive API token boundary:**
   - **Never send primary tokens to secondary runtimes:** enforce defense-in-depth `acct == primary_account() and acct.is_primary` in both `setup_drive_api()` and `_push_token()` (raising `PermissionError` on violation).
   - **Minimize primary runtime token lifetime & exposure:** enforce `0600` permissions on `drive_token.json`, redact bearer tokens in `runner.log`, `rcx.log`, ledger events, and JSON outputs, and scrub `drive_token.json` to `{"access_token": "", "expiry": 0}` in `runner.py`'s `finally:` block immediately after final Drive sync.
   - **Transparent documentation:** update `SECURITY.md`, `README.md`, `docs/ARCHITECTURE.md`, and `src/rcx/gdrive.py` so documentation matches the exact implemented security boundary (refresh tokens & client secrets never leave macOS Keychain; short-lived primary access tokens reach primary runtimes only when `drive_api_upload = true`, which matches the scope of a primary Colab Drive mount and can be disabled with `drive_api_upload = false`).

## Consequences

- **Positive:** Storage stays coherent under concurrent multi-account workloads; secondary accounts remain strictly zero-primary-credential; security documentation is 100% truthful and audited.
- **Trade-offs:** Primary runtimes using direct Drive API upload still depend on the laptop engine remaining awake (`caffeinate`) to refresh the ~1 h access token for multi-hour jobs.
