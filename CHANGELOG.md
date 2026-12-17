# Changelog

All notable changes to `rcx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.1] - 2026-12-17

### Fixed
- **Critical reaper idle-kill regression (`idle 499301h`)**:
  - Switched `reaper._local_sessions()` from a `*.json` denylist to a strict allowlist
    (`sessions.json` and `agent-*.json`, matching `guard.py`) with `SessionState` validation so
    `public_runtimes.json` and other profile metadata files can never overwrite session names or
    execution timestamps.
  - Added a hard zero-timestamp safety invariant: when no positive activity timestamp exists, the
    reaper records `first_seen` in `reaper.json` and waits a full `idle_stop_minutes` instead of
    computing idle age from Unix epoch 0.
  - Added 4-layer active-job ownership protection in `reaper` (ledger `open_runtimes` by session
    and endpoint, `jobs.ACTIVE` by session and endpoint, `rcx-<id>` session-name derivation, and
    `engine.lock` check before terminal cleanup or engine respawn) so an active job's runtime can
    never be killed even in the pre-ledger allocation window, and live engines never have their PID
    clobbered by duplicate spawns.
  - Added `util.read_session_json()` using shared `LOCK_SH` on `<sessions>.lock` with brief retries
    so readers never see an empty/half-written `sessions.json` during `StateStore`'s in-place write.
- **Public API runtime tracking & verified release**:
  - Locked all reads/writes to `public_runtimes.json` (`public_runtimes.json.lock`, atomic PID temp
    file, mode `0600`) and keyed entries strictly by `session_name` (eliminating duplicate top-level
    endpoint keys and concurrent-job write races).
  - Hardened `_resolve_tunnel_endpoint()` with normalized URL + hostname matching and 5 progressive
    retries so Public API sessions reliably bind canonical Tunnel endpoints and are never pruned by
    `colab sessions`.
  - Updated `colabcli.release_verified()` to accept `runtime_name` / `session_file`, delete and
    verify Public API `r-...` runtime IDs via `GET /v1beta/runtimes` (never falsely reporting
    verified from an empty Tunnel list), and clean up `public_runtimes.json`.
- **Job engine & reservation pipeline hardening**:
  - Recorded `endpoint` and `ledger.runtime_started()` immediately upon provider allocation/adoption
    (before post-allocation `colabcli.usage()`) and wrapped post-allocation `usage()` in graceful
    fallback so transient usage probe errors can never crash `Engine` or leak a live GPU runtime.
  - Added an in-flight stop check right after allocation returns so `rcx stop` during an active LRO
    immediately releases the newly created runtime instead of launching the workload.
  - Updated `Engine.session_alive()` to match by endpoint as well as session name and self-heal
    `sessions.json` if a live runtime lost its local name record instead of falsely marking the job
    `lost`.
  - Fixed `queue_mgr.acquire_reservation()` on cross-account failover to release the prior account's
    reservation and enforce concurrency/reserve checks on the new account.
  - Fixed `jobs.submit()` to forward `adopting_existing=True` into budget checks for `--adopt` /
    `--endpoint` jobs when slots are at `max_concurrent_per_account`.
  - Broadened transient macOS Keychain lock classification in `failures.py` to cover raw CLI
    `SecItem` / `User interaction is not allowed` errors.

## [1.1.0] - 2026-12-17

### Added
- **Colab Public REST API LRO allocation (`colaboratory.googleapis.com`)**:
  - New `rcx.public_api` helper (`create`, `delete`, `probe`, `enable`) calling `POST /v1beta/runtimes`
    with per-account `quota_project` (`x-goog-user-project`) and `:wait` LRO polling up to 200 s,
    eliminating the legacy `/tun/m/assign` ~30 s HTTP 503 frontend cutoff.
  - Resolves canonical Tunnel endpoint IDs from `/tun/m/assignments` so `colab exec`, `upload`,
    `download`, `stop`, and direct Contents API transfers work seamlessly.
  - Automatic `SHAPE_HIGHMEM` fallback on dual-shape accelerators (`A100`, `T4`, `CPU`) when
    `SHAPE_STANDARD` returns `NO_RUNTIMES`, gated by live budget and burn-rate checks.
  - Seamless fallback to legacy Tunnel `colab new` if `colaboratory.googleapis.com` returns
    `SERVICE_DISABLED`, `401`, or `403`.
  - New `rcx public-api setup [ALIAS] [--project ID]` and `rcx public-api status` commands, plus
    `--quota-project` on `rcx accounts add` and `[capacity] use_public_api` / `allow_high_mem_fallback`.
  - Belt-and-suspenders `DELETE /v1beta/{runtime_name}` inside `release_verified()`.
- **Browser runtime adoption**:
  - Opt-in `--adopt` / `--endpoint` flags on `rcx run` and `rcx adopt JOB [--account ALIAS] [--endpoint EP]`
    for handing off a live Web UI runtime to a waiting job without touching unmanaged sessions unless requested.
- **N-account orchestration & seamless cross-account failover**:
  - Dynamic account registry (`schema = 2`, arbitrary lowercase aliases via `rcx accounts add|enable|disable|remove`),
    idempotent `rcx config migrate` / `rollback`, unified fleet inventory (`rcx capacity --live`),
    6 explainable scheduling modes, atomic SQLite reservations, and persistent priority queue (`rcx queue`).
  - Automatic sequential failover across enabled accounts on HTTP 503, capacity, usage, rate, or
    concurrency limits (`[scheduling] allow_multi_account = true`, `allow_account_failover = true`).
  - Optional zero-dependency stdio MCP server adapter (`rcx mcp serve`).
- **Release automation & tooling**:
  - Deterministic source release builder (`scripts/build_release.sh`) producing `rcx-vX.Y.Z.tar.gz` and
    `SHA256SUMS.txt`, paired with `.github/workflows/release.yml`.

### Fixed
- **Post-503 orphan session reconciliation**: Pre-allocation endpoint snapshotting now captures newly
  created unnamed (`[?]`) Colab assignments via `rcx.adopt_session` instead of leaking runtimes.
- **Allocation retry & circuit-breaker tuning**: Tuned CLI assign retries/timeouts (`120 s`), bounded
  inter-round backoff (`30 s–180 s`), shortened transient capacity breaker cooldown (`300 s`), and fixed
  a transient-capacity circuit-breaker refusal deadlock.
- **Transient macOS Keychain resilience**: Classified transient Keychain locks as retryable
  `NETWORK_FAILURE` (`KeychainUnavailableError`) and cached failover `accounts.verify()` (15 min TTL).
- **Large artifact & Drive transfers**: Eliminated the 200 MB fetch cap and optimized direct Drive API
  uploads for primary runtimes.
- **CI test isolation**: Scoped `release_verified` monkeypatching in
  `test_failed_runtime_termination_keeps_ledger_open_until_verified` with `monkeypatch.context()` so
  fixture isolation holds on clean macOS CI runners.

## [1.0.0] - 2026-12-06

### Added
- Initial public release of `rcx` hybrid local (Apple Silicon CPU / MPS / MLX) and Google Colab
  compute orchestration layer.
- Isolated per-account macOS Keychain credential storage (`rcx_keyring`), guarded `colab` wrapper,
  and repository snapshot upload with automatic secret/data exclusion.
- Provider-verified budget enforcement, live burn-rate tracking, resumable checkpoints (`RCX_*`
  runtime contract), SHA-256 artifact verification, and idle runtime reaper (`rcx reaper install`).
- Autonomous budget-gated approval mode (`[approval] mode = "auto"`) with optional interactive
  `mode = "ask"` native macOS dialogs and HMAC-signed scoped grants.
- Automated non-compute CI (`pytest` against fake Colab/Drive providers, `ruff`, `privacy_check.py`,
  and Gitleaks secret scanning).
