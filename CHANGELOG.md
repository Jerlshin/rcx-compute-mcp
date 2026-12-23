# Changelog

All notable changes to `rcx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Drive uploads no longer retry for ever in silence. An answered status query cleared the failure count, so a link that
  broke every data request never reached the limit. Only bytes Google confirms clear it now, and failures are in `rcx.log`.
- Drive downloads continue from the last byte after a dropped connection instead of starting again.
- `rcx data add` no longer blocks every other dataset registration while it uploads.
- Drive metadata calls retry when Google answers 403 rateLimitExceeded.
- Without a Drive mount, the dataset registry is read with one folder listing, and unchanged files are not downloaded
  again.
- `rcx doctor` no longer fails on the skill folder of an agent that is not installed.

### Added
- **Native Windows support (ADR-008, [docs/WINDOWS.md](docs/WINDOWS.md)).** `install.ps1`, `rcx.exe` and the guarded
  `colab.exe`, tokens in Windows Credential Manager, Task Scheduler reaper, owner-only ACLs. No WSL, no admin rights.
- **Local CUDA target** (`--target cuda`, `[routing] local_cuda_gb`). The job's own Python must compute on the GPU before
  the job starts. A failed local run is never moved to the cloud.
- **Storage without Drive for desktop**: with Drive API access, `rcx storage init` and `rcx data` work without a mount.
  Uploads are resumable and registered only after Google's SHA-256 values match.
- `rcx data restore NAME DEST`: verified by count, size and SHA-256, resumable, never overwrites other content.
- `rcx host`: devices, credential store, storage mode, registry file. `rcx host claim [--registry]`.
- `rcx storage` shows the account quota Google reports; transfers check quota and free disk space first.
- `rcx skills uninstall`, `--local-shell`, `local_drive_mount = "auto"`.
- CI runs the suite on macOS, Windows and Ubuntu, and tests the Windows installer.

### Changed
- `rcx data add` and `rcx data restore` move `[storage] transfer_workers` files at the same time (default 4). Uploads are
  streamed in requests of up to 256 MB (was 16 MB held in memory per request), each on its own connection.
- Several machines can use the same accounts safely: a runtime running another machine's job is not adopted, a copied state
  directory manages nothing.
- **Every machine can register datasets.** Each writes only its own registry file (`registry/datasets.json` for an
  existing installation, `registry/datasets-<host id>.json` for any other) and reads all of them merged, so no machine
  can overwrite another's entries. `rcx host claim --registry` is no longer needed to register.
- A dataset folder that already exists in the mounted Drive is filled in, not deleted and copied again.
- A damaged registry file stops rcx with an error instead of being read as empty.
- A recorded engine pid counts only together with the process start time.
- `rcx reaper install` refuses intervals below 300 seconds.

## [1.2.0] - 2026-12-17

### Changed
- **One storage, many compute accounts (ADR-007).** Runtimes of every enabled account write checkpoints and
  outputs straight into the primary Drive through the Drive API, using the primary's short-lived token.
  - They also read datasets, resume checkpoints and the HF cache from there.
  - Before, a job that the scheduler or capacity failover put on a secondary lost direct Drive access. It fell
    back to the laptop relay: about 2.4 MB/s, every `checkpoint_sync_minutes`, and only while the laptop was
    awake.
  - Non-primary runtimes no longer mount their own Drive, and datasets are no longer shared with other
    accounts.
  - `[autonomy] drive_api_all_accounts = false` restores the previous isolation model.
- `config.allow_account_failover()` is the single failover switch. An explicit `[defaults]
  allow_auto_secondary = false` now disables failover, as documented; before, nothing read it.
  - Migration carries the value over, and `rcx config validate` / `rcx doctor` warn when the two keys disagree.

### Fixed
- **Late allocations no longer leak billed runtimes.** A Public API `CreateRuntime` operation that finishes
  after rcx stopped waiting (deadline, network error, helper killed) used to create a GPU runtime no job
  tracked; the reaper only reported it.
  - Each operation is now recorded before the call.
  - The reaper (`rcx reaper`) polls the operations whose outcome rcx never received, and deletes their runtime
    unless a ledger runtime or an active job owns it.
- **`rcx doctor` and docs** no longer ask for Drive API setup on non-primary accounts under shared primary
  storage. INSTALL/RUNBOOK describe the Drive API as the default durability path for every account. The
  colab-operator skill points agents to `rcx run` for pooled compute.
- **Checkpoints lost after a failed final Drive sync.** The VM fallback package now includes every file not
  confirmed on Drive, checkpoints included.
- **Inconclusive Drive verification.** A Drive API job whose verification was inconclusive ended with no local
  outputs. It now pulls from Drive, and so do `lost` and `stop --now` jobs.
- **Runner Drive API path:**
  - jittered backoff up to 64 s for 403 rate-limit, 429 and 5xx errors;
  - one failing file no longer aborts the whole sync pass;
  - a 308 response with no `Range` header is read as offset 0;
  - a 401 re-reads the token before failing;
  - no more duplicate same-name files after an error;
  - rotated checkpoints are trashed on Drive;
  - files over 1 GiB that keep changing are re-uploaded at most every 30 min;
  - the HF cache upload skips symlinks and files already on Drive, and runs after the run outputs are safe.
- **Runner sync races:** the periodic syncer no longer races the final pass, and relay bundles hash exactly the
  bytes that were archived. One changing checkpoint used to stall the relay for the rest of the job.
- **STOP and the deadline** are honoured during dependency setup and dataset staging.
- **Stop and adopt requests:**
  - `rcx stop` arriving during an allocation round was overwritten by the engine. Live-state writes no longer
    replace an external stop.
  - `rcx adopt` requests survive the engine's result writes.
- **412 "precondition failed"** with free slots is no longer classified as a concurrency limit, which had
  skipped same-account fallbacks. Bare 412s on accounts with prior successes no longer spend the
  ambiguous-retry budget, and that budget resets after a busy round.
- **`colab exec --timeout`** (seconds without output) is no longer cut to 90 s. The runtime-side unpack step
  is idempotent and prints a heartbeat.
- **`release_verified` and engine `finally`** no longer raise past the point where a job is marked done. A
  restarted engine finalises a job whose runtime was already released, instead of calling it `lost`.
- **Restart during launch** waits for the detached launcher instead of starting a second runner.
- **Failed submissions** (for example a missing `--secret-env`) no longer leave an `approved` row for the
  reaper to start.
- **`rcx resume`:**
  - refuses before any GPU is allocated when the old job has no checkpoints;
  - no longer inherits `--adopt` or the old failover pool;
  - works for jobs that were computed on any account.
- **Failover and budgets:**
  - failover never moves non-shareable datasets to another account's runtime;
  - the job budget and the reserve follow the account that actually computes.
- **Laptop-only relay archives** (Drive for desktop not running) are reported as not durable and are never
  pruned.
- **MCP server:**
  - tool output no longer pollutes the JSON-RPC stdout;
  - malformed or batch requests are rejected without stopping the server;
  - local runs return their `job_id`;
  - `rcx_status` reports storage, `artifact_locations` and persistence;
  - new `rcx_logs` and `rcx_pull` tools.
- **`--json` CLI** always prints one JSON object, even on unexpected errors. Local jobs never stay `running`
  after an exception.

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
