# Changelog

All notable changes to `rcx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
