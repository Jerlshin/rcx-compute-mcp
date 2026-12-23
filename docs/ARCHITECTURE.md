# Architecture

```
 agents / you ──► rcx CLI / optional MCP ──► scheduler + inventory ──► local (CPU / MPS / MLX, repo's own env)
                    │                                   └────────────► cloud job (1..N accounts):
                    │   plan → snapshot → budget/reservation → approval → queue/engine (detached, caffeinate)
                    │                                                              │
                    │               provider abstraction (ColabProvider: per-alias Keychain profile, guarded)
                    │                                                              ▼
                    │        Colab VM: runner.py (busy kernel cell) ── Drive / API / relay ── primary storage
                    │                                                              │
                    └── ledger.sqlite (WAL) ◄── reservations · queue · breakers · health · decisions · jobs
 colab (guard) ──► same isolation + disabled check + approval + budget for raw CLI use (colab-operator skill)
 reaper (LaunchAgent, 15 min) ──► idle stop, orphan report, dead-engine restart, stale reservation/claim reclaim
```

## Components (`src/rcx/`)

| module | responsibility |
|---|---|
| `cli.py` | unified CLI (`rcx …`) with structured `--json` output across all operational commands and secret redaction |
| `mcp_server.py` | optional zero-dependency JSON-RPC 2.0 stdio MCP server adapter (`rcx mcp serve`) delegating directly to RCX core |
| `paths.py`, `config.py` | layout and schema v2 settings (backwards compatible with v1). Anchors state to the *real* home directory so agents running with isolated `$HOME` wrappers share one install; prevents phantom example accounts when user defines `[accounts.*]`. |
| `registry.py` | dynamic N-account registry (`add`, `remove`, `enable`, `disable`, `update`, `validate`), safe round-trip-validated TOML serialization under `state/config.lock`, automatic `0600` backups, idempotent v1→v2 `migrate_config`, and `rollback_config`. |
| `provider.py` | provider abstraction (`ComputeProvider`, `ProviderCapabilities`, `ColabProvider`, injectable `ProviderRegistry`). `ColabProvider` honors `[scheduling] allow_account_failover` and `allow_multi_account` for sequential first-available selection (never parallel races) and performs timeout session reconciliation. |
| `failures.py` | canonical 10-class `FailureKind` taxonomy, smart HTTP 503/412/429/usage-limit classification, configurable cross-account failover permissions, exponential backoff with jitter, persistent circuit breakers (`circuit_breakers`), and TTL availability cache (`availability_cache`). |
| `inventory.py` | centralized fleet resource inventory (`inspect_account`, bounded concurrent `probe_all`, `local_inventory`, `fleet_summary`) with strictly independent per-account accounting and observability-only aggregates. |
| `scheduler.py` | explainable, auditable compute scheduler supporting 6 modes (`explicit`, `primary_preference`, `lowest_cost`, `earliest_available`, `load_aware`, `authorized_multi_account`), breaker-aware accelerator ordering, failover pool ranking (`fallback_accounts`), and sequential `select_first_available_authorized()`. |
| `queue_mgr.py` | atomic SQLite `BEGIN IMMEDIATE` CU/slot reservations (per-account + global caps, reserve protection, stale expiry) and durable priority queue (`fifo`, `priority`, `round_robin`, `fair_share`, dead-claimer recovery). |
| `colabcli.py` | the only place that calls the official CLI. Sets per-alias keyring profile, per-alias session file (`--config`), and real `HOME`; atomic `eligibility()` cache; verified release with endpoint discovery fallback. |
| `platform/` | the only OS-specific code: locks, ACLs, processes, dialogs, periodic task, Drive for desktop discovery ([ADR-008](adr/ADR-008-host-platform-layer.md)). `hardware.py` finds local devices, `hostid.py` ties the state directory to one machine. |
| `rcx_keyring` | keyring backend. Namespaces the CLI's Keychain entry per account alias (`research-compute/colab/<alias>/google-colab-cli`) and **fails closed** when no valid profile is set. |
| `accounts.py` | auth manager. Sign-in runs in a TTY only, verifies email against config, rejects disabled accounts, and supports bounded concurrent `status()`. |
| `guard.py` | the `colab` on PATH. Rejects disabled accounts, enforces verified account + effective budget + approval on runtime-creating commands, and refuses `pay`, `--auth adc`, `-c`, and `update --install`. |
| `approval.py` | `[approval] mode = "auto"` (default) or `"ask"` (signed grant → macOS dialog → TTY prompt; agents never stall on dialogs). Handles repo and folder-tree authorization. |
| `budget.py` | provider-reported balance, burn rate, and active runtimes (`colab usage`, read fresh) combined with active/pending atomic reservations, per-account overrides (`effective_budget`), and accelerator allow/deny lists. |
| `router.py` | hardware routing: local Apple Silicon (CPU / MPS / MLX) vs Colab, cheapest accelerator fitting VRAM estimate, CUDA-only library detection. |
| `snapshot.py` | deterministic repo snapshot with exclusion categories, `.rcxignore`/`.rcx.toml`, blocking credential content scan, and SHA-256 provenance manifest. |
| `jobs.py` | job planning, scheduling integration, submission/queue dispatch, and the crash-resumable **engine** (phase machine with resilience loop, verified release, and atomic idempotent primary archival). |
| `remote/runner.py` | VM supervisor: heartbeat, STOP flag, max-hours watchdog, resume checkpoint SHA-256 verification, periodic Drive/API/relay sync, bounded resumable uploads, log secret redaction, and `drive_token.json` scrubbing on exit. |
| `storage.py` | centralized primary Drive tree (`ResearchCompute/{datasets,registry,runs,checkpoints,models,hf-cache,exports,archives}`), local APFS-locked dataset registry, atomic copy helper, cloud-copy verification, retention/prune, quota. |
| `gdrive.py` | Drive API on the laptop: one Personal-mode OAuth client per account in Keychain (`research-compute/drive/<alias>`), locked `drive_ids.json`, least-privilege per-version read-only sharing & secondary shortcuts, and short-lived primary access-token minting for job runtimes of any account (ADR-007). |
| `ledger.py` | SQLite (WAL, `busy_timeout=30000`, serialized first-boot init, `BEGIN IMMEDIATE` transactions, column allowlists, redacted events): usage samples, rates, availability, jobs, runtimes, events, reservations, queue, circuit breakers, account health, availability cache, scheduling decisions. |
| `reaper.py` | stops idle RCX runtimes, reports unmanaged orphans, restarts dead engines, reclaims stale reservations & dead queue claims, dispatches queued jobs, and inspects disabled accounts that still have open ledger runtimes. |
| `skills.py`, `doctor.py`, `util.py` | agent skill installation, structured health diagnostics (`doctor --json`), atomic writes, file locking, and centralized secret redaction. |

## Account isolation

The official CLI stores its OAuth token through `keyring` under one fixed service name. Two
accounts would overwrite each other's token. `rcx` runs the CLI with:

- `PYTHON_KEYRING_BACKEND=rcx_keyring.ProfileKeyring` and `RCX_COLAB_PROFILE=<account>`. The token is
  stored at `research-compute/colab/<account>/google-colab-cli` in the login Keychain. There is no
  profile, so there is no access (fail closed). The CLI's default global slot is never used.
- `--config state/profiles/<account>/sessions.json`, so each account has its own session state.
- `GOOGLE_APPLICATION_CREDENTIALS` is removed and `--auth adc` / `-c` are refused, so ambient
  credentials can never stand in for the selected account.

Drive API clients and refresh tokens are separate Keychain items per account
(`research-compute/drive/<account>`), used only by laptop-side `gdrive.py`. Each account authorises
only its own Personal-mode client (Google refuses any other account for it), and rcx refuses to
import one account's client for any other account.

**One storage, many compute accounts (ADR-007):**
- The primary (`config.storage_account()`) holds every durable byte. The account whose runtime computes is
  independent of it: `jobs.run_folder_names()` puts every run at `<primary drive_root>/runs/<repo>/<exp>/<job>`.
- When `[autonomy] drive_api_upload = true` (default) and Drive is not mounted, the laptop engine pushes a
  short-lived (~1 h) **primary** OAuth access token (`drive_token.json`, `0600`) to the runtime.
  - It refreshes the token about every 20 minutes until the run, final sync included, has ended, then blanks it.
  - `runner.py` scrubs the token and deletes the file at exit.
  - Refresh tokens and client secrets never leave the Keychain.
- With `drive_api_all_accounts = true` (default) this covers runtimes of non-primary accounts too. Those
  runtimes never mount Drive, because a mount would be their own Drive. Without the Drive API they fall back to
  the laptop relay.
- With `drive_api_all_accounts = false` (the ADR-005 isolation) non-primary runtimes get no primary token. They
  read per-version Viewer shares or use the laptop relay.

Other agents' credentials (Antigravity's `~/.gemini`, Claude Code and Codex configs) are never read or modified.

## Data flow

```
 laptop repo ──(git snapshot: tracked files only, secrets/data/venvs excluded, manifest + sha256)──┐
                                                                                                   ▼
 <install root>/runs/<job>/        snapshot.tar.gz, manifest.json ──(colab upload, 24 MB parts)──► VM /content/rcx/<job>/
                                                                                                   │ extract (safe paths only)
 primary Drive  My Drive/ResearchCompute/datasets/<name>/<ver> ──(Drive API or mount, sha256 check)──► VM SSD /content/rcx-data/<name>
                                                                                                   │
                                                                                     training process (RCX_* contract)
                                                                                                   │ checkpoints / outputs / logs / metrics
 primary Drive  ResearchCompute/runs/<repo>/<exp>/<job>/  ◄──(sync every 10 min + final, read-back)─┘
        │   _rcx/manifest.json (provenance), _rcx/files.json (sha256)
        ▼
 laptop  runs/<job>/outputs/  ◄──(chunked download, verified against files.json)── VM
 (any account's runtime: no mount; reads datasets and writes run files through the Drive API with the primary's
  short-lived token (ADR-007). Without primary Drive API access: laptop relay into the same primary tree)

 credentials: Keychain item per account ──► official CLI only (laptop). Never uploaded; nothing on the VM.
 money:      provider ccu-info (balance, rate, eligibility) ──► budget checks ──► approval ──► ledger
```

## Job lifecycle (engine phases, resumable)

`submitted → [queued] → datasets → provisioning → [waiting] → provisioned → uploaded → drive → launching → running → fetching → done`
(terminal alternatives: `refused`, `rejected`, `unavailable`, `aborted`, `failed`, `timeout`, `error`, `lost`, `stopped`, `cancelled`)

0. **Datasets** (only with `--data`, before any runtime exists). The primary's cloud copy of each
   dataset is verified (sha256 from the Drive API, or Drive for desktop's upload state without API
   access); an incomplete upload is waited for, a mismatch is `refused`. For a secondary job, rcx
   then shares exactly that dataset version read-only and creates the secondary's shortcut, and
   verifies the secondary's own view (RUNBOOK §5). Any failure: `refused`, nothing allocated.
1. **Provision.** For each candidate accelerator and candidate account (starting with the selected
   account, then failover accounts when `--account` is not pinned and `allow_account_failover = true`),
   the engine takes a per-account lock, reads a fresh provider-reported balance and concurrency,
   re-runs the budget check, and acquires an atomic SQLite reservation. If an account returns HTTP
   503, a usage/rate/concurrency limit, insufficient CU, ineligibility, or auth/restriction errors,
   the pending reservation is released immediately and the engine seamlessly tries the next enabled
   account — picking the **first account that grants access** and rewriting remote job paths cleanly
   (preserving zero primary tokens on secondary runtimes). If all candidate accounts fail in a round,
   it backs off with exponential jitter and retries until the deadline.
2. **Probe, then commit.** The engine measures the real burn rate (the provider's rate after minus
   before). If max_hours × the real rate exceeds the job budget, it releases the runtime right away (`aborted`).
3. **Upload.** The snapshot is split into 24 MB parts, plus `job.json`, `runner.py` and an
   optional secrets file that is deleted on the VM after it is read.
4. **Drive.** (Unattended grant-approved jobs: if nobody gives consent within
   `[autonomy] drive_consent_wait_minutes`, the job runs without the mount. The engine uploads
   datasets and resume checkpoints itself (`push_without_drive`), and every
   `checkpoint_sync_minutes` it pulls the runner's relay bundles, verifies their sha256, archives
   them into the primary storage and acknowledges them (`pull_relay`).) `colab drivemount` runs non-interactively. If Google needs consent, the consent
   URL goes to a notification and to `runs/<job>/drive_consent_url.txt` (0600). The browser opens
   once; the mount is retried for 10 min. If Drive is required and never mounts, the runtime is
   released. Primary Drive jobs are refused up front while Drive for desktop isn't syncing.
5. **Launch.** `colab exec --timeout 0` starts the runner in a busy kernel cell. Idle timeouts
   only apply when execution has finished, so the VM stays up while the job runs.
6. **Monitor.** Every ~45 s the engine downloads `status.json` (heartbeat, runs, GPU details) and tracks
   the estimated spend. It requests a graceful stop when the job budget or the account reserve is
   reached. A hard deadline of max_hours + 30 min applies.
7. **Fetch.** The runner first writes `_rcx/files.json` (sha256 of every run file) and reads the
   Drive copies back. The engine then downloads chunked artifacts (outputs, logs, metrics;
   checkpoints optional) and verifies each file against that manifest (`verified_files`,
   `mismatched_files`). Checkpoints remain on Drive.
8. **Primary copy.** A secondary-account job's outputs are copied into the primary Drive tree locally.
9. **Release, verified.** The engine runs `colab stop` by name and then checks the provider's
   session list for the endpoint. If the runtime is still listed, it retries by endpoint. The
   ledger interval is closed only once the runtime is gone. Otherwise "RELEASE NOT VERIFIED" is
   logged and notified, and the reaper keeps trying. Balance, burn rate and assignment count are
   recorded after release.

The engine runs detached under `caffeinate -i` and holds a per-job lock. If it dies, for example
because the laptop sleeps or the process is killed, `rcx monitor JOB` or the reaper restarts it,
and it continues from the recorded phase without creating a second runtime or a second runner (a restart
during launch trusts the detached launcher's `RCX_RUNNER_PID` line and waits for `status.json` before it
would ever launch again; a restart after a verified release finalises the job instead of monitoring it).
On the VM, the runner enforces max_hours on its own: SIGTERM, then SIGKILL after a grace period.
It also keeps syncing to Drive, so a job can survive the laptop disconnecting.

## Code contract

The runner sets `RCX_OUTPUT_DIR`, `RCX_CKPT_DIR`, `RCX_METRICS_DIR`, `RCX_LOG_DIR`, `RCX_DATA_DIR`, `RCX_DEVICE`,
`RCX_RESUME`, `RCX_PARAMS`, `RCX_JOB_ID` and `RCX_RUN_ID`. The same variables are set for local runs.

## Dependencies

- `--env-mode colab` (default) never reinstalls the CUDA stack (torch, TF, JAX, `nvidia-*`,
  `cuda-*`, triton).
  - A preinstalled package is kept when it satisfies the repo's *declared* requirement. Declared
    requirements travel as `# rcx-declared:` lines in the generated `rcx-requirements.txt`.
  - A preinstalled package that is only a transitive lock pin is also kept.
  - Only missing or incompatible packages are installed.
  - Sources, in order: `uv export` from `uv.lock`, then `pyproject`, then `requirements.txt`.
  - Why: the lock pins every transitive dependency, so reinstalling them would churn Colab's
    compiled stack (numpy ABI) and spend compute units on downloads. Before Phase III, torch
    2.15's `cuda-toolkit`/`cuda-bindings` pins slipped through and would have pulled in the whole
    CUDA wheel set.
- `locked`: installs everything exactly as pinned.
- `none`: installs nothing.

Nothing is ever installed globally on the Mac.

## Storage layout (primary Drive)

```
My Drive/ResearchCompute/
  datasets/<name>/<hash12>/       content-addressed versions (dedup by tree hash)
  registry/datasets*.json         names, versions, sizes, hashes, provenance (one file per writing machine)
  runs/<repo>/<experiment>/<job>/ outputs, checkpoints, logs, metrics, _rcx/ (status, env, manifest, files.json)
  checkpoints/                    shared / promoted checkpoint hierarchy
  models/   hf-cache/hub/   exports/<project>/   archives/   exchange/secondary/
```

The Colab runtime disk is treated as ephemeral. Everything that matters is synced to Drive while
the job runs and again at the end.
