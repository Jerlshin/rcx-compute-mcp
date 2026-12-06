# Architecture

```
 agents / you ──► rcx (unified CLI) ──► router ──► local (CPU / MPS / MLX, repo's own env)
                    │                      └────► Colab job:
                    │   plan → snapshot → budget → approval → engine (detached, caffeinate)
                    │                                   │
                    │        official colab CLI (per-account Keychain profile, guarded)
                    │                                   ▼
                    │      Colab VM: runner.py (busy kernel cell) ── Drive mount ── primary/secondary Drive
                    │                                   │
                    └── ledger.sqlite ◄── status / usage / rates / GPUs ◄── monitor, fetch, release
 colab (guard) ──► same isolation + approval + budget for raw CLI use (colab-operator skill)
 reaper (LaunchAgent, 15 min) ──► idle stop, orphan report, dead-engine restart, ledger repair
```

## Components (`src/rcx/`)

| module | responsibility |
|---|---|
| `cli.py` | unified CLI (`rcx …`) |
| `paths.py`, `config.py` | layout and settings. Paths are derived from the *real* home directory, so agents that run with a different `$HOME` (e.g. a second-account wrapper) share one install. |
| `colabcli.py` | the only place that calls the official CLI. It sets the per-account keyring profile, the per-account session file (`--config`) and the real `HOME`, and it parses `usage` / `sessions` / `whoami`. |
| `rcx_keyring` | keyring backend. It namespaces the CLI's Keychain entry per account and **fails closed** when no valid profile is set. |
| `accounts.py` | auth manager. Sign-in runs in a TTY only and the identity is verified against the configured email. On a mismatch it signs out that profile only. It also reads the Drive quota. |
| `guard.py` | the `colab` on PATH. Runtime-creating commands (`new`, `run`, `ssh` without a session) need a verified account, a budget check and an approval. `pay`, `--auth adc`, `-c` and `update --install` are refused. Everything else passes straight through. |
| `approval.py` | `[approval] mode = "auto"` (default): every request is approved automatically and logged; the budget is the gate. Mode `ask` — approvals (in priority order): (1) a signed, scoped, expiring grant, (2) a macOS dialog, (3) a TTY prompt, which is used only when there is no GUI and the process isn't an agent. Agents never get (2) or (3): outside a grant they are **denied** at once (exit 77) and you are notified (`[autonomy] agent_dialogs` restores the dialog). Creating grants and authorising repos always need your click. Also handles repo authorisation, per repository or per folder tree. |
| `budget.py` | the provider-reported balance, burn rate and active runtimes (`colab usage`, read fresh for every decision). Local estimates are kept clearly labelled. Rate per accelerator comes from the observed burn-rate delta, falling back to a seed marked *unverified*. Checks: reserve, per-job cap, max hours, concurrency, optional monthly cap. |
| `router.py` | routing: local vs Colab, cheapest accelerator that fits the VRAM estimate, CUDA-only library detection, MLX. |
| `snapshot.py` | repo snapshot. Modes: committed (`git archive`), worktree, or explicit includes. Exclusion categories: secret-file, env/cache, data/weights, repo policy (`.rcxignore`, `.rcx.toml`), size. A content scan **blocks** on credentials. Output is a deterministic tar plus a manifest with sha256 and provenance (commit, dirty-diff hash, sanitized remote). |
| `jobs.py` | job planning, submission and the **engine** (an idempotent phase machine, below). |
| `remote/runner.py` | supervisor on the VM: heartbeat, STOP flag, max-hours watchdog, periodic Drive sync, dependency install, dataset and HF-cache staging, artifact packaging. |
| `storage.py` | primary Drive tree, content-hashed dataset registry with dedup and classification, cloud-copy verification, retention/prune (dry-run by default), quota. |
| `gdrive.py` | Drive API on the laptop only: one Personal-mode OAuth client per account (each in that account's own Google Cloud project), client and token in the Keychain (`research-compute/drive/<account>`), folder discovery by file ID, idempotent read-only dataset sharing and secondary shortcuts, verification from both accounts' side. |
| `ledger.py` | SQLite (WAL): usage samples, rate and GPU observations, availability, jobs, runtimes, events. |
| `reaper.py` | stops idle rcx/wrapper runtimes, *reports* orphans and never stops them, restarts dead engines, closes stale ledger rows. |
| `skills.py`, `doctor.py` | agent integration and health checks. |

## Account isolation

The official CLI stores its OAuth token through `keyring` under one fixed service name. Two
accounts would overwrite each other's token. `rcx` runs the CLI with:

- `PYTHON_KEYRING_BACKEND=rcx_keyring.ProfileKeyring` and `RCX_COLAB_PROFILE=<account>`. The token is
  stored at `research-compute/colab/<account>/google-colab-cli` in the login Keychain. There is no
  profile, so there is no access (fail closed). The CLI's default global slot is never used.
- `--config state/profiles/<account>/sessions.json`, so each account has its own session state.
- `GOOGLE_APPLICATION_CREDENTIALS` is removed and `--auth adc` / `-c` are refused, so ambient
  credentials can never stand in for the selected account.

Drive API clients and tokens are separate Keychain items per account (`research-compute/drive/<account>`),
used only by the laptop-side `gdrive.py`. Each account authorises only its own Personal-mode client
(Google refuses any other account for it), and rcx refuses to import one account's client for another. No Drive token, primary or secondary, is ever written to
a job file or sent to a runtime. Runtimes reach data only through their own account's Drive mount,
and a secondary runtime sees exactly the dataset versions shared with that account.

Other agents' credentials (Antigravity's `~/.gemini`, Claude Code and Codex configs) are never read or modified.

## Data flow

```
 laptop repo ──(git snapshot: tracked files only, secrets/data/venvs excluded, manifest + sha256)──┐
                                                                                                   ▼
 <install root>/runs/<job>/        snapshot.tar.gz, manifest.json ──(colab upload, 24 MB parts)──► VM /content/rcx/<job>/
                                                                                                   │ extract (safe paths only)
 primary Drive  My Drive/ResearchCompute/datasets/<name>/<ver> ──(Drive mount, cp, sha256 check)──► VM SSD /content/rcx-data/<name>
                                                                                                   │
                                                                                     training process (RCX_* contract)
                                                                                                   │ checkpoints / outputs / logs / metrics
 primary Drive  ResearchCompute/runs/<repo>/<exp>/<job>/  ◄──(sync every 10 min + final, read-back)─┘
        │   _rcx/manifest.json (provenance), _rcx/files.json (sha256)
        ▼
 laptop  runs/<job>/outputs/  ◄──(chunked download, verified against files.json)── VM
 (secondary account: its own ResearchCompute-secondary/ on its Drive; reads datasets only through the
  primary's Viewer share; results copied into the primary tree by the laptop)

 credentials: Keychain item per account ──► official CLI only (laptop). Never uploaded; nothing on the VM.
 money:      provider ccu-info (balance, rate, eligibility) ──► budget checks ──► approval ──► ledger
```

## Job lifecycle (engine phases, resumable)

`submitted → datasets → provisioning → provisioned → uploaded → drive → launching → running → fetching → done`
(terminal alternatives: `refused`, `rejected`, `unavailable`, `aborted`, `failed`, `timeout`, `error`, `lost`, `stopped`)

0. **Datasets** (only with `--data`, before any runtime exists). The primary's cloud copy of each
   dataset is verified (sha256 from the Drive API, or Drive for desktop's upload state without API
   access); an incomplete upload is waited for, a mismatch is `refused`. For a secondary job, rcx
   then shares exactly that dataset version read-only and creates the secondary's shortcut, and
   verifies the secondary's own view (RUNBOOK §5). Any failure: `refused`, nothing allocated.
1. **Provision.** The engine takes a per-account lock and reads a fresh, provider-reported balance
   and concurrency. It then re-runs the budget check for each accelerator. Eligibility comes from
   the provider's `ccu-info`. If the check fails, the job is `refused` and nothing is allocated.
   Otherwise the engine runs `colab new --gpu X` and records the runtime's endpoint. If the
   accelerator is unavailable, it tries the next `--fallback-gpu` on the **same account**; it
   never switches accounts.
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
and it continues from the recorded phase without creating a second runtime or a second runner.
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
  registry/datasets.json          names, versions, sizes, hashes, provenance
  runs/<repo>/<experiment>/<job>/ outputs, checkpoints, logs, metrics, _rcx/ (status, env, manifest, files.json)
  models/   hf-cache/hub/   exports/<project>/   archives/   exchange/secondary/
```

The Colab runtime disk is treated as ephemeral. Everything that matters is synced to Drive while
the job runs and again at the end.
