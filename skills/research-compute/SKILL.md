---
name: research-compute
description: Run research/ML workloads from any local repository on this machine's shared multi-account hybrid compute layer (`rcx`) - local Apple Silicon CPU/MPS/MLX, local Windows CPU/CUDA, or Google Colab GPUs/TPUs (T4, L4, A100, G4, H100, v5e1, v6e1) across any number of configured Google accounts with one authoritative primary Drive store - with routing, explainable scheduling, atomic reservations, persistent priority queues, failure classification, circuit breakers, cost estimates, automatic approval within budget limits, repo snapshots, checkpoints and verified artifact retrieval. Use whenever a task needs a GPU/TPU, CUDA-only libraries (bitsandbytes, unsloth, flash-attn, vllm), model training/fine-tuning (LoRA, QLoRA, SFT, DPO, distillation), large evaluation or batch inference, sweeps / multi-seed / ablations, Google Colab, or when local hardware is too small or slow. Also use for questions about compute units, accounts, capacity, queues, Colab runtimes or research storage.
---

# research-compute (`rcx`)

`rcx` is installed system-wide (`~/.research-compute`, on PATH via `~/.local/bin`). Every repo uses it
with zero per-repo setup. It supports **local compute (Apple Silicon CPU / MPS / MLX, or CPU / CUDA on Windows; `rcx host` lists the devices)** plus **any number of
configured cloud accounts** (`1, 2, 3, 4, ...` with arbitrary aliases) backed by one designated
`role = "primary"` Google Drive storage account. It wraps the **official Google Colab CLI** (`colab` on
PATH is behind the same policy guard). Prefer `rcx` for experiments: it adds snapshots, explainable
scheduling, atomic CU/slot reservations, persistent queues, failure classification, monitoring,
recovery and SHA-256 verified artifact retrieval.

## Hard rules (enforced by RCX; never try to bypass them)
1. **Keep cheap work local.** Tests, debugging, linting and small experiments run locally
   (`--kind test|debug|smoke` always stays local). Only use cloud GPUs when the workload needs it.
2. **Compute is pre-approved within budget limits.** With `[approval] mode = "auto"` (default),
   there is no human approval dialog. Always inspect with `rcx plan --json` (route, account, GPU,
   scheduling rationale, worst-case CU), then run `rcx run` / `rcx sweep` / `rcx resume`. Atomic
   reservations and per-account budgets (`reserve_cu`, `max_job_cu`, `max_hours`, `max_concurrent`,
   `monthly_cu_cap`) gate every allocation. Never edit `~/.research-compute/state/*`.
3. **Seamless multi-account orchestration & automatic failover:**
   - Run `rcx accounts list` or `rcx capacity --json` to see all configured accounts, roles,
     balances, and eligibility. Never assume account aliases are literally named `"primary"`/`"secondary"`.
   - When `--account` is omitted (default `[scheduling] allow_multi_account = true`,
     `allow_account_failover = true`), `rcx` prefers the primary account first (for fast direct Drive
     API transfers) and **automatically fails over across all other enabled accounts** on HTTP 503,
     usage/quota/rate limits, concurrency limits, insufficient CU, accelerator ineligibility, or
     auth/restriction errors, selecting the first account that grants access.
   - Pass `--account <alias>` to strictly pin a single account (no failover), or `--accounts a,b,...`
     to bound the candidate pool to specific accounts. Set `[scheduling] allow_account_failover = false`
     in `config.toml` if you want to disable automatic account switching.
   - Same-account accelerator fallback (`--gpu auto --vram-gb N` / `--fallback-gpu`) combines with
     cross-account failover: `rcx` tries the requested GPU across all enabled accounts first before
     falling back to smaller accelerators.
4. **Never** run `colab pay`, buy compute units or enable paid services. Never run `rcx auth login`,
   `rcx drive login`, `colab auth`, or `colab drivemount` yourself (they require interactive browser
   sign-in). If an account fails with `auth_failure`, ask the user to run `rcx auth login <alias>`.
5. **Data safety:** Snapshots exclude secrets, `.env*`, keys, venvs, caches, datasets and weights,
   and block uploads containing credentials. Never send employer/corporate/confidential repositories
   to the cloud. Runtimes only ever get a short-lived (~1 h) primary Drive access token, never a refresh
   token or client secret. Never use `--secret-env`
   unless the user asks.
6. **Local source stays authoritative:** Results land in `~/.research-compute/runs/<job>/outputs/`
   and in the single primary Google Drive (`My Drive/ResearchCompute/`). Never overwrite repo files
   automatically.
7. Always release runtimes cleanly: `rcx` verifies release against the provider. Use `rcx stop JOB`
   to cancel queued, waiting, or running jobs. Raw `colab new` sessions must end with `colab stop -s NAME`.

## Agent workflow (add `--json` to any operational command for one clean JSON doc on stdout)
```bash
rcx doctor --json                            # health + registry validation (add --live for online checks)
rcx accounts list --json                     # all configured accounts, roles, enabled state
rcx accounts status --live --json            # concurrent non-allocating health, auth, balances, eligibility
rcx capacity --json                          # fleet + per-account + local Apple Silicon + queue summary
rcx plan --json [opts] -- python train.py    # route + scheduling rationale + worst-case CU; zero side effects
rcx snapshot --show                          # exact file list & exclusions before upload
rcx run --json [opts] -- python train.py     # local or cloud -> returns job_id, account, accel, rationale
rcx run --gpu A100 --adopt -- python train.py  # adopt an existing unmanaged live runtime (e.g. Web UI)
rcx public-api status --json                 # check Colab Public API (colaboratory.googleapis.com) readiness
rcx public-api setup [ALIAS] [--project ID]  # enable Colab Public API on GCP quota project & save to config.toml
rcx adopt JOB [--account ALIAS] [--endpoint EP] # attach a browser-allocated runtime to a waiting job
rcx run --queue --priority 80 ...            # enqueue in persistent priority queue (dispatches up to limits)
rcx queue --json                             # inspect queued jobs (`rcx queue dispatch` triggers dispatch)
rcx jobs --json | rcx status JOB --json      # job state, failure_classification, retry_status, artifacts
rcx logs JOB -n 80 | rcx wait JOB --timeout 540
rcx stop JOB                                 # graceful stop (cancels queued/waiting jobs immediately)
rcx resume JOB [--account ALIAS]             # resume from primary Drive checkpoints (same snapshot)
rcx pull JOB [--checkpoints] [--path SUB]    # pull outputs/checkpoints from Drive to runs/<job>/outputs/
rcx usage --json | rcx gpus --json           # independent per-account CU balances & breaker/availability state
rcx runs prune                               # dry-run cleanup of old local runs/<job>/ dirs (--apply)
```

## Handling GPU scarcity, HTTP 503, usage limits & automatic failover
- Every provisioning error is classified (`failure_classification.kind` in `rcx status JOB --json`):
  - `transient_capacity` (HTTP 503) / `rate_limited` (HTTP 429 or GPU usage limit) /
    `concurrency_limit` (HTTP 412) / `insufficient_cu` / `accelerator_ineligible` (HTTP 400) /
    `auth_failure` / `account_restricted` / `network_failure`: when `--account` is not pinned and
    `allow_account_failover = true` (default), `rcx` immediately releases the failed account's
    reservation and tries the next enabled account, picking the first account that grants access.
  - If **all** enabled accounts fail in a round with retryable capacity/usage/concurrency errors,
    `rcx` backs off with bounded exponential jitter (30s–180s) up to `--capacity-wait MIN` (default
    180 min) and retries across all enabled accounts. Both timeouts and HTTP 503 reconcile newly
    created server sessions (including unnamed `[?]` assignments) before retrying so timed-out
    allocations are captured instead of leaked.
  - When an account has `quota_project` configured (`rcx public-api setup`), `rcx` allocates via
    Google's official Colab Public REST API (`colaboratory.googleapis.com/v1beta/runtimes` LRO with
    up to 200s wait deadline), avoiding the legacy `/tun/m/assign` ~30s HTTP 503 frontend cutoff,
    and automatically tries `SHAPE_HIGHMEM` if `SHAPE_STANDARD` returns `NO_RUNTIMES` on dual-shape
    GPUs (still gated by budget). If `colaboratory.googleapis.com` is not enabled on an account,
    `rcx` falls back seamlessly to the legacy Tunnel API, and you can also hand off a Web UI
    runtime via `rcx adopt JOB` or `rcx run --adopt` / `--endpoint EP`.
  - `ambiguous_provider` (e.g. HTTP 503 on a brand-new account with no prior confirmed allocation):
    fails over to other enabled accounts immediately; if all accounts are ambiguous, caps retries
    (`ambiguous_503_max_retries`) with an actionable ToS/verification hint.
  - `permanent_config`: fails fast immediately (switching accounts cannot fix blocked secrets or
    invalid flags).
- Persistent per-`(account, accelerator)` circuit breakers automatically deprioritize repeatedly
  failing GPUs when using `--gpu auto --vram-gb N`. Prefer omitting `--account` and passing
  `--gpu auto --vram-gb N` or `--fallback-gpu` for maximum automatic availability.
- Check `rcx gpus --json`, `rcx capacity --json`, or `rcx status JOB --json` (`account_failover`) to
  inspect failover history, circuit breakers, and per-account balances.

## Concurrent research workloads & queuing
- Independently authorized experiments can run concurrently across eligible accounts plus local Apple
  Silicon (e.g. Experiment A on `primary`, Experiment B on `--account compute_02`, Eval C `--target mps`,
  and Experiments D/E queued with `--queue --priority 70`).
- Atomic SQLite reservations prevent over-allocation and concurrent CU reserve overruns across
  simultaneous coding agent processes, even under different `$HOME` environments.

## Storage & autonomous Drive transfers
- One authoritative primary Google Drive (`My Drive/ResearchCompute/`): `datasets/`, `registry/`,
  `runs/<repo>/<experiment>/<job>/`, `checkpoints/`, `models/`, `hf-cache/hub/`, `exports/`, `archives/`.
- **One storage, many compute accounts.** Whichever account's GPU runs the job (chosen, scheduled or reached
  by failover), its runtime writes checkpoints and outputs straight into the primary Drive's
  `runs/<repo>/<experiment>/<job>/` through the Drive API (Google-internal speed), reads datasets and resume
  checkpoints from there, and shares the primary's `hf-cache/`. It uses a short-lived (~1 h) primary access
  token refreshed by the laptop and scrubbed on exit (refresh token and client secret never leave Keychain).
  Outputs download from Drive after GPU release with no 200 MB cap (`max_fetch_mb = 0`).
- The laptop relay (~2.4 MB/s, every `checkpoint_sync_minutes`) is only the fallback when the primary's Drive
  API access is not set up (`rcx drive status`; the user runs `rcx drive login <primary>`). If a job log says
  "laptop relay", tell the user that, rather than treating the secondary account as the cause.
- `rcx status JOB --json` → `artifact_locations` shows where outputs are; `rcx pull JOB [--checkpoints]`
  fetches them from the primary Drive for any account's job.

## Hardware & precision notes
- On **T4** (Turing, sm_75), use **fp16 autocast + GradScaler**, never bf16 (measured 21.9 vs 2.8
  TFLOP/s even though `torch.cuda.is_bf16_supported()` returns True). bf16 is fine on L4/A100/G4/H100
  and Apple Silicon MPS/MLX.
- T4 was ~2–3× local Apple M5 on small models (~1.32 CU/h measured); keep short workloads that fit
  in local unified memory local.

## Training code contract (identical locally and on cloud)
- Env vars: `RCX_OUTPUT_DIR`, `RCX_CKPT_DIR`, `RCX_METRICS_DIR`, `RCX_LOG_DIR`, `RCX_DATA_DIR`,
  `RCX_DEVICE` (`cuda|mps|mlx|cpu|tpu`), `RCX_RESUME=1`, `RCX_PARAMS`, `RCX_JOB_ID`, `RCX_RUN_ID`,
  `RCX_MANIFEST`.
- Write checkpoints atomically (tmp + rename) with full state (model, optimizer, scheduler, step,
  RNG), handle SIGTERM by saving, and fail loudly if `RCX_RESUME=1` finds no checkpoint.

## Account & config administration (human or user-requested)
- `rcx accounts add ALIAS --email EMAIL [--role secondary] [--priority 100] [--max-concurrent 2]`
- `rcx accounts disable ALIAS` / `rcx accounts enable ALIAS` / `rcx accounts remove ALIAS`
- `rcx config validate` / `rcx config migrate` / `rcx config rollback`
- Optional MCP adapter (not required; shares the exact same core): `rcx mcp info` / `rcx mcp serve`.

## Troubleshooting
`rcx doctor --json` · `rcx capacity --json` · `rcx gpus --json` · `rcx queue` · `rcx jobs` ·
`rcx reap --dry-run` · logs: `~/.research-compute/state/logs/rcx.log`,
`~/.research-compute/runs/<job>/engine.log` · docs: `~/.research-compute/docs/README.md`.
