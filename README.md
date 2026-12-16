# rcx — research compute for AI coding agents

`rcx` is a local multi-account research compute orchestration platform that lets any AI coding agent
(Claude Code, Codex, the Antigravity CLI) run heavy research workloads from any repository on the
right hardware: the local Apple Silicon machine (CPU / MPS / MLX) or Google Colab GPUs and TPUs
across **any number of configured Google accounts** (1, 2, 4, 10+, with one designated authoritative
primary storage account and zero or more independent secondary compute accounts). It runs them with
explainable scheduling, atomic reservations, persistent priority queues, 10-class provisioning
resilience, durable checkpoints, and verified artifact retrieval.

**Why it exists.** Coding agents are good at writing training code and bad at paying for compute
safely. Left alone, an agent either stays on the laptop or needs raw cloud access with nobody
watching the meter. rcx gives every agent one shared, policy-enforcing interface:

- the agent asks `rcx plan` where a workload should run;
- you approve the cost in a native dialog;
- rcx provisions the runtime, ships a clean snapshot of the repository, stages verified datasets,
  keeps checkpoints on Google Drive, brings results back with sha256 checks, and releases the
  runtime, checking with the provider that it is really gone.

## Contents

- [Architecture](#architecture)
- [Supported agents and execution environments](#supported-agents-and-execution-environments)
- [Security boundaries](#security-boundaries)
- [Installation](#installation) · [Configuration](#initial-configuration) · [Authentication](#authentication)
- [Quick start](#quick-start) · [Examples](#research-workload-examples) · [Testing](#testing)
- [Known limitations](#known-limitations) · [Documentation](#documentation)

## Architecture

```mermaid
flowchart LR
    subgraph Mac["Local machine (macOS, Apple Silicon)"]
        A["AI coding agents<br/>Claude Code · Codex · Antigravity"] -->|"SKILL.md → rcx CLI / optional MCP"| R["rcx core<br/>registry · inventory · scheduler<br/>queue · budget · resilience · engine"]
        U["You"] -->|"approval / grants / config"| R
        R --> L["Local runs<br/>CPU / MPS / MLX"]
        R --> G["provider + colab guard<br/>(official google-colab-cli,<br/>isolated Keychain profile per alias)"]
        R --> D["gdrive.py<br/>(Drive API, Personal-mode<br/>OAuth client per alias)"]
        R --> LED[("ledger.sqlite (WAL)<br/>jobs · reservations · queue<br/>breakers · health · decisions")]
        K[("macOS login Keychain<br/>per-account Colab + Drive tokens")] -.-> G & D
        FS["Drive for desktop<br/>(primary account only)"]
    end
    subgraph Google
        P[("Primary Google Drive<br/>ResearchCompute/ (authoritative)")]
        SN[("Secondary Google Drives (0..N)<br/>ResearchCompute-shared/ shortcuts")]
        CP["Colab runtime<br/>(primary account)"]
        CS["Colab runtimes<br/>(secondary accounts 0..N)"]
    end
    G -->|"new / upload / exec / stop"| CP & CS
    FS <-->|"sync"| P
    D -->|"per-version Viewer share + shortcut"| P & SN
    CP <-->|"Drive mount or short-lived primary API token"| P
    CS <-->|"Drive mount / laptop relay (zero primary creds)"| SN
    SN -. "shortcut → shared dataset version" .-> P
```

Long-lived credentials (Colab tokens, Drive refresh tokens, OAuth client secrets, approval HMAC key)
never leave the macOS Keychain. Secondary runtimes never receive any primary credentials; primary
runtimes optionally receive only a short-lived (~1 h) primary-only Drive API access token (`0600`,
scrubbed on exit) when `[autonomy] drive_api_upload = true` (see [SECURITY.md](SECURITY.md)).

### Data flow of one cloud job

```mermaid
sequenceDiagram
    autonumber
    participant Ag as Agent
    participant R as rcx (laptop)
    participant H as You
    participant PD as Primary Drive
    participant SD as Secondary Drive
    participant VM as Colab runtime
    Ag->>R: rcx run --target colab --gpu T4 --data DATASET -- python train.py
    R->>R: plan · snapshot (secrets/data excluded) · budget check
    R->>H: approval dialog (cost, account, dataset share)
    H-->>R: approve
    R->>PD: verify the dataset's sha256 (Drive API); wait for an upload in progress
    opt secondary account
        R->>PD: reader permission on that one dataset version (no e-mail, never public)
        R->>SD: ResearchCompute-shared/datasets/NAME/VERSION shortcut (verified from the secondary's side)
    end
    R->>VM: colab new (fresh provider balance + concurrency re-check), measure burn rate
    R->>VM: upload snapshot + runner, mount the account's Drive
    VM->>VM: stage dataset to SSD, verify sha256, train (RCX_* contract)
    VM->>PD: checkpoints + outputs every 10 min (secondary: to its own Drive)
    R->>VM: fetch artifacts, verify against files.json
    R->>PD: secondary jobs: archive outputs into the primary tree, re-verify
    R->>VM: colab stop, then confirm the endpoint is gone from the provider's list
```

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Supported agents and execution environments

| | supported | how |
|---|---|---|
| Claude Code | yes, any number of account configs | `research-compute` + `colab-operator` skills linked into each skills dir |
| Codex | yes | skills in `~/.agents/skills` |
| Antigravity CLI | yes, also wrappers with their own `HOME` | skills in `~/.gemini/config/skills` |
| Other agents / humans | yes | plain `rcx …` commands |
| Local | Apple Silicon CPU, MPS, MLX | the repository's own environment (`uv run`, venv) |
| Google Colab | T4, L4, A100, G4, H100 GPUs; TPU v5e-1, v6e-1 (as your plan allows) | official `google-colab-cli` 0.8.1 |

**Interfaces implemented:** the `rcx` CLI (with structured `--json` output across all operational
commands), the guarded `colab` command, Agent Skills (`SKILL.md`), and an **optional**,
zero-dependency stdio MCP server adapter (`rcx mcp serve`) that delegates directly to the shared
RCX core without duplicating orchestration logic (see [ADR-006](docs/adr/ADR-006-optional-mcp-adapter.md)).
The MCP server is never required to use RCX.

## Security boundaries

- **Autonomous by default, bounded by budget.** With `[approval] mode = "auto"` (the default) nobody
  is asked: runs, sweeps and repositories are approved automatically and logged, and jobs never wait
  for Google's per-runtime Drive consent ([RUNBOOK §3](docs/RUNBOOK.md#3-approvals)). The budget
  limits gate every allocation. `mode = "ask"` restores per-run approval: a macOS dialog, or a
  signed, scoped, expiring grant.
- **Budget.** Before every allocation rcx reads the provider-reported compute-unit balance,
  burn rate and active runtimes, then enforces reserve, per-job, per-hour and concurrency limits.
  It never buys compute units and refuses `colab pay`.
- **Account isolation & seamless failover.** Each Google account has its own Keychain profile for
  the Colab CLI and its own Personal-mode OAuth client and token for the Drive API. By default
  (`[scheduling] allow_multi_account = true`, `allow_account_failover = true`), when `--account` is
  not pinned and an account hits HTTP 503, a usage/rate/concurrency limit, or low CU, rcx
  automatically tries the remaining enabled accounts sequentially and uses the first account that
  grants access. Pass `--account <alias>` to pin one account, or set `allow_account_failover = false`
  to opt out.
- **Data.** Snapshots exclude secrets, `.env`, keys, venvs, caches, data and weights, and a
  credential-looking file blocks the upload. Corporate or confidential data is never uploaded or
  shared. A secondary account sees only the dataset versions explicitly shared with it, read-only.
- **Not a sandbox.** These controls are a cooperative safeguard for agents using `rcx`/`colab`
  from `PATH`. They do not contain a process that deliberately bypasses them.

Details: [SECURITY.md](SECURITY.md) and [docs/POLICY.md](docs/POLICY.md).

## Installation

Requirements: macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/), one or more Google
accounts with Colab compute units (e.g. Google AI Pro), and optionally Google Drive for desktop
signed in as the primary account (it uploads datasets and archived outputs to the primary Drive).

```bash
git clone https://github.com/Jerlshin/rcx-compute-mcp.git ~/.research-compute
cd ~/.research-compute && ./install.sh
```

`install.sh` creates a private venv from `requirements.lock`, writes `config.toml` from
`config.example.toml`, links `rcx` and `colab` into `~/.local/bin`, and links the skills into the
agent skill directories. It never touches credentials. Full guide: [docs/INSTALL.md](docs/INSTALL.md).

## Initial configuration

Edit `config.toml` (local, mode `0600`, never committed) or manage accounts dynamically via
`rcx accounts add|enable|disable|remove`:

```toml
schema = 2

[defaults]
account = "primary"

[accounts.primary]
email = "you@example.com"                         # owns the authoritative research storage
role = "primary"
enabled = true
priority = 10
local_drive_mount = "~/Library/CloudStorage/GoogleDrive-you@example.com/My Drive"

[accounts.compute_02]                             # add any number of secondary compute accounts
email = "you.second@example.com"
role = "secondary"
enabled = true
priority = 20
```

Existing v1 two-account `config.toml` files continue working unchanged and can be upgraded
idempotently without re-authenticating via `rcx config migrate --dry-run` -> `rcx config migrate`
([docs/MIGRATION.md](docs/MIGRATION.md)). Budget limits, scheduling, resilience, agent skill
directories, and employer-path warnings live in the same file (see `config.example.toml`).

## Authentication

Every sign-in is a one-time browser consent by you. Agents can't do it.

```bash
rcx auth login primary          # Colab CLI token → Keychain profile "primary"
rcx auth login secondary
# Optional. Not needed by default (jobs get their data from the laptop): Drive API for Drive-mounted
# secondary jobs and API checksums. One Personal-mode OAuth client per account.
rcx drive setup primary --client-json ~/Downloads/client_secret_….json && rcx drive login primary
rcx drive setup secondary --client-json ~/Downloads/client_secret_….json && rcx drive login secondary
rcx doctor --live
```

Creating the Personal-mode clients takes about two minutes per account, with no billing, app
verification or publishing: [docs/RUNBOOK.md §5](docs/RUNBOOK.md#5-secondary-account-dataset-access-automatic-least-privilege).

## Quick start

```bash
cd ~/src/my-research-repo
rcx repo authorize . --classification research     # once per repo (approval dialog)
rcx plan --kind finetune --params-b 7 --method qlora --needs-cuda
rcx data add ./data/corpus --name corpus            # content-hashed, deduplicated, uploaded once
rcx run --target colab --gpu T4 --max-hours 2 --budget-cu 3 --data corpus --wait -- python train.py
rcx status JOB  ·  rcx logs JOB  ·  rcx stop JOB  ·  rcx resume JOB
rcx usage                                            # provider-reported balance and burn rate
```

Training code follows a small contract: read `RCX_DATA_DIR`, write to `RCX_OUTPUT_DIR` and
`RCX_CKPT_DIR`, and resume when `RCX_RESUME=1`. See
[skills/research-compute/SKILL.md](skills/research-compute/SKILL.md).

## Research workload examples

[`examples/acceptance/`](examples/acceptance/) is a small research-style repository used for the
live acceptance tests:
- a deterministic, resumable CNN trainer whose checkpoints carry every RNG state (bit-identical
  resume is verified);
- an environment probe (GPU, CUDA, VRAM);
- matmul, CNN and transformer benchmarks for CPU, MPS, MLX and CUDA.

```bash
cd examples/acceptance
rcx run --target colab --gpu T4 --kind smoke --max-hours 0.15 --budget-cu 0.3 --wait -- bash acceptance.sh
```

## Testing

```bash
uv run --no-project --python 3.12 --with pytest --with-requirements requirements.lock \
  pytest -q -p no:cacheprovider tests
python3 scripts/privacy_check.py        # no e-mails, home paths, OAuth IDs/secrets or tokens in tracked files
```

The suite uses a fake Colab CLI, a fake VM filesystem and an in-memory Drive API that enforces
the OAuth scope rules. It never touches a real account, Keychain item or runtime. CI
(`.github/workflows/ci.yml`) runs the suite, a lint pass, the privacy check and Gitleaks. It
needs no secrets and can't allocate compute.

## Known limitations

- macOS only (login Keychain, `osascript` dialogs, Drive for desktop paths).
- Google asks for Drive consent in the browser on every new Colab runtime that mounts Drive. rcx
  does not ask for it by default. Primary-account runtimes upload straight to Drive through the
  Drive API with a 1-hour token from the laptop, which must be running to refresh it. Secondary
  runtimes use the laptop relay, which manages about 2.4 MB/s. In mode `ask`, jobs you approve
  wait up to 10 minutes for the click.
- Colab reports the compute-unit balance only as an integer. Sub-unit costs are measured from the
  burn rate and wall time, not from the balance.
- The monthly allocation and renewal date are not exposed by Google; you declare them in config.
- Accelerator availability varies by account and moment. When `--account` is omitted and
  `[scheduling] allow_account_failover = true` (default), rcx fails over sequentially across all
  enabled configured accounts to pick the first available one (pin with `--account <alias>` or opt
  out via `allow_account_failover = false`).
- Google deletes OAuth clients unused for six months; re-create them as in RUNBOOK §5.
- The guard is cooperative, not a sandbox (see above).

The live acceptance record with verified, tested and unverified items is in
[docs/VERIFICATION.md](docs/VERIFICATION.md).

## Documentation

| document | contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components, N-account isolation, scheduler, queue, resilience, storage layout |
| [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) | complete CLI command matrix, structured `--json` schemas, optional MCP server |
| [docs/MIGRATION.md](docs/MIGRATION.md) | idempotent v1 → v2 migration, validation, backup, and rollback (zero re-auth) |
| [docs/INSTALL.md](docs/INSTALL.md) | new machine, configuration, 1..N accounts, OAuth clients, skills, update, uninstall |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | operations: accounts, queue, approvals, datasets, jobs, checkpoints, cleanup, troubleshooting |
| [docs/POLICY.md](docs/POLICY.md) | Google's rules, fail-closed Colab anti-circumvention enforcement, provider abstraction |
| [docs/SECURITY_RELIABILITY_AUDIT.md](docs/SECURITY_RELIABILITY_AUDIT.md) | security & reliability audit, Drive API token boundary reconciliation, residual risks |
| [docs/BENCHMARK_STRESS_REPORT.md](docs/BENCHMARK_STRESS_REPORT.md) | measured inventory, atomic reservation, fairness queue, resilience, and scheduler benchmarks |
| [docs/adr/](docs/adr/ADR-001-dynamic-account-registry.md) | Architectural Decision Records (`ADR-001` through `ADR-006`) |
| [docs/BACKUP.md](docs/BACKUP.md) | what to back up, restore, and rollback |
| [SECURITY.md](SECURITY.md) | security model, secret handling, reporting |
| [docs/README.md](docs/README.md) · [docs/AUDIT.md](docs/AUDIT.md) · [docs/VERIFICATION.md](docs/VERIFICATION.md) · [docs/TRACEABILITY.md](docs/TRACEABILITY.md) · [docs/LIVE_ACCEPTANCE.md](docs/LIVE_ACCEPTANCE.md) | reference overview, historical audit, evidence, and live acceptance plan |

## Licence

No licence has been chosen for this project yet; until one is added, all rights are reserved by
the author. Third-party components keep their own licences: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
