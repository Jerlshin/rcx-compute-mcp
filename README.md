# rcx — research compute for AI coding agents

`rcx` is a local command-line layer that lets any AI coding agent (Claude Code, Codex, the
Antigravity CLI) run heavy research workloads from any repository on the right hardware: the
local Apple Silicon machine (CPU / MPS / MLX) or Google Colab GPUs and TPUs. It runs them under
your own Google accounts, with human approval, budget limits, durable checkpoints and verified
artifact retrieval.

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
        A["AI coding agents<br/>Claude Code · Codex · Antigravity"] -->|"SKILL.md → rcx CLI"| R["rcx<br/>router · budget · approval · engine"]
        U["You"] -->|"approval dialog"| R
        R --> L["Local runs<br/>CPU / MPS / MLX"]
        R --> G["colab guard<br/>(official google-colab-cli,<br/>one Keychain profile per account)"]
        R --> D["gdrive.py<br/>(Drive API, one Personal-mode<br/>OAuth client per account)"]
        R --> LED[("ledger.sqlite<br/>usage · jobs · runtimes")]
        K[("macOS login Keychain<br/>Colab + Drive tokens")] -.-> G & D
        FS["Drive for desktop<br/>(primary only)"]
    end
    subgraph Google
        P[("Primary Google Drive<br/>ResearchCompute/ (authoritative)")]
        S[("Secondary Google Drive<br/>ResearchCompute-shared/ shortcuts")]
        CP["Colab runtime<br/>(primary account)"]
        CS["Colab runtime<br/>(secondary account)"]
    end
    G -->|"new / upload / exec / stop"| CP & CS
    FS <-->|"sync"| P
    D -->|"read-only share of one<br/>dataset version + shortcut"| P & S
    CP <-->|"Drive mount"| P
    CS <-->|"Drive mount"| S
    S -. "shortcut → shared folder" .-> P
```

Credentials never leave the laptop: Colab and Drive tokens live in the macOS Keychain and are
used only by laptop-side processes. A runtime reaches data only through its own account's Drive
mount.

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

**Interfaces actually implemented:** the `rcx` CLI (with `--json` output), the guarded `colab`
command, and Agent Skills (`SKILL.md`). **There is no MCP server in this repository.** Agents use
rcx through their shell tool, guided by the skill.

## Security boundaries

- **Autonomous by default, bounded by budget.** With `[approval] mode = "auto"` (the default) nobody
  is asked: runs, sweeps and repositories are approved automatically and logged, and jobs never wait
  for Google's per-runtime Drive consent ([RUNBOOK §3](docs/RUNBOOK.md#3-approvals)). The budget
  limits gate every allocation. `mode = "ask"` restores per-run approval: a macOS dialog, or a
  signed, scoped, expiring grant.
- **Budget.** Before every allocation rcx reads the provider-reported compute-unit balance,
  burn rate and active runtimes, then enforces reserve, per-job, per-hour and concurrency limits.
  It never buys compute units and refuses `colab pay`.
- **Account isolation.** Each Google account has its own Keychain profile for the Colab CLI and its
  own Personal-mode OAuth client and token for the Drive API. rcx never switches accounts to get
  around a provider limit.
- **Data.** Snapshots exclude secrets, `.env`, keys, venvs, caches, data and weights, and a
  credential-looking file blocks the upload. Corporate or confidential data is never uploaded or
  shared. A secondary account sees only the dataset versions explicitly shared with it, read-only.
- **Not a sandbox.** These controls are a cooperative safeguard for agents using `rcx`/`colab`
  from `PATH`. They do not contain a process that deliberately bypasses them.

Details: [SECURITY.md](SECURITY.md) and [docs/POLICY.md](docs/POLICY.md).

## Installation

Requirements: macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/), one or two Google
accounts with Colab compute units (e.g. Google AI Pro), and optionally Google Drive for desktop
signed in as the primary account (it uploads datasets and outputs to the primary Drive).

```bash
git clone https://github.com/Jerlshin/rcx-compute-mcp.git ~/.research-compute
cd ~/.research-compute && ./install.sh
```

`install.sh` creates a private venv from `requirements.lock`, writes `config.toml` from
`config.example.toml`, links `rcx` and `colab` into `~/.local/bin`, and links the skills into the
agent skill directories. It never touches credentials. Full guide: [docs/INSTALL.md](docs/INSTALL.md).

## Initial configuration

Edit `config.toml`, which is local and never committed:

```toml
[accounts.primary]
email = "you@example.com"                         # owns the authoritative research storage
local_drive_mount = "~/Library/CloudStorage/GoogleDrive-you@example.com/My Drive"

[accounts.secondary]                              # optional
email = "you.second@example.com"
```

Budget limits, routing thresholds, agent skill directories and employer-path warnings are in the
same file (see `config.example.toml`).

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
- Accelerator availability varies by account and moment. rcx never switches accounts to get one.
- Google deletes OAuth clients unused for six months; re-create them as in RUNBOOK §5.
- The guard is cooperative, not a sandbox (see above).

The live acceptance record with verified, tested and unverified items is in
[docs/VERIFICATION.md](docs/VERIFICATION.md).

## Documentation

| document | contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | new machine, configuration, accounts, OAuth clients, skills, update, uninstall |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | operations: approvals, datasets, jobs, checkpoints, retrieval, cleanup, troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components, isolation, job lifecycle, storage layout |
| [docs/README.md](docs/README.md) | command and configuration reference |
| [docs/POLICY.md](docs/POLICY.md) | Google's rules and how each constraint is enforced |
| [docs/BACKUP.md](docs/BACKUP.md) | what to back up, restore and rollback |
| [SECURITY.md](SECURITY.md) | security model, secret handling, reporting |
| [docs/AUDIT.md](docs/AUDIT.md) · [docs/VERIFICATION.md](docs/VERIFICATION.md) · [docs/TRACEABILITY.md](docs/TRACEABILITY.md) · [docs/LIVE_ACCEPTANCE.md](docs/LIVE_ACCEPTANCE.md) | audit, evidence and acceptance record |

## Licence

No licence has been chosen for this project yet; until one is added, all rights are reserved by
the author. Third-party components keep their own licences: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
