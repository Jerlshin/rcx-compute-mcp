<div align="center">

# rcx

**Hybrid Local & Multi-Account Google Colab Compute Orchestrator**

*Run ML training, fine-tuning, sweeps, and batch inference from any local repository on Apple Silicon, a Windows NVIDIA GPU, or Google Colab GPUs/TPUs—with official Colab Public API LRO allocation, hard budget guardrails, durable checkpoints, and SHA-256 verified artifacts.*

[![CI](https://github.com/Jerlshin/rcx-compute-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Jerlshin/rcx-compute-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Jerlshin/rcx-compute-mcp?display_name=tag&sort=semver)](https://github.com/Jerlshin/rcx-compute-mcp/releases)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![macOS and Windows](https://img.shields.io/badge/platform-macOS%20%7C%20Windows-000000?logo=apple&logoColor=white)](#requirements)
[![Interfaces](https://img.shields.io/badge/interface-CLI%20%7C%20JSON%20%7C%20MCP-0A7EA4)](docs/CLI_REFERENCE.md)

[Features](#key-capabilities) · [Quick Start](#quick-start) · [Colab Public API](#fast-headless-gpus-via-colab-public-api) · [Architecture](#architecture) · [Workflows](#common-workflows) · [Security](#security-boundaries) · [Documentation](#documentation)

</div>

---

## Overview

`rcx` turns any local Git repository into a reproducible, budget-safe compute client across **your own machine (Apple Silicon `CPU` / `MPS` / `MLX`, or Windows `CPU` / `CUDA`)** and **1 to N Google Colab accounts (`T4`, `L4`, `A100`, `G4`, `H100`, `TPU v5e-1`, `v6e-1`)**.

Whether driven directly by researchers and ML engineers in a terminal, automated in shell pipelines, or invoked over structured `--json` / optional stdio MCP (`rcx mcp serve`), `rcx` enforces a single consistent lifecycle:

1. **Plan & Route** — Scores hardware fit, budget headroom, historical reliability, and data locality before spending a single compute unit (`rcx plan`).
2. **Allocate Reliably** — Uses Google's official Colab Public REST API (`colaboratory.googleapis.com` LRO with up to 200 s `:wait` polling and automatic `SHAPE_HIGHMEM` fallback) with seamless legacy Tunnel fallback and cross-account failover.
3. **Sync Cleanly** — Uploads an isolated repository snapshot (blocking credentials, `.env`, keys, venvs, and raw data), mounts or stages content-hashed datasets, and streams checkpoints to Google Drive.
4. **Verify & Release** — Downloads outputs with SHA-256 verification against the runtime manifest, stops the runtime via both CLI and Public API `DELETE`, and confirms with the provider that it is actually gone.

---

## Key Capabilities

| Capability | What `rcx` Does |
|---|---|
| **Official Colab Public API (LRO)** | Allocates via `colaboratory.googleapis.com/v1beta/runtimes` (`:wait` up to 200 s) instead of hitting legacy `/tun/m/assign`'s ~30 s HTTP 503 cutoff. Automatically tries `SHAPE_HIGHMEM` when `SHAPE_STANDARD` returns `NO_RUNTIMES` on dual-shape GPUs (`A100`, `T4`). |
| **1..N Account Orchestration** | Dynamic account registry (`schema = 2`) with one authoritative primary storage account and `0..N` independent compute accounts. Isolated macOS Keychain profiles per alias, atomic SQLite reservations, persistent priority queue, and 6 scheduling modes. |
| **Seamless Failover & Resilience** | 10-class failure taxonomy, circuit breakers, bounded exponential backoff, post-503 orphan assignment reconciliation, transient Keychain lock retry, and sequential failover across enabled accounts (or strict pinning via `--account`). |
| **Provider-Verified Budgets** | Checks live balance, burn rate, and active assignments before provisioning; enforces reserve floors, per-job CU/hour ceilings, and concurrency caps; never buys compute units (`colab pay` is hard-blocked). |
| **Durable Checkpoints & Storage** | Content-hashed, deduplicated datasets on primary Google Drive, direct Drive API uploads into the primary Drive from runtimes of every account (one storage, many compute accounts), laptop relay fallback, and bit-identical `rcx resume`. |
| **Optional Browser Runtime Adoption** | Explicitly hand off a live Web UI runtime to a waiting job (`rcx adopt JOB` or `rcx run --adopt`) without ever touching unmanaged sessions unless requested. |
| **CLI, JSON, Skills & Optional MCP** | Full `--json` output scrubbed for secrets across operational commands, guarded `colab` wrapper, agent skill bundles, and an optional zero-dependency stdio MCP adapter (`rcx mcp serve`). |

---

## Requirements

- **macOS on Apple Silicon** (login Keychain for per-account credential isolation, `caffeinate`, optional native approval dialogs), or **Windows 10/11 x64** (Credential Manager, Task Scheduler; see [docs/WINDOWS.md](docs/WINDOWS.md))
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** (installs Python 3.12 automatically if needed)
- **One or more Google accounts** with Colab compute units (e.g., Google AI Pro)
- *Optional (recommended):* [Google Drive for desktop](https://www.google.com/drive/download/) signed in as the `primary` account for authoritative dataset & artifact storage

---

## Quick Start

### 1. Install

#### Option A — Verified Release Tarball *(Recommended)*

```bash
VERSION=v1.2.0
curl -fsSLO "https://github.com/Jerlshin/rcx-compute-mcp/releases/download/${VERSION}/rcx-${VERSION}.tar.gz"
curl -fsSLO "https://github.com/Jerlshin/rcx-compute-mcp/releases/download/${VERSION}/SHA256SUMS.txt"
shasum -a 256 -c SHA256SUMS.txt

tar -xzf "rcx-${VERSION}.tar.gz"
mv "rcx-${VERSION}" ~/.research-compute
cd ~/.research-compute && ./install.sh
```

#### Option B — From Source (`main`)

```bash
git clone https://github.com/Jerlshin/rcx-compute-mcp.git ~/.research-compute
cd ~/.research-compute && ./install.sh
```

`install.sh` is idempotent and never touches credentials: it builds an isolated Python 3.12 `venv` from `requirements.lock`, initializes `config.toml` (`0600`) from `config.example.toml`, links `rcx` and guarded `colab` into `~/.local/bin`, and installs skill links.

### 2. Configure Accounts

Edit `~/.research-compute/config.toml` (mode `0600`, gitignored) or manage accounts via `rcx accounts add|enable|disable|remove`:

```toml
schema = 2

[defaults]
account = "primary"

[accounts.primary]
email = "you@example.com"                         # owns authoritative research storage
role = "primary"
enabled = true
priority = 10
local_drive_mount = "~/Library/CloudStorage/GoogleDrive-you@example.com/My Drive"

[accounts.secondary]                              # optional: add any number of compute accounts
email = "you.second@example.com"
role = "secondary"
enabled = true
priority = 20
```

> [!TIP]
> Upgrading from an earlier v1 config? Run `rcx config migrate --dry-run` followed by `rcx config migrate`—zero re-authentication required ([docs/MIGRATION.md](docs/MIGRATION.md)).

### 3. Authenticate & Enable Colab Public API

Sign-in is always a one-time human browser consent per account:

```bash
rcx auth login primary             # stores token in isolated Keychain profile "primary"
rcx auth login secondary           # repeat for any additional compute accounts

# Recommended: enable Google's official Colab Public API on each account's GCP project
# (free, no billing account required) for fast headless A100/GPU LRO allocation:
rcx public-api setup               # auto-detects Drive OAuth GCP project, or pass --project YOUR_PROJECT_ID
rcx public-api status

# Verify whole-system health:
rcx doctor --live
```

### 4. Plan and Run Your First Job

```bash
cd ~/src/my-research-repo
rcx repo authorize . --classification research
rcx plan --kind finetune --params-b 7 --method qlora --needs-cuda
rcx data add ./data/corpus --name corpus

rcx run --target colab --gpu A100 --max-hours 2 --budget-cu 25 --data corpus --wait -- python train.py

rcx status JOB                     # job state, GPU metadata, burn rate, release verification
rcx logs JOB -f                    # stream engine & remote logs
rcx usage                          # live balance, burn rate, active assignments
```

---

## Fast Headless GPUs via Colab Public API

Google's legacy CLI Tunnel endpoint (`/tun/m/assign`) frequently returns an HTML `HTTP 503` after ~30 seconds when provisioning scarce GPUs such as `A100` because backend `assignWithRetry` exceeds the frontend cutoff.

Configuring `quota_project` per account (via `rcx public-api setup`) enables `rcx` to allocate directly through **`colaboratory.googleapis.com/v1beta/runtimes`**:

- **Long-Running Operation (`:wait`)** polls up to 200 seconds without premature 30 s cutoffs.
- **Automatic High-RAM Pool Fallback** (`[capacity] allow_high_mem_fallback = true`): when `A100` (`SHAPE_STANDARD`) returns `NO_RUNTIMES`, `rcx` automatically tries `SHAPE_HIGHMEM` on the same account (still gated by your live CU budget).
- **Full CLI Compatibility**: resolves the canonical Tunnel endpoint ID from `/tun/m/assignments`, so `colab exec`, `upload`, `download`, `stop`, and direct Contents API transfers work seamlessly.
- **Graceful Degradation**: if a project lacks `colaboratory.googleapis.com` (`SERVICE_DISABLED` / `401` / `403`), `rcx` falls back transparently to legacy `colab new`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Local["Local Machine (macOS or Windows)"]
        U["Researchers · Scripts · Coding Agents"] -->|"rcx CLI · --json · optional MCP"| CORE["rcx Core<br/>registry · inventory · scheduler<br/>queue · budget · resilience · engine"]
        CORE --> LOC["Local Runner<br/>CPU · MPS · MLX"]
        CORE --> PUB["Colab Public API Helper<br/>(colaboratory.googleapis.com LRO<br/>per-account x-goog-user-project)"]
        CORE --> TUN["Guarded Colab CLI<br/>(google-colab-cli 0.8.1,<br/>isolated Keychain profile per alias)"]
        CORE --> DRV["Drive API Client<br/>(Personal-mode OAuth per alias)"]
        CORE --> DB[("ledger.sqlite (WAL)<br/>jobs · reservations · queue<br/>breakers · health · decisions")]
        KC[("OS credential store<br/>isolated per-account tokens")] -.-> PUB & TUN & DRV
        DFS["Google Drive for Desktop<br/>(primary account only)"]
    end
    subgraph Google["Google Cloud & Colab"]
        PD[("Primary Google Drive<br/>ResearchCompute/ (authoritative)")]
        SD[("Secondary Drives (0..N)<br/>only with drive_api_all_accounts = false")]
        CP["Primary Colab Runtime"]
        CS["Secondary Colab Runtimes (0..N)"]
    end
    PUB -->|"POST /v1beta/runtimes · :wait · DELETE"| CP & CS
    TUN -->|"exec · upload · download · stop"| CP & CS
    DFS <-->|"sync"| PD
    DRV -->|"per-version Viewer share + shortcut"| PD & SD
    CP <-->|"short-lived Drive API token or mount"| PD
    CS <-->|"Drive API, short-lived primary token (relay fallback)"| PD
    SD -. "read-only shortcut" .-> PD
```

<details>
<summary><strong>Sequence diagram: end-to-end cloud job lifecycle</strong></summary>

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller (CLI / MCP)
    participant R as rcx Engine (Local)
    participant PD as Primary Drive
    participant SD as Secondary Drive
    participant API as Colab Public API / Tunnel
    participant VM as Colab Runtime
    C->>R: rcx run --target colab --gpu A100 --data corpus -- python train.py
    R->>R: plan · clean snapshot (secrets excluded) · budget & reservation lock
    R->>PD: verify dataset SHA-256 (wait if Drive sync in progress)
    opt secondary account selected
        R->>PD: least-privilege Viewer share on dataset version (never public)
        R->>SD: create & verify ResearchCompute-shared shortcut
    end
    R->>API: POST /v1beta/runtimes (LRO :wait <=200s; SHAPE_HIGHMEM fallback on NO_RUNTIMES)
    API-->>R: live runtime + resolved Tunnel endpoint
    R->>VM: measure live burn rate, upload snapshot + runner, stage verified dataset
    VM->>PD: periodic checkpoints & outputs (direct Drive API from any account; relay fallback)
    R->>VM: fetch outputs & verify SHA-256 against manifest
    R->>PD: archive secondary outputs to primary storage & re-verify
    R->>API: colab stop + Public API DELETE, confirm endpoint absent from provider
```

</details>

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component internals, state schema, and ADRs.

---

## Common Workflows

<details>
<summary><strong>1. Resumable Training & the <code>RCX_*</code> Runtime Contract</strong></summary>

Your training script stays framework-agnostic by reading standard environment variables injected by `rcx`:

| Variable | Purpose |
|---|---|
| `RCX_DATA_DIR` | Verified read-only dataset staging directory on fast local SSD |
| `RCX_OUTPUT_DIR` | Final artifacts directory (synced & SHA-256 verified back to primary storage) |
| `RCX_CKPT_DIR` | Periodic checkpoint directory (synced every `checkpoint_sync_minutes`) |
| `RCX_RESUME` | Set to `1` when launched via `rcx resume JOB` with verified checkpoints restored |

```bash
# Run an acceptance benchmark right out of this repository:
cd ~/.research-compute/examples/acceptance
rcx run --target colab --gpu T4 --kind smoke --max-hours 0.15 --budget-cu 0.3 --wait -- bash acceptance.sh

# Resume from the latest verified checkpoint (even on a different account or GPU):
rcx resume JOB --gpu A100 --max-hours 4
```

</details>

<details>
<summary><strong>2. Multi-Account Scheduling, Priority Queues & Parameter Sweeps</strong></summary>

```bash
# Inspect live capacity, CU balances, active slots, and circuit breakers across all accounts:
rcx capacity --live

# Expand a hyperparameter grid across accounts using load-aware scheduling:
rcx sweep --target colab --gpu L4 --schedule-mode load_aware \
  --grid lr=1e-4,3e-4 --seeds 1,2,3 --max-hours 2 --budget-cu 6 -- \
  python train.py --lr {lr} --seed {seed}

# Enqueue jobs into the persistent priority queue and dispatch up to concurrency limits:
rcx run --queue --priority 80 --target colab --gpu A100 -- python train.py
rcx queue --json
rcx queue dispatch
```

</details>

<details>
<summary><strong>3. Adopting a Live Browser Runtime (Opt-In)</strong></summary>

`rcx` never touches unmanaged browser runtimes unless you explicitly opt in:

```bash
# Attach a runtime you connected in https://colab.research.google.com/ to a waiting job:
rcx adopt JOB [--account ALIAS] [--endpoint EP]

# Or launch directly onto an existing unmanaged runtime:
rcx run --gpu A100 --adopt -- python train.py
```

</details>

<details>
<summary><strong>4. Optional Zero-Dependency MCP Server & Agent Skills</strong></summary>

`rcx` works standalone from any terminal. For MCP-compatible clients, start the built-in stdio adapter (delegates directly to `rcx` core with zero duplicated logic — [ADR-006](docs/adr/ADR-006-optional-mcp-adapter.md)):

```bash
rcx mcp serve
```

| Client / Target | Integration |
|---|---|
| Humans & Shell Scripts | Direct `rcx` CLI (`--json` on every operational command) |
| MCP Clients | `rcx mcp serve` (stdio JSON-RPC) |
| Coding Agent Skills | `rcx skills install` links `research-compute` + `colab-operator` skills into configured `[agents] skill_dirs` |
| Local Compute | Apple Silicon `CPU`, `MPS`, `MLX`, or Windows `CPU` and NVIDIA `CUDA`, in the repository's own environment |
| Google Colab | `T4`, `L4`, `A100` (Standard & High-RAM), `G4`, `H100`, `TPU v5e-1`, `v6e-1` (as entitled) |

</details>

---

## Security Boundaries

> [!IMPORTANT]
> `rcx` is a cooperative policy-enforcing guardrail for tools using `rcx` / `colab` from `PATH`. It is **not** an OS sandbox against a process that intentionally bypasses it.

- **Keychain-only long-lived secrets:** Colab OAuth tokens, Drive refresh tokens, OAuth client secrets, and approval HMAC keys never leave macOS login Keychain and are never printed to stdout/stderr.
- **One storage, many compute accounts:** every runtime, whichever account computes, writes to the primary Drive with only a short-lived (~1 h, `0600`, scrubbed on exit) primary access token; refresh tokens and client secrets never leave the Keychain. `[autonomy] drive_api_all_accounts = false` restores strict isolation (no primary token on non-primary runtimes).
- **Snapshot hygiene:** Uploads automatically exclude `.env`, keys, secrets, caches, virtualenvs, and data directories; credential-like files fail closed before upload.
- **Budget-bounded autonomy:** Default `[approval] mode = "auto"` logs every run and gates allocations strictly on `[budget]` limits. Set `[approval] mode = "ask"` for native macOS confirmation dialogs or HMAC-signed scoped grants (`rcx approve`).

Full threat model and policy details: [SECURITY.md](SECURITY.md) · [docs/POLICY.md](docs/POLICY.md) · [docs/SECURITY_RELIABILITY_AUDIT.md](docs/SECURITY_RELIABILITY_AUDIT.md).

---

## Testing & Building a Release

The entire test suite (`147` tests) runs against fake Colab CLI, fake VM filesystem, and in-memory Drive API doubles—it requires **zero credentials** and **cannot allocate cloud compute**.

```bash
# Run full test suite (matches CI):
uv run --no-project --python 3.12 --with pytest --with-requirements requirements.lock \
  pytest -q -p no:cacheprovider tests

# Static checks, privacy audit, and secret scan:
uvx ruff@0.9.10 check --select E9,F --target-version py312 src tests scripts examples
python3 scripts/privacy_check.py
gitleaks detect --no-git --source . --redact

# Build a deterministic release tarball + SHA-256 manifest locally:
./scripts/build_release.sh
```

---

## Known Limitations

- **macOS and Windows hosts:** Linux runs the test suite but is not a supported desktop host. Budgets are per machine when several machines share accounts ([docs/WINDOWS.md](docs/WINDOWS.md#a-mac-and-a-pc-with-the-same-accounts)).
- **Sub-unit CU reporting:** Colab reports account CU balances as integers; sub-unit costs are calculated from observed provider burn rate × wall time.
- **Declared monthly quotas:** Google does not expose monthly CU grants or renewal dates via API; configure them manually if desired.
- **Drive API token refresh:** Direct Drive uploads (from any account's runtime) refresh a 1-hour access token from the laptop; while the laptop sleeps the runtime keeps files locally and catches up after reconnecting. The laptop relay (~2.4 MB/s) is only used without primary Drive API access.
- **Personal-mode Drive OAuth expiry:** Google deletes unused Personal-mode OAuth clients after 6 months of inactivity; re-create via [docs/RUNBOOK.md §5](docs/RUNBOOK.md#5-drive-api-setup-and-legacy-secondary-dataset-access).

---

## Documentation

| Document | Contents |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | Release history and versioned changes |
| [docs/INSTALL.md](docs/INSTALL.md) | Full setup: accounts, Colab Public API, Drive API, skills, reaper, upgrades |
| [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) | Complete CLI command matrix, `--json` schemas, and `rcx mcp serve` |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System internals, N-account isolation, scheduler, queue, resilience, storage |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Day-2 operations: accounts, queues, approvals, datasets, checkpoints, troubleshooting |
| [docs/MIGRATION.md](docs/MIGRATION.md) | Idempotent v1 → v2 config migration, validation, backup, and rollback |
| [docs/POLICY.md](docs/POLICY.md) | Provider abstraction, compliance boundaries, and anti-circumvention controls |
| [docs/SECURITY_RELIABILITY_AUDIT.md](docs/SECURITY_RELIABILITY_AUDIT.md) | Security & reliability audit, token boundaries, residual risks |
| [docs/BENCHMARK_STRESS_REPORT.md](docs/BENCHMARK_STRESS_REPORT.md) | Measured inventory, reservation, queue, resilience, and scheduler benchmarks |
| [docs/adr/](docs/adr/ADR-001-dynamic-account-registry.md) | Architectural Decision Records (`ADR-001` through `ADR-006`) |
| [docs/BACKUP.md](docs/BACKUP.md) · [SECURITY.md](SECURITY.md) | Backup/rollback procedures and security reporting policy |

---

## Licence

No open-source licence has been chosen yet; until one is added, all rights are reserved by the author. Third-party components retain their respective licences—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
