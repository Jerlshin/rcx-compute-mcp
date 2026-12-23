# RCX CLI and Optional MCP Reference

RCX exposes a unified command-line interface (`rcx`) with structured `--json` output across
operational commands, a policy-guarded `colab` wrapper for raw Colab CLI access, and an optional
zero-dependency stdio MCP adapter (`rcx mcp serve`).

Every `--json` response is written as one JSON document to `stdout` (progress/warnings on `stderr`)
and scrubbed through `util.redact_obj()` to prevent accidental secret exposure.

---

## Account Registry & Authentication

| Command | Description | JSON Support |
|---|---|---|
| `rcx accounts list [--all]` | List configured accounts, roles, priorities, enabled state, tags, and registry validation summary | `--json` |
| `rcx accounts status [--live]` | Non-allocating health, auth verification, balance, slots, and breaker status across accounts | `--json` |
| `rcx accounts add ALIAS --email EMAIL [opts]` | Dynamically add an account (`--role secondary\|primary`, `--priority N`, `--quota-project ID`, `--max-concurrent N`, `--reserve-cu X`, `--max-job-cu X`, `--max-job-hours X`, `--monthly-cu-cap X`, `--allow-accel A,B`, `--deny-accel C`, `--tag T`, `--disabled`) | `--json` |
| `rcx accounts enable ALIAS` | Re-enable a disabled account without deleting credentials or ledger history | `--json` |
| `rcx accounts disable ALIAS` | Disable an account for new allocations (reaper continues monitoring any open runtimes) | `--json` |
| `rcx accounts remove ALIAS [--force]` | Remove a non-primary account from `config.toml` (refuses removing primary or accounts with active runtimes unless `--force`) | `--json` |
| `rcx auth login ACCOUNT [--force]` | Human-only interactive TTY OAuth sign-in into isolated Keychain profile `research-compute/colab/<ACCOUNT>/google-colab-cli` | — |
| `rcx auth logout ACCOUNT` | Sign out one account's isolated Keychain profile only | — |
| `rcx auth status` | Live identity verification + provider balance, burn rate, and active assignments across accounts | `--json` |
| `rcx public-api setup [ALIAS] [--project ID]` | Enable `colaboratory.googleapis.com` on each account's GCP quota project (free, no billing) and persist `quota_project` in `config.toml` | `--json` |
| `rcx public-api status [ALIAS]` | Verify Colab Public API readiness, subscription tier, eligible runtime specs, and active Public API runtimes | `--json` |

---

## Configuration & Migration

| Command | Description | JSON Support |
|---|---|---|
| `rcx config validate` | Validate all registry invariants (exactly one enabled primary, unique emails, valid aliases/limits/modes) | `--json` |
| `rcx config migrate [--dry-run]` | Idempotently migrate v1 config to schema v2 with automatic `0600` backup under `state/config-backups/` | `--json` |
| `rcx config rollback [--from FILE]` | Restore a previous `config.toml` backup cleanly after validation | `--json` |

---

## Resource Inventory, Planning & Execution

| Command | Description | JSON Support |
|---|---|---|
| `rcx capacity [--live] [--accelerator ACC]` | Unified fleet inventory: per-account status, local capabilities, queue/reservation summary, and observability-only non-transferable CU aggregate | `--json` |
| `rcx plan [opts] -- CMD` | Explainable routing + scheduling plan (selected account, accelerator order, score breakdown, policy checks, worst-case CU, no side effects) | `--json` |
| `rcx run [opts] -- CMD` | Submit local or cloud job (`--target auto\|cpu\|mps\|mlx\|colab`, `--gpu auto\|T4\|L4\|A100\|G4\|H100\|V5E1\|V6E1`, `--fallback-gpu ...`, `--account ALIAS`, `--accounts A,B`, `--schedule-mode MODE`, `--priority 0..100`, `--queue`, `--adopt`, `--endpoint EP`, `--max-hours H`, `--budget-cu C`, `--data REF`, `--wait`, `--dry-run`) | `--json` |
| `rcx adopt JOB [--account ALIAS] [--endpoint EP]` | Opt-in handoff of an existing live unmanaged Colab runtime (e.g., Web UI) to a waiting or provisioning job | `--json` |
| `rcx sweep [opts] -- CMD` | Expand parameter grid (`--grid k=v1,v2 --seeds 1,2`) into independent jobs | `--json` |
| `rcx status JOB` | Detailed job state, timeline, GPU metadata, scheduling rationale, `failure_classification`, `retry_status`, release verification, and `artifact_locations` | `--json` |
| `rcx jobs [--limit N]` | List recent jobs across all accounts and local runs | `--json` |
| `rcx logs JOB [-n LINES] [-f]` | Inspect engine and remote execution logs | — |
| `rcx wait JOB [--timeout SEC]` | Bounded wait for job completion | `--json` |
| `rcx stop JOB [--now]` | Cancel a queued/waiting job immediately or request graceful SIGTERM + final sync + verified release on a running job | — |
| `rcx resume JOB [--account ALIAS] [--gpu ACC] [--max-hours H]` | Create a new job from the same snapshot restoring verified checkpoints from primary Drive (`RCX_RESUME=1`); supports cross-account resume on any explicitly chosen account | `--json` |
| `rcx monitor JOB` | Restart a detached engine for an active job after laptop sleep or crash | — |

### Scheduling Modes (`--schedule-mode`)

| Mode | Behavior |
|---|---|
| `explicit` | Strictly pins to `--account` (or `[defaults].account`) with no cross-account failover. |
| `primary_preference` | Default. Prefers the designated primary account (`role = "primary"`) first for fast direct Drive API transfers, and seamlessly fails over across remaining enabled accounts when primary is busy, out of CU, or returns 503/usage errors. |
| `lowest_cost` | Evaluates enabled/authorized pool prioritizing lowest estimated CU cost. |
| `earliest_available` | Evaluates enabled/authorized pool prioritizing highest historical availability reliability and healthy breakers. |
| `load_aware` | Evaluates enabled/authorized pool prioritizing lowest current concurrency utilization and fair recent share. |
| `authorized_multi_account` | Balanced multi-factor scoring across all enabled or `--accounts`-scoped accounts. |

> **Seamless Failover & Pinning:** By default (`[scheduling] allow_multi_account = true`,
> `allow_account_failover = true`), unpinned runs automatically try remaining enabled accounts
> sequentially on HTTP 503, usage/rate/concurrency limits, insufficient CU, or ineligibility, and
> pick the first account that grants access (never parallel races). Pass `--account <alias>` to pin
> one account, or set `allow_account_failover = false` in `config.toml` to disable switching.

---

## Persistent Priority Queue

| Command | Description | JSON Support |
|---|---|---|
| `rcx queue [list] [--all] [--account ALIAS]` | Show queued/claimed jobs and active/reserved atomic resource reservations | `--json` |
| `rcx queue dispatch [--max N] [--account ALIAS]` | Reclaim dead claims and dispatch eligible queued jobs up to concurrency caps | `--json` |
| `rcx queue cancel JOB` | Cancel a queued job and release any pending reservation | `--json` |

---

## Budget, Usage, Approvals & Diagnostics

| Command | Description | JSON Support |
|---|---|---|
| `rcx usage [--live]` | Provider-reported balance, burn rate, and active assignments per enabled account | `--json` |
| `rcx budget` | Effective budget constraints, active reservations, and monthly estimated usage per account | `--json` |
| `rcx gpus` | Accelerator catalog, provider eligibility, observed burn rates, reliability scores, and circuit breaker states | `--json` |
| `rcx approve [opts]` / `rcx grants [--revoke ID]` | Create or manage HMAC-signed spending grants (used when `[approval] mode = "ask"`) | `--json` |
| `rcx repo authorize\|list\|revoke` | Manage repository upload authorizations and data classifications | `--json` |
| `rcx snapshot [--show]` | Preview exact files, exclusions, and SHA-256 manifest that would be uploaded | `--json` |
| `rcx doctor [--live]` | Whole-system health, registry validation, breakers, queue, storage, Drive API, and skills diagnostics | `--json` |
| `rcx reap [--dry-run] [--quiet]` | Stop idle RCX-owned runtimes, report unmanaged orphans, restart dead engines, reclaim stale reservations/queue claims, and inspect disabled accounts with open runtimes | — |
| `rcx reaper status\|install\|uninstall` | Run `rcx reap` periodically: LaunchAgent `com.user.research-compute.reaper` on macOS, a Task Scheduler task on Windows | — |

---

## Centralized Primary Storage & Datasets

| Command | Description | JSON Support |
|---|---|---|
| `rcx storage init\|status\|quota\|prune` | Initialize, inspect, check quota, or prune primary `ResearchCompute/` hierarchy | `--json` |
| `rcx data add PATH --name NAME [--classification ...]` | Content-hash, deduplicate, and copy a versioned dataset into primary storage | `--json` |
| `rcx data list\|verify NAME` | List registered datasets or verify primary cloud SHA-256 checksums and recorded shares | `--json` |
| `rcx data share NAME --to ACCOUNT` | Grant least-privilege Viewer share on one dataset version + verified shortcut on target secondary account | — |
| `rcx data unshare NAME --to ACCOUNT` | Revoke Viewer share and delete shortcut on target secondary account | — |
| `rcx data restore NAME[@VERSION] DEST` | Download a registered dataset and verify count, size and SHA-256; resumable; never overwrites other content | `--json` |
| `rcx host [claim [--registry]]` | This machine: devices, credential store, storage mode, registry file; `claim` takes over a moved state directory or `registry/datasets.json` | `--json` |
| `rcx drive setup\|login\|logout\|status` | Configure per-account Personal-mode Drive API OAuth client and token in Keychain | `--json` |

---

## Structured JSON Fields (`rcx status JOB --json`)

Machine-readable job status includes:

- `id`, `state`, `account`, `target`, `accelerator`, `session`, `created`, `updated`
- `scheduling`: `{decision_id, mode, selected_account, selected_accelerator, rationale, policy_checks, candidates}`
- `failure_classification`: `{kind, retryable, allow_same_account_fallback, allow_provider_failover, summary, action_hint, http_status}` (when failures occurred)
- `retry_status`: `{attempt, ambiguous_attempts, backoff_s, next_try, deadline, last_failure_kind, waiting_for}` (while retrying)
- `release`: `{verified, attempts, still_present, balance_after, rate_after, assignments_after}`
- `artifact_locations`: `{local_dir, outputs_dir, primary_drive_dir, drive_api_folder}`

---

## Optional MCP Server Adapter (`rcx mcp`)

RCX includes an optional, zero-dependency JSON-RPC 2.0 stdio MCP server adapter delegating
directly to the shared RCX core (see [ADR-006](adr/ADR-006-optional-mcp-adapter.md)).

```bash
rcx mcp info --json   # inspect exposed tools, resources, and client snippet
rcx mcp serve         # start JSON-RPC 2.0 MCP server on stdin/stdout
```

**Exposed MCP Tools (14):** `rcx_accounts_list`, `rcx_accounts_status`, `rcx_capacity`,
`rcx_plan`, `rcx_run`, `rcx_status` (with `storage`, `artifact_locations`, `persistence`), `rcx_logs`,
`rcx_pull`, `rcx_jobs`, `rcx_queue`, `rcx_usage`, `rcx_stop`, `rcx_resume`, `rcx_doctor`.

**Exposed MCP Resources (4):** `rcx://accounts`, `rcx://inventory`, `rcx://queue`, `rcx://jobs/active`.

**Deliberately Excluded from MCP:** Interactive OAuth login (`auth login`, `drive setup/login`),
billing (`colab pay`), and destructive account deletion remain terminal-only.
