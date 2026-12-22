# rcx reference

A system-wide hybrid compute layer for an Apple Silicon Mac or a Windows PC ([WINDOWS.md](WINDOWS.md), [PORTABILITY.md](PORTABILITY.md)). It works the same way from every
repository and every agent: Claude Code (any number of account configurations), Codex and the
Antigravity CLI (one or more accounts).

Each workload runs in one of two places:
- **locally**: Apple Silicon CPU, MPS or MLX, or Windows CPU or CUDA;
- **on Google Colab**: GPUs and TPUs through the **official Google Colab CLI** (`google-colab-cli`
  0.8.1), billed independently against **any number of separately signed-in Google accounts** (1, 2,
  4, 10+), with one designated authoritative primary storage account.

| role | config key | responsibility |
|---|---|---|
| `primary` (exactly 1 enabled) | `[accounts.<alias>] role = "primary"` | default compute, authoritative centralized Google Drive storage (`ResearchCompute/`) |
| `secondary` (0..N) | `[accounts.<alias>] role = "secondary"` | independent compute identities when explicitly chosen (`--account`) or explicitly authorized (`--accounts` / `allow_multi_account = true`) |

Other docs: [ARCHITECTURE](ARCHITECTURE.md) · [CLI_REFERENCE](CLI_REFERENCE.md) ·
[MIGRATION](MIGRATION.md) · [RUNBOOK](RUNBOOK.md) · [POLICY](POLICY.md) ·
[SECURITY_RELIABILITY_AUDIT](SECURITY_RELIABILITY_AUDIT.md) ·
[BENCHMARK_STRESS_REPORT](BENCHMARK_STRESS_REPORT.md) ·
[ADRs](adr/ADR-001-dynamic-account-registry.md).

## First-time setup (human, once per account)

Google sign-in needs a human, so agents cannot do these steps:

```bash
rcx auth login primary      # browser: choose <primary-account>, paste the code back
rcx auth login secondary    # browser: choose <secondary-account>
rcx auth status             # verified identities + provider-reported balance and burn rate
rcx doctor --live           # whole-system check
```
If the browser signs in with the wrong Google account, `rcx` detects it, signs **that profile
only** back out, and tells you. Neither Antigravity's nor any other sign-in is reused or changed.

Then, optionally:
- record each plan's monthly compute-unit allocation and deposit day in `~/.research-compute/config.toml`
  (`monthly_allocation_cu`, `renewal_day`). Google doesn't expose these through the CLI, and `rcx`
  labels them "declared" (see [AUDIT](AUDIT.md));
- (legacy isolation mode only, `drive_api_all_accounts = false`) give the secondary account read-only access to shared datasets ([RUNBOOK §5](RUNBOOK.md#5-drive-api-setup-and-legacy-secondary-dataset-access)).

## Daily use

```bash
cd ~/any/repo
rcx plan --params-b 8 --method qlora -- python train.py     # route + worst-case cost, no side effects
rcx snapshot --show                                         # exactly which files would be uploaded
rcx repo authorize . --classification research              # once per repo (you confirm in a dialog)
rcx run --gpu L4 --max-hours 2 -- python train.py           # approval dialog -> job id
rcx status JOB | rcx logs JOB | rcx wait JOB | rcx stop JOB | rcx resume JOB
rcx sweep --grid lr=1e-4,3e-4 --seeds 1,2,3 -- python train.py --lr {lr} --seed {seed}
rcx approve --gpus T4,L4 --max-jobs 5 --max-cu 30 --max-hours 3   # pre-approve a bounded batch
```

Results are stored in two places:
- `~/.research-compute/runs/<job>/outputs/`;
- the primary Google Drive under `My Drive/ResearchCompute/runs/<repo>/<experiment>/<job>/`.

Checkpoints sync to Drive every 10 minutes while a job runs. Nothing is ever written back into
your repository automatically.

Tests and debugging (`--kind test|debug|smoke`) always run locally. A job goes to Colab only when
it needs to:
- CUDA-only libraries;
- more memory than the laptop has (about 9 GB of usable unified memory for ML);
- a long run;
- or you name a GPU explicitly.

## Agents

All eight agent accounts get two skills, linked from one canonical copy in
`<install root>/skills/`:
- `research-compute`: how to use `rcx`, the rules, and the contract for training code;
- `colab-operator`: Google's official skill, with a short note on the local policy added at the top.

| agent | skill directory |
|---|---|
| Claude Code | `~/.claude/skills/` (or a shared directory your account configs link to) |
| Codex and other open-standard agents | `~/.agents/skills/` |
| Antigravity CLI | `~/.gemini/config/skills/` |

The list lives in `config.toml` `[agents] skill_dirs`; `rcx skills install` links into each one
whose parent exists and never overwrites anything.

The `colab` command on `PATH` is the official CLI behind a guard:
- it selects the account (`RCX_ACCOUNT`);
- it asks for approval and checks the budget before creating a runtime;
- it refuses `pay`, `--auth adc` and `-c`.

Agents can therefore follow Google's own skill safely.

Machine-readable output: add `--json` to `accounts`, `capacity`, `plan`, `run`, `sweep`, `queue`,
`status`, `jobs`, `usage`, `budget`, `gpus`, `grants`, `auth status`, `config`, `doctor`, `repo list`,
`snapshot`, `storage status|quota`, `data add|list|verify`, or `mcp info`. You get one redacted JSON
document on stdout, with progress on stderr. An optional zero-dependency stdio MCP adapter is also
available via `rcx mcp serve` (see [CLI_REFERENCE](CLI_REFERENCE.md)).

## Reference configurations (§9): what is tested and what isn't

None of these downloads a large model or dataset. Each uses only the repo's own environment.

| use | command | status |
|---|---|---|
| local development (MPS / MLX / CPU) | `rcx run --target mps --kind debug -- uv run python train.py` | **tested locally**: `acceptance/`, CPU/MPS/MLX benchmarks |
| checkpoint / resume contract | `acceptance/train.py` (`--mode reference\|interrupt\|resume`), `rcx resume JOB` | **tested live** (T4, 2026-12-05): A interrupted at step 100, B resumed on another T4 from Drive, bit-identical to the uninterrupted run; also tested locally |
| secondary account with a primary dataset | `rcx run --gpu T4 --account secondary --data NAME -- python train.py` | automatic read-only share + shortcut through the Drive API (RUNBOOK §5): **tested with the fake Drive**; live test C below |
| remote CV training (T4) | `rcx run --gpu T4 --max-hours 1 --data NAME -- python train.py` | **tested live** on the primary (acceptance test A: small CNN, registered dataset, 1.32 CU/h). Use fp16 autocast on T4, not bf16 (VERIFICATION §6). Secondary pending. |
| multi-seed / ablations | `rcx sweep --gpu T4 --grid aug=on,off --seeds 1,2,3 -- python train.py --aug {aug} --seed {seed}` | sweep expansion and execution **tested with the fake CLI**; not run live |
| k-fold cross-validation | `rcx sweep --grid fold=0,1,2,3,4 -- python train.py --fold {fold}` | same mechanism as sweeps (**fake CLI**); not run live |
| LLM LoRA / QLoRA (7–8B) | `rcx run --params-b 8 --method qlora --hf-cache both --max-hours 3 -- python sft.py` | routing **tested live** (5 agents planned T4/L4 correctly); execution **untested** because it needs a model download |
| multimodal (vision-language) | `rcx run --params-b 7 --method lora --high-mem --gpu A100 -- python train_vlm.py` | **untested** (recipe only) |

## Documentation

| file | contents |
|---|---|
| README.md | this overview, daily use, reference configurations |
| ARCHITECTURE.md | components, N-account isolation, scheduler, queue, resilience, storage layout |
| CLI_REFERENCE.md | complete CLI command matrix, JSON schemas, optional MCP adapter |
| MIGRATION.md | safe v1 → v2 migration, validation, backup, rollback (zero re-auth) |
| RUNBOOK.md | accounts, sign-in, approvals, Drive, sharing, queue, budgets, reaper, troubleshooting |
| POLICY.md | Google's rules, fail-closed Colab anti-circumvention enforcement, guard limits |
| SECURITY_RELIABILITY_AUDIT.md | security & reliability audit, Drive API token boundary reconciliation, residual limitations |
| BENCHMARK_STRESS_REPORT.md | measured probe, atomic reservation, fairness queue, resilience, and scheduler benchmarks |
| adr/ADR-001..006 | Architectural Decision Records for the generalized platform |
| AUDIT.md | historical machine and agent audit, Phase I–III findings |
| VERIFICATION.md | Phase III live evidence: entitlements, storage, tests, agents, benchmarks, verdicts |
| LIVE_ACCEPTANCE.md | approved-compute acceptance plan (Phase III + Phase IV multi-account checks) |
| TRACEABILITY.md | requirement → implementation → evidence → status |

## What's where

```
~/.research-compute/
  bin/rcx, bin/colab        launchers (linked from ~/.local/bin)
  venv/                     private Python 3.12 + google-colab-cli 0.8.1 (nothing installed globally)
  src/rcx/                  the orchestrator   src/rcx_keyring/  per-account credential backend
  src/rcx/remote/runner.py  supervisor that runs on the Colab VM
  config.toml               accounts, budget policy, routing, storage (yours to edit)
  state/                    ledger.sqlite, signed grants, repo authorisations, profiles/, logs/,
                            invocations.jsonl (who ran which rcx command)                    (0700)
  runs/<job>/               local job records, engine.log, fetched outputs                   (0700)
  acceptance/               the acceptance / benchmark workload (its own git repo)
  skills/                   canonical skills, linked into each agent's skill directory
  docs/  tests/
```

## Sign-in tokens

Tokens live in the macOS Keychain under `research-compute/colab/<account>/google-colab-cli`.
They never go in files, and they are never sent to a VM.

## Uninstall

See [RUNBOOK §10](RUNBOOK.md#10-uninstall). It touches only what this install created.
