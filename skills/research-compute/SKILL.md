---
name: research-compute
description: Run research/ML workloads from any local repository on this Mac's shared hybrid compute layer (`rcx`) - local Apple Silicon CPU/MPS/MLX or Google Colab GPUs/TPUs (T4, L4, A100, G4, H100, v5e1, v6e1) on the user's two Google AI Pro accounts - with routing, cost estimates, human approval, budgets, repo snapshots, Drive storage, checkpoints and artifact retrieval. Use whenever a task needs a GPU/TPU, CUDA-only libraries (bitsandbytes, unsloth, flash-attn, vllm), model training/fine-tuning (LoRA, QLoRA, SFT, DPO, distillation), large evaluation or batch inference, sweeps / multi-seed / ablations, Google Colab, or when local hardware is too small or slow. Also use for questions about compute units, Colab runtimes or research storage.
---

# research-compute (`rcx`)

`rcx` is installed system-wide (`~/.research-compute`, on PATH via `~/.local/bin`). Every repo uses it
with zero per-repo setup. It wraps the **official Google Colab CLI**. The `colab` command on PATH is
that CLI behind a policy guard, so the `colab-operator` skill also works. Prefer `rcx` for
experiments: it adds snapshots, budgets, monitoring, recovery and artifact retrieval.

## Hard rules (the tool enforces most of them; never try to bypass them)
1. **Keep cheap work local.** Tests, debugging, linting and small experiments run locally
   (`--kind test|debug|smoke` always stays local). Only go to Colab when the workload needs it.
2. **Compute costs the user's compute units; the user's grant is your budget.** Work autonomously
   inside an active grant (see *Autonomous mode*): plan with `rcx plan`, then `rcx run` without
   asking. rcx never shows an agent a dialog: a request outside every grant fails at once with exit
   code 77 (`NOT APPROVED`) and the user is notified. On 77, change the request to fit the grant
   (`rcx grants --json` shows what is left: GPUs, hours per job, jobs, CU, expiry) or continue
   locally, and report it. Never retry the same request in a loop, never create or widen grants
   yourself, and never edit `~/.research-compute/state/*`.
3. **Accounts:** `primary` is the default. Use `rcx ... --account secondary` (raw CLI:
   `RCX_ACCOUNT=secondary colab ...`) **only when the user explicitly asks** for it. `rcx` refuses
   cloud jobs that only have `RCX_ACCOUNT=secondary` set: it needs the explicit flag. Never switch accounts because the primary ran
   out of compute units, has no GPU available or hit a limit. Colab's FAQ forbids using multiple
   accounts to work around access or resource restrictions.
4. **Never** run `colab pay`, buy compute units or enable paid services. Never run `rcx auth login`,
   `colab auth` or `colab drivemount` yourself; they need the human at a terminal. If an account
   isn't signed in, ask the user to run `rcx auth login <account>` in their own terminal.
5. **Data safety:** uploads are repo snapshots. Secrets, `.env*`, keys, venvs, caches, datasets
   and weights are excluded, and a snapshot containing a credential is **blocked**. A repo must be
   authorised once by the user, alone or as part of a folder tree (`rcx repo authorize ~/research
   --tree`), which then covers every repository you create there. Never authorise repositories
   yourself, and never move employer/corporate/confidential code into an authorised tree. Never
   use `--secret-env` unless the user asks (it passes a local env var to the VM in memory).
6. **Local source stays authoritative:** results land in `~/.research-compute/runs/<job>/outputs/`
   and in the primary Google Drive. Never copy remote changes over repo files automatically.
7. Always let runtimes be released: rcx jobs release them automatically. Use `rcx stop JOB` to
   cancel. Raw `colab new` sessions must be ended with `colab stop -s NAME`.

## Workflow (add `--json` to plan/run/status/jobs/usage/gpus/... for one JSON document on stdout)
```bash
rcx doctor                                   # health check (no network); --live for identities/balances
rcx auth status                              # accounts, verified identity, balance & burn rate (provider-reported)
rcx plan [opts] -- python train.py --epochs 3          # route + cost; no side effects
rcx snapshot --show                          # exactly which files would be uploaded
rcx run  [opts] -- python train.py --epochs 3          # local, or cloud after approval -> prints JOB id
rcx status JOB | rcx logs JOB -n 80 | rcx wait JOB --timeout 540   # wait returns at most every ~9 min
rcx stop JOB            # graceful: SIGTERM, final checkpoint sync, fetch, release (--now = immediate)
rcx resume JOB          # new job, same snapshot, restores checkpoints from Drive
```
## Autonomous mode (no human in the loop)
The user sets it up once, in their own terminal; afterwards you train, evaluate and iterate alone:
```bash
rcx repo authorize ~/research --tree --classification research    # every repo under that folder
rcx approve --accounts primary --gpus T4,L4,A100 --max-jobs 40 --max-cu 120 --max-hours 6 \
            --valid-hours 336 --repo ~/research --note "autonomous research"
```
Inside that grant every `rcx run`/`rcx sweep`/`rcx resume` and raw `colab new` proceeds without a
prompt. Each one draws on the grant's jobs and estimated CU; the account reserve, per-job cap,
concurrency limit and release checks still apply. A batch that spans **both** accounts always
needs the human, by design. Plan before you spend: `rcx grants --json` (headroom), `rcx usage`,
`rcx plan --json`. Prefer the smallest GPU that fits, short `--max-hours`, checkpoints and
`rcx resume` over long single runs, and local runs for anything small.
**Drive consent:** Google asks for it on every new Colab runtime. A grant-approved job waits about
2 min for that optional click, then runs without the Drive mount. rcx then uploads the datasets and
resume checkpoints itself, and pulls new checkpoints and outputs to the primary storage every
`checkpoint_sync_minutes`, verifying their sha256 (job log: `relay bundle N ... verified and
archived`). Nothing is needed from you or the user. If the runtime is lost, the newest relayed
checkpoint is what `rcx resume` restarts from.

What the human may still have to do (tell them, then continue with other work):
- **Exit 77** (no grant covers the request): fit the request into the grant, or tell the user it
  needs a wider grant. Never try to approve it yourself.
- **Secondary + `--data`**: rcx shares exactly that dataset version read-only with the secondary and
  creates its shortcut, through the Drive API, after the job's approval and before any GPU. It
  needs the one-time `rcx drive setup ACCOUNT --client-json FILE` / `rcx drive login ACCOUNT` per account
  (the user's own Personal-mode OAuth client and browser consent; `rcx doctor` and `rcx drive status` show it). If that is missing, the job is refused:
  tell the user. Never copy data around it, and never use the secondary to avoid a primary
  restriction.
- **"Drive for desktop is not running"**: primary Drive-backed jobs are refused until Google Drive
  for desktop syncs `My Drive/ResearchCompute` (otherwise Drive would end up with two folders of
  that name). Ask the user to start Google Drive; do not use `--no-drive` unless they accept that.
- Job states: `refused` = a fresh budget/concurrency re-check failed at provisioning (nothing was
  allocated); `RELEASE NOT VERIFIED` in a job log = tell the user immediately and run `rcx reap`.
Precision (measured live 2026-12-05): on **T4** use fp16 autocast with `torch.amp.GradScaler`, never
bf16. The T4 has no bf16 tensor cores: bf16 matmul ran at 2.8 vs 21.9 TFLOP/s for fp16, even though
`torch.cuda.is_bf16_supported()` returns True. bf16 is fine on L4/A100/G4/H100 and on MPS/MLX.
A T4 was only 2–3× the local M5 on small-model training (1.32 CU/h measured), so prefer local for
short runs that fit in 17 GB.
Useful options: `--kind test|debug|eval|inference|train|finetune`, `--gpu auto|T4|L4|A100|G4|H100|V5E1|V6E1`,
`--fallback-gpu L4` (same account only), `--max-hours 2` (enforced on the VM), `--budget-cu 10`,
`--params-b 8 --method qlora|lora|full|inference` (VRAM estimate → cheapest fitting GPU the
provider reports as eligible for the account; `rcx gpus` shows eligibility),
`--needs-cuda`, `--high-mem`, `--snapshot worktree` (include uncommitted edits to tracked files),
`--include path` (explicit untracked file), `--data NAME[@ver]` or `--data ./path/in/repo` (stage a
dataset to the runtime SSD; a path is registered once, content-hashed, and reused if identical data
is already stored; the dialog lists any upload; the cloud copy is sha256-verified before any GPU), `--experiment NAME`, `--env K=V`, `--setup "pip install -e ."`,
`--env-mode colab|locked|none`, `--hf-cache stage|persist|both`, `--keep` (reuse runtime),
`--fetch-checkpoints`, `--dry-run`, `--drive-optional` / `--no-drive` (only if the user accepts that
checkpoints live only on the runtime until the end).

Sweeps / HPO / ablations / multi-seed (one approval, runs share a runtime unless `--parallel N`):
```bash
rcx sweep --gpu L4 --max-hours 3 --grid lr=1e-4,3e-4 --seeds 1,2,3 -- python train.py --lr {lr} --seed {seed}
```

## Contract for training code (works locally and on Colab)
The job gets environment variables. Write code against them so it runs anywhere:
- `RCX_OUTPUT_DIR` (results/exports), `RCX_CKPT_DIR` (checkpoints), `RCX_METRICS_DIR`, `RCX_LOG_DIR`
- `RCX_DATA_DIR` (staged datasets: `$RCX_DATA_DIR/<name>`), `RCX_DEVICE` (`cuda|mps|mlx|cpu|tpu`)
- `RCX_RESUME=1` when resuming: load the newest checkpoint in `RCX_CKPT_DIR`
  (e.g. HF Trainer `resume_from_checkpoint=True`)
- `RCX_PARAMS` (JSON of sweep params), `RCX_JOB_ID`, `RCX_RUN_ID`
- `RCX_MANIFEST` (snapshot manifest with commit/branch/dirty/file hashes) for provenance
- Save checkpoints periodically, atomically (write tmp + rename), with full training state
  (model, optimizer, scheduler, step, RNG, config), and handle SIGTERM (graceful stop, budget or
  time limit) by saving. Checkpoints sync to Drive every 10 min and at the end; the runtime disk
  is ephemeral. If `RCX_RESUME=1` and no checkpoint exists, fail loudly: never restart from step 0
  (rcx itself refuses a resume whose source job has no checkpoints).
- Reference implementation: `~/.research-compute/acceptance/train.py` (+ `rcxacc/common.py`).

## Environment rules
- On Colab, `--env-mode colab` (default) keeps Colab's preinstalled CUDA stack (torch/TF/JAX,
  `nvidia-*`, `cuda-*`, triton). It also keeps any preinstalled package that satisfies the repo's
  declared requirement, and lock-only transitive pins of packages Colab already has. It installs
  only what is missing or incompatible (from `uv.lock`, else `pyproject` / `requirements.txt`).
  Use `locked` only when exact pins of everything matter.
- Locally, run in the repo's own env (`uv run`, its venv/conda env). Never install ML frameworks
  globally. For MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically.

## Storage
Primary Google Drive (`My Drive/ResearchCompute/`) is the persistent store: `datasets/`
(content-hashed, deduplicated: `rcx data add PATH --name NAME [--classification research|personal|open-source]`;
corporate/confidential data is refused; `rcx data verify NAME` checks the cloud copy and shares), `runs/<repo>/<experiment>/<job>/`,
`models/`, `hf-cache/`, `exports/` (final deliverables), `archives/`. Every job writes
`_rcx/manifest.json` (snapshot provenance) and `_rcx/files.json` (sha256 of every run file, read back
from Drive), and retrieved artifacts are verified against it. `rcx storage status|quota|prune` (prune is a dry run unless `--apply`).

## Raw Colab CLI (exploration only)
`colab` works as the colab-operator skill describes, with these differences:
- the account comes from `RCX_ACCOUNT` (default primary);
- `colab new/run` and runtime-creating `colab ssh` go through approval and budget checks;
- `--auth adc`, `-c` and `pay` are disabled;
- idle runtimes are stopped by the reaper after 30 minutes.

## Troubleshooting
`rcx doctor` · `rcx gpus` (observed burn rates and availability) · `rcx budget` · `rcx jobs` ·
`rcx reap --dry-run` · logs: `~/.research-compute/state/logs/rcx.log`, `~/.research-compute/runs/<job>/engine.log` ·
docs: `~/.research-compute/docs/README.md`.
