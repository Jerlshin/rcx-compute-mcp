# Live acceptance plan (Phase III §5–§7)

This is the smallest set of runs that proves the platform on the real provider. Every runtime
needs its own human approval in the RCX dialog. The dialog defaults to **Deny** and treats a
timeout as a denial. No grant (pre-approval) is used, so each step can be stopped on its own.

## Before anything runs (you)

1. **Start Google Drive for desktop** (signed in as <primary-account>) and let
   `My Drive/ResearchCompute` upload. `rcx doctor` must show `[ok] primary storage really
   syncing to Google Drive`.
   - Drive for desktop also uploads any other pending local changes in that Drive. That is why
     rcx doesn't start it for you.
2. Google asks for Drive consent on **every new runtime** (observed on tests A and B). The
   official CLI opens the page in your browser, rcx sends a notification "approve Drive access as
   <email>" and writes the link to `<install root>/runs/<job>/drive_consent_url.txt`. Each
   consent costs about a minute of runtime.
3. Needed for test C only: Drive API access for both accounts (`rcx drive status` shows both
   `verified`; RUNBOOK §5). rcx then shares the dataset version and creates the secondary's
   shortcut itself; nothing is shared by hand.

## A. Primary end to end (one T4 runtime)

| | |
|---|---|
| what | §5 steps 1–16: sysinfo (GPU/VRAM/CUDA/CPU/RAM/disk/Drive quota), registered dataset staged to the SSD, deterministic reference training, training interrupted at step 100 with a full-state checkpoint, CUDA benchmarks (about 30 s), checkpoint sync to Drive plus sha256 readback, artifact retrieval and verification, verified release |
| limits | T4 only, `--max-hours 0.17` (10.2 min, enforced on the VM), `--budget-cu 0.5`; the job aborts if the measured CU/h breaks the budget |
| expected | about 5–6 min of runtime ≈ **0.15–0.2 CU** (T4 at the third-party 1.80 CU/h; the real rate is measured) |
| worst case | **0.31 CU** |

```bash
cd ~/.research-compute/acceptance
rcx repo authorize ~/.research-compute/acceptance --classification research   # dialog: once, no compute
rcx run --target colab --gpu T4 --account primary --kind smoke --max-hours 0.17 --budget-cu 0.5 \
  --experiment rcx-acceptance --data rcx-acc-synth --env RCX_ACC_DATASET=rcx-acc-synth \
  --fetch-checkpoints --wait -- bash acceptance.sh                              # dialog: approve the runtime
```

## B. Checkpoint recovery (new T4 runtime, separate approval)

This test starts only after A's runtime has been released and the release verified.

| | |
|---|---|
| what | `rcx resume` creates a new runtime from A's snapshot, restores A's checkpoints from Drive (`RCX_RESUME=1`), and `train.py --mode resume` restores model/optimizer/scheduler/step/RNG/config and finishes steps 100–200. It then compares the result with A's uninterrupted reference (parameter digest, loss trajectory) and fails loudly if any piece is missing. |
| limits | `--max-hours 0.1` (6 min); the `--budget-cu 0.5` from A carries over |
| expected | about 3–4 min ≈ **0.1 CU** |
| worst case | **0.18 CU** |

```bash
rcx resume <JOB_A> --max-hours 0.1      # dialog: approve the runtime; prints JOB_B
rcx wait <JOB_B> --timeout 540
```

## C. Secondary account (one T4 runtime, separate approval)

| | |
|---|---|
| what | Explicit `--account secondary`. Checks identity, its own credentials and runtime, the CU accounting (primary balance unchanged), automatic read-only access to a primary-owned dataset through the Drive API (share + shortcut, verified from both sides), SSD staging with sha256, CUDA training with checkpoints, durable outputs in `ResearchCompute-secondary/`, archival into the primary tree, retrieval and verified release. Benchmarks are skipped. |
| limits | `--max-hours 0.12` (7.2 min on the VM), `--budget-cu 0.22` (your cap) |
| expected | about 3–4 min ≈ **0.07–0.09 CU** (secondary balance) at the measured 1.32 CU/h |
| worst case | **0.22 CU** (the engine stops the job at the budget) |

```bash
cd ~/.research-compute/acceptance
rcx run --target colab --gpu T4 --account secondary --kind smoke --max-hours 0.12 --budget-cu 0.22 \
  --experiment rcx-acceptance-secondary --data rcx-acc-synth --env RCX_ACC_DATASET=rcx-acc-synth \
  --env RCX_ACC_BENCH=0 --fetch-checkpoints --wait -- bash acceptance.sh        # dialog: approve the runtime
```

No simultaneous two-account run is part of this plan. Colab's FAQ disallows using multiple accounts
to work around resource restrictions, and running both accounts at once comes closest to that
pattern, so §7 keeps it opt-in.

## Total

| | primary | secondary |
|---|---|---|
| expected | ≈ 0.25–0.3 CU of 600 | ≈ 0.12 CU of 200 |
| hard ceiling | 0.49 CU | 0.22 CU |
| actual | 0.128 CU (A 0.055 + B 0.073) | see VERIFICATION §9 |

## Evidence collected after each run (no compute)

```bash
rcx status <JOB> --json        # timeline, GPU, balance before/after, observed CU/h, release log, integrity
rcx auth status                # provider: 0 runtimes, burn 0.00 CU/h
rcx gpus                       # observed T4 rate and VRAM recorded
python bench_report.py ~/.research-compute/runs/<JOB_A>/outputs/r0/outputs/bench-cuda.json:<observed CU/h> \
  ../docs/evidence/bench-local-cpu-mps-mlx.json ../docs/evidence/bench-local-mps.json
```

---

## Phase IV: Generalized Multi-Account & Resilience Live Acceptance Plan

> **Important:** Do **not** run Steps IV.3–IV.5 without explicit human approval and live budget
> review. Steps IV.1 and IV.2 are strictly read-only / non-allocating and spend **0 CU**.

### IV.1 Zero-CU Migration & Non-Allocating Fleet Verification (0 CU)

1. Take a pre-migration backup as documented in [docs/MIGRATION.md](MIGRATION.md#step-1-take-a-local-backup-recommended).
2. Validate existing config and preview schema v2 migration without mutating files:
   ```bash
   rcx config validate --json
   rcx config migrate --dry-run --json
   ```
3. Apply migration (creates automatic `0600` backup in `state/config-backups/`) and confirm zero
   re-auth is required:
   ```bash
   rcx config migrate --json
   rcx accounts list --json
   rcx auth status --json
   rcx capacity --live --json
   rcx doctor --live --json
   rcx reap --dry-run
   ```
4. **Acceptance criteria:** `validation.ok == true`, all existing accounts remain `auth_verified == true`
   without running `rcx auth login`, `aggregate.observability_only_non_transferable == true`, and
   LaunchAgent reaper succeeds with 0 errors.

### IV.2 Dynamic Account Lifecycle & Fail-Closed Planning Checks (0 CU)

1. If onboarding a 3rd/4th Google account (`compute_03`, `compute_04`):
   ```bash
   rcx accounts add compute_03 --email you.three@example.com --role secondary --priority 30 --max-concurrent 1
   rcx auth login compute_03        # human TTY sign-in only
   rcx accounts status --live --json
   rcx capacity --live --json
   ```
2. Verify fail-closed multi-account policy and explainable scheduling with `--dry-run` / `plan`:
   ```bash
   rcx plan --schedule-mode load_aware --gpu T4 --max-hours 0.1 -- python train.py --json
   # With allow_multi_account = false: verify policy_checks contains multi_account_authorization ok=false
   # and selected_account falls back to primary.
   rcx plan --account compute_03 --gpu T4 --max-hours 0.1 -- python train.py --json
   ```
3. Verify `rcx accounts disable compute_03` blocks `RCX_ACCOUNT=compute_03 colab new --gpu T4`, then
   `rcx accounts enable compute_03` restores it.
4. Optional MCP adapter smoke test (0 CU):
   ```bash
   rcx mcp info --json
   printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rcx_capacity","arguments":{"live":false}}}\n' | rcx mcp serve
   ```

### IV.3 Live Direct Drive API Token Scrubbing Check (Primary Only, ~0.06 CU ceiling 0.25 CU)

1. Run one short unattended primary T4 smoke job with `[autonomy] drive_api_upload = true`:
   ```bash
   rcx run --target colab --gpu T4 --account primary --kind smoke --max-hours 0.12 --budget-cu 0.25 \
     --wait -- python -c "import os; open(os.path.join(os.environ['RCX_OUTPUT_DIR'],'ok.txt'),'w').write('ok')"
   ```
2. **Acceptance criteria:** `rcx status <JOB> --json` shows `persistence.verified == true`,
   `release.verified == true`, `artifact_locations.drive_api_folder` populated, and zero bearer tokens
   appear anywhere in `runs/<JOB>/engine.log`, `state/logs/rcx.log`, or `rcx status <JOB> --json`.

### IV.4 Live Cross-Account Independent Workload & Resume Verification (~0.14 CU ceiling 0.35 CU)

1. Submit a short smoke job on an explicitly selected secondary account (`--account compute_03`)
   that writes a checkpoint to `RCX_CKPT_DIR` (budget cap `<= 0.18 CU`, `--max-hours 0.1`).
2. Verify outputs and checkpoints are archived sha256-verified into the **primary** account's
   `My Drive/ResearchCompute/runs/...` and that no primary Drive token was ever sent to the
   secondary runtime.
3. Explicitly resume the completed job on another explicitly chosen account
   (`rcx resume <JOB_1> --account primary --max-hours 0.1`) and verify `RCX_RESUME=1` restores the
   verified checkpoint from centralized primary storage and completes cleanly with verified release.

### IV.5 Live Queue Dispatch & Cancellation Check (0 CU for queued cancellation)

1. Enqueue a job without starting a runtime (`rcx run --queue --gpu T4 --max-hours 0.1 -- python train.py`),
   inspect `rcx queue --json`, and immediately cancel with `rcx queue cancel <JOB>` (or `rcx stop <JOB>`).
2. **Acceptance criteria:** `rcx queue --json` shows 0 open reservations and `rcx auth status` confirms
   0 runtimes allocated (0.00 CU spent).
