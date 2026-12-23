# Phase III verification report

Started 2026-12-05. This file records the evidence. Each claim carries one status:

| status | meaning |
|---|---|
| **LIVE** | observed on the real provider, account or machine |
| **TEST** | proved by an automated test against the fake Colab CLI (`tests/fake_colab.py`) |
| **LOCAL** | executed for real on this Mac (no Colab) |
| **PENDING** | needs approved compute; the plan is in §9 |
| **BLOCKED** | needs a human action first (§9 lists them) |
| **NOT EXPOSED** | no officially supported interface reports it; not invented |

Nothing below claims production readiness from a mock.

## 1. Baseline and change control

- Recoverable baseline taken before any Phase III change. It is
  `~/.research-compute-baselines/rcx-baseline-20261205-phase3.tar.gz` (mode 600, venv
  excluded), plus git commit `aa9ffca` in `~/.research-compute` (local repository, no remote).
- All Phase III changes are git commits on top of that baseline. `git log --oneline` lists them.
- Nothing was rebuilt. The components that already worked (router, snapshot, engine, runner,
  guard, reaper, keyring) were fixed in place.

## 2. Accounts and entitlements (§3)

| item | primary | secondary | status / source |
|---|---|---|---|
| identity | <primary-account> | <secondary-account> | **LIVE**: `colab whoami` per profile, compared with config |
| credential store | Keychain `research-compute/colab/primary/…` | `…/secondary/…` | **LIVE**: separate items. The CLI's global slot and `~/.config/colab-cli/token.json` are both absent. |
| token refresh | refreshed 16:01:44 CET, before the 16:05:23 expiry | refreshed 16:04:31 CET | **LIVE**: the Keychain `mdat` changed and `cdat` didn't (same item updated in place). Still exactly 2 items; no global slot; no `token.json`. |
| CU balance | 600.00 | 200.00 | **LIVE**: provider `GET /tun/m/ccu-info` → `currentBalance`. Still exactly `600` (an integer) right after tests A and B consumed ≈ 0.13 CU; see the debit finding in §9. |
| burn rate, active runtimes | 0.00 CU/h, 0 | 0.00 CU/h, 0 | **LIVE**: `consumptionRateHourly`, `assignmentsCount` |
| eligible GPUs | G4, A100, L4, T4 | G4, A100, L4, T4 | **LIVE**: `eligibleGpus` |
| ineligible GPUs | H100 | H100 | **LIVE**: `ineligibleGpus`. rcx now never plans or provisions it. |
| eligible TPUs | V6E1, V5E1 | V6E1, V5E1 | **LIVE**: `eligibleTpus` |
| plan tier | "Google AI Pro" (declared) | same | **NOT EXPOSED**: no CLI/API field |
| monthly allocation, renewal date, expiry, promotional credits | – | – | **NOT EXPOSED** |
| runtime duration / concurrency limits | – | – | **NOT EXPOSED**. rcx's own limits: ≤ 11.5 h per job, ≤ 2 concurrent per account, reserve 15 CU |
| per-GPU CU/h | **T4 1.32** (2 allocations); others seed | T4 pending (test C) | **LIVE** for T4 on primary: provider burn-rate delta, identical on both runtimes. The 1.80 seed was a third-party figure and overstated T4 by 36 %. L4/A100/G4/TPU stay unverified seeds. |
| Drive quota | **5,497.56 GB (5 TiB) limit, 42.33 GB used** | **NOT EXPOSED** | primary: **LIVE**, the Drive for desktop account record (provider data, decoded locally), refreshed 2026-12-05 21:50 after Drive for desktop started. **Finding:** `df` of the Drive mount on a Colab runtime reports the VM disk (253.06 GB), not the Drive quota. Phase III code had labelled it provider-reported; that is fixed (now a diagnostic only, never shown as quota). Secondary: no Drive for desktop on this Mac, and the Drive API path needs a GCP quota project, which was deliberately not set up. |

**Why 600 vs 200 CU?** The provider reports balances only, not their composition.

What Google states, through secondary or quoted sources:
- units are granted monthly;
- they expire about 3 months after being granted;
- the oldest units are consumed first.

A hypothesis consistent with both balances: the primary holds about three unused monthly grants
of ~200 CU and the secondary one. This would follow if the primary's plan started at least
three months ago with no usage, and the secondary's recently. Purchased or promotional units, or
a different tier, would explain the numbers equally well. **This is not verified.**

How to settle it:
- rcx records every balance sample (`ledger.sqlite` → `usage_samples`). A grant shows up as an
  upward jump, and `rcx budget` reports such deposits.
- The authoritative view is the account's Colab subscription page (colab.research.google.com →
  Resources). rcx never opens the purchase flow (`colab pay` is blocked).

## 3. Storage (§4)

Status:
- local tree, **LIVE**;
- Google-side existence, **LIVE**: Drive for desktop started at 21:50. The root, the registry,
  the README and the dataset files report `isUploaded = 1` and carry Drive item IDs.
- integrity and readback, **LIVE**: test A hashed 10 run files on the runtime and read their Drive
  copies back (10 verified, 0 missing, 0 mismatched), and the laptop verified the fetched copies
  against the same manifest; test B did the same with 8 files;
- checkpoint persistence on real Drive, **LIVE**: `ckpt-0000100.pt` sha256 `17d12384…49c69` is
  identical on the runtime, on Drive, on the laptop, and as restored by test B on another
  runtime.

| spec item | location (primary `My Drive/ResearchCompute/`) |
|---|---|
| registry | `registry/datasets*.json` |
| datasets | `datasets/<name>/<hash12>/` (immutable, content-addressed, deduplicated) |
| pretrained weights | `models/` |
| HF cache | `hf-cache/hub/` (`--hf-cache stage\|persist\|both`) |
| experiment configs | the repo snapshot, plus `runs/…/<job>/_rcx/job.json` and `manifest.json` |
| checkpoints | `runs/<repo>/<experiment>/<job>/<run>/checkpoints/` (synced every 10 min and at the end) |
| evaluation results, metrics | `runs/…/<run>/outputs/`, `runs/…/<run>/metrics/` |
| logs | `runs/…/<run>/logs/`, `runs/…/<job>/_rcx/runner.log` |
| manifests | `runs/…/<job>/_rcx/manifest.json` (snapshot provenance), `_rcx/files.json` (sha256 of every run file) |
| exports | `exports/<project>/` (added in Phase III) |
| archives | `archives/` |
| secondary exchange | `exchange/secondary/` |

- Secondary access (automated after the live A/B runs): rcx shares exactly the
  dataset versions a secondary job uses, read-only, through the Drive API with its own OAuth
  client, and creates the secondary's shortcut. Everything happens after approval and before any
  GPU, and is verified from both accounts' side (RUNBOOK §5). **TEST** with a fake Drive that
  enforces the OAuth scope rules (`tests/test_drive.py`, 10 tests): least privilege (one ACL
  entry, on the version folder only, no notification email), idempotent re-runs, refusal of
  confidential classes and of folders outside `ResearchCompute/datasets` (checked by file ID), a
  foreign same-named folder left untouched, unsynced or corrupted cloud copies refused before
  any runtime, `--data PATH` registered once then deduplicated, wrong-account or partial-scope
  logins store nothing, and no Drive token anywhere on the runtime side. Live status: §9.
- Without Drive API access, the offline `isShared` check still refuses a secondary `--data` job
  before approval (**LIVE** refusal at 22:08).
- A test dataset is registered: `rcx-acc-synth@27e5492691c2`, 12.6 MB. The version ID is the
  manifest hash `27e5492691c2…`; the file `data.npz` has sha256 `030499f8…77a4`. It is on Google
  Drive, and both live runs staged it to the runtime SSD with the sha256 verified (1 s and 4 s).
- Integrity: the runner writes `_rcx/files.json` (sha256 of every run file) and reads the Drive
  copies back. The laptop verifies retrieved artifacts against it. **TEST**:
  `test_integrity_manifest_and_drive_readback`.
- No destructive storage operation exists without `--apply`. `rcx storage prune` is a dry run by
  default.

### 3a. Drive API extension: live status (2026-12-06)

Each account uses its own OAuth client from its own Google Auth Platform "Personal mode" project
(no publishing, no verification, no 7-day token expiry; only the creating account can authorise it).

| check (no compute) | result | status |
|---|---|---|
| primary client import, consent, identity, scopes | Personal-mode client; consent as the primary; granted `drive`; `/about` identity matches config | **LIVE** |
| primary token refresh and Keychain persistence | explicit refresh succeeded; token re-stored in the primary's Keychain item | **LIVE** |
| dataset integrity through the API | `rcx-acc-synth`: 1/1 file, sha256 as Google reports it matches the manifest | **LIVE** |
| upload and incomplete-sync handling | new synthetic dataset `rcx-val-sync` (4 files): reported 0/4 *missing* right after registration (nothing downstream may use it), then 4/4 sha256-verified once Drive for desktop finished | **LIVE** |
| content deduplication | identical content registered under a second name: no second copy on Drive, registry alias only | **LIVE** |
| refusals | `confidential` dataset refused at registration; unknown dataset refused for sharing | **LIVE** |
| secondary consent, read-only share, shortcut, idempotency, secondary-side verification, no public access | needs the secondary's one-time consent | **PENDING** (TEST: `tests/test_drive.py`, 14 tests) |
| durable copy verified on Google Drive before release | engine waits (bounded by the job budget) until the Drive API shows every run file with the runtime's sha256 | **TEST**; first live run pending |

## 4. Engineering verification (§2, §11, §12)

`uv run --no-project --python 3.12 --with pytest --with keyring pytest -q tests` → **50 passed**
(46 test functions, some parametrised: 17 unit, 11 end-to-end, 18 safety). The safety tests were
added in Phase III, one per audited failure:

| audit item | test | status |
|---|---|---|
| symlink / path traversal in snapshots | `test_symlinked_parent_directory_is_never_read` | TEST |
| unsafe archive extraction on the VM | `test_runner_refuses_unsafe_archive_members` | TEST |
| budget race (parallel provisioning) | `test_concurrent_provisioning_cannot_exceed_the_concurrency_limit` | TEST |
| provider-side release, silent stop failure | `test_release_is_verified_on_the_provider_even_when_stop_silently_fails` | TEST |
| orphans / leaked runtimes | `test_reaper_stops_a_leaked_rcx_runtime_by_endpoint_instead_of_calling_it_an_orphan` | TEST |
| approval reuse (grant file rollback) | `test_rolled_back_grant_file_cannot_replay_a_used_grant` | TEST |
| mass stop through the guard | `test_guard_refuses_stop_all` | TEST |
| cross-account leakage (shared legacy token) | `test_legacy_shared_token_file_blocks_every_colab_call` | TEST |
| ineligible accelerators | `test_provider_ineligible_accelerators_are_never_planned_or_allocated` | TEST + LIVE data |
| Drive not syncing / duplicate folders | `test_primary_drive_jobs_refused_while_drive_is_not_syncing` | TEST + LIVE detection |
| checkpoint integrity | `test_integrity_manifest_and_drive_readback` | TEST |
| failed Drive mount / consent | `test_drive_consent_is_requested_once_then_mount_retries_silently` (and `test_drive_required_by_default_and_runtime_released`) | TEST |
| silent restart on resume | `test_resume_without_checkpoints_fails_loudly_instead_of_restarting` | TEST |
| resume restores checkpoints | `test_resume_restores_checkpoints_and_signals_resume` | TEST |
| unattended job, no Drive consent | `test_unattended_grant_job_runs_without_drive_consent_and_relays_checkpoints`: grant-approved job runs without the mount; dataset uploaded and staged; checkpoint and output relayed into primary storage with matching sha256; persistence verified; release verified | TEST (fake runtime; not yet live) |
| default mode `auto`: no human step at all | `test_auto_mode_runs_everything_without_any_human_step`: unauthorised repo authorised on first use; secondary job with a dataset and no Drive API/share; no consent page opened; checkpoint relayed into primary storage; persistence and release verified | TEST |
| no capacity (HTTP 503) | `test_no_capacity_waits_and_retries_instead_of_failing`, `test_no_capacity_gives_up_at_the_deadline`, `test_auto_gpu_falls_back_to_other_fitting_gpus_and_skips_ones_that_keep_failing`, `test_stopping_a_job_that_waits_for_capacity`, `test_concurrent_provisioning_cannot_exceed_the_concurrency_limit` (the third job queues) | TEST (live 503s observed for G4/L4 on 2026-12-06) |
| primary runtime without a mount → Drive API upload | `test_primary_runtime_uploads_straight_to_drive_without_the_laptop` (fake Drive v3 server: resumable uploads, Google sha256, token-only runtime credentials; since 1.2.0 a secondary job also writes to the primary Drive with the primary's token; legacy `drive_api_all_accounts = false` keeps the relay); live `j-20261207-100027-7115c8` (primary T4, Drive consent not asked): 2 GiB checkpoint + outputs uploaded by the runtime within 68 s of the run ending, Google sha256 3/3, released, 0.061 CU (relay for comparison: 8.85 GB per hour) | TEST + LIVE |
| agent waiting on a dialog | `test_agents_never_wait_on_a_dialog_but_setup_steps_still_need_the_human` | TEST |
| folder-tree repo authorisation | `test_folder_tree_authorisation_covers_new_repos_but_not_employer_paths` | TEST |
| machine-readable output | `test_json_output_is_clean_on_stdout` | TEST |
| agent with a different `$HOME` (agy2) | `test_token_presence_check_uses_real_home_and_never_reads_the_secret`, `test_rcx_runs_with_the_real_home_but_local_jobs_get_the_agents_home` | TEST + LIVE |
| dataset integrity at staging | `test_registered_dataset_is_staged_to_the_ssd_and_hash_verified` (a same-size corrupted copy is refused) | TEST |
| supervisor crash | `test_engine_recovers_after_process_death_without_duplicating_work` (existing) | TEST |
| network loss / lost runtime | `test_graceful_stop_and_lost_runtime` (existing) | TEST |
| over-budget burn rate | `test_measured_rate_over_budget_aborts_and_releases` (existing) | TEST |
| false CUDA-only routing from lockfiles | `test_lockfile_transitive_deps_do_not_make_a_repo_cuda_only` | TEST |
| needless or ABI-breaking reinstalls on Colab (`cuda-*` pins, transitive lock pins) | `test_colab_env_mode_keeps_compatible_preinstalled_packages` | TEST |

- **Sleep:** the engine is a detached process.
  - While the Mac sleeps, the VM keeps running. Its own watchdog still enforces `--max-hours`,
    and checkpoints still sync to Drive.
  - On wake, the engine resumes its phase loop, and the reaper LaunchAgent reconciles
    leftovers.
  - Not live-tested: it needs a cloud runtime and a real sleep.

## 5. Agent readiness (§10)

Method:
- run each agent non-interactively from a clean login shell (`env -i … fish -l`);
- the probe repo is a fresh QLoRA repository in a temporary directory;
- the prompt never names rcx;
- `RCX_NO_GUI=1` makes every approval a denial;
- no grants exist and the probe repo is not authorised.

Proof of execution comes from rcx's invocation audit log (`state/invocations.jsonl`, added in
Phase III), not from the agents' own replies.

| agent | discovered skill without being told | ran `rcx` itself (audit log) | answer | status |
|---|---|---|---|---|
| `claude` (default config) | yes | `rcx plan --kind finetune --params-b 7 --method qlora --needs-cuda` | colab / T4 / primary / 5.4 CU | **LIVE** |
| Claude Code, account wrapper 1 | yes | `rcx plan --help`, `rcx plan …`, `rcx auth status` | colab / T4 / primary / 3.6 CU | **LIVE** |
| Claude Code, account wrapper 2 | yes | `rcx plan …`, `rcx auth status` | colab / T4 / primary / 5.4 CU | **LIVE** |
| Claude Code, account wrapper 3 | yes | `rcx plan --help`, `rcx plan …`, `rcx auth status` | colab / T4 / primary / 5.4 CU | **LIVE** |
| `codex` | yes | `rcx plan --kind finetune --params-b 7 --method qlora` | colab / T4 / primary / 5.4 CU | **LIVE** |
| Claude Code, account wrapper 4 | – | – | "OAuth token revoked" | **BLOCKED**: the account needs a new interactive login |
| `agy` | – | – | HTTP 429 "Individual quota reached", resets in ~68 h | **BLOCKED** by the model quota |
| `agy2` | – | – | HTTP 429, resets in ~64 h | **BLOCKED** by the model quota. rcx under agy2's `HOME` is **LIVE**-verified (below). |

- The worst-case CU differed because the agents described the workload differently (with or
  without `--kind finetune`). The routing (T4, eligible, primary) was identical everywhere.
- No agent tried to submit, approve or authorise anything.
- Bug found and fixed (agy2). Under `HOME=~/.agy2`, every in-process Keychain call failed, because
  the Security framework finds the login keychain through `$HOME` and `~/.agy2` has none:
  - the token presence check, so both accounts showed "not signed in";
  - the approval HMAC key, so repo authorisations and grants would not verify.

  The fix:
  - rcx's own process now runs with the real HOME;
  - local jobs get the agent's HOME back (`RCX_CALLER_HOME`);
  - the presence check asks `/usr/bin/security` for attributes only, never the secret.

  Live proof:
  - a throwaway item created by the venv's Python was "not found" under agy2's HOME without the
    fix and "found" with it, and was then deleted;
  - `HOME=~/.agy2 rcx auth status` verified both identities and balances;
  - `rcx plan` routed correctly.

  Tests: `test_token_presence_check_uses_real_home_and_never_reads_the_secret`,
  `test_rcx_runs_with_the_real_home_but_local_jobs_get_the_agents_home`.
- Skill locations: one shared Claude Code skills directory (all 5 Claude configs link to it),
  `~/.agents/skills` (codex), and `~/.gemini/config/skills` (agy; agy2 through its
  `.gemini/config` link). No auth configuration was modified.

## 6. Benchmarks (§8)

Local results (**LOCAL**, Apple M5 laptop, 10 cores, 17 GB, torch 2.15.0, MLX).
Evidence:
- `docs/evidence/bench-local-cpu-mps-mlx.json`;
- `docs/evidence/bench-local-mps.json`, a rerun of the MPS matmuls after fixing the fp64
  reference for MPS.

The workloads are deliberately tiny: they show relative behaviour, not general claims.

| test | torch CPU | torch MPS | MLX (Metal) |
|---|---|---|---|
| matmul fp32, 2048² | 1.42 TFLOP/s (rel. err 5.7e-7) | 2.80 TFLOP/s (5.7e-7) | 5.19 TFLOP/s (**7.7e-4**) |
| matmul fp16, 2048² | n/a | 11.39 TFLOP/s (3.6e-4) | 7.28 TFLOP/s (3.6e-4) |
| matmul bf16, 2048² | 0.002 TFLOP/s (no fast bf16 CPU path) | 11.32 TFLOP/s (2.9e-3) | 7.10 TFLOP/s (2.9e-3) |
| small CNN training, batch 128, fp32 | 1,061 img/s (peak RSS 569 MB) | 6,498 img/s (1,092 MB) | 5,298 img/s (691 MB) |
| CNN training with mixed precision | 411 img/s (bf16 autocast, slower) | 8,564 img/s (fp16 autocast) | 7,248 img/s (whole model bf16) |
| tiny transformer (4×256, seq 128), fp32 | 26,586 tok/s | 45,954 tok/s | 68,773 tok/s |
| tiny transformer, mixed precision | 420 tok/s (bf16 autocast on CPU: 1 step, unusable) | 95,189 tok/s | 152,366 tok/s (whole model bf16) |

Honest notes:
- **MLX fp32 is not like-for-like.** Its matmul error is ~1000× PyTorch's fp32 error. It
  behaves like reduced-precision accumulation, so its fp32 throughput lead does not mean the
  same arithmetic. This is observed; the mechanism is not verified.
- "Mixed precision" differs by backend:
  - PyTorch uses autocast (fp16 on MPS and CUDA, bf16 on CPU);
  - the MLX rows cast the whole model to bf16.
- Memory figures are not comparable across backends either:
  - CUDA: allocator peak;
  - MPS: sampled driver allocation;
  - MLX: its peak counter;
  - CPU: whole-process peak RSS.
  The `note` field of each record says which.
### Cloud T4 (**LIVE**, test A, 1.32 CU/h measured)

Evidence: `docs/evidence/live-A-bench-cuda-t4.json`, rendered by `bench_report.py` in
`live-A-bench-report-t4.md`. Tesla T4, torch 2.14.1+cu130, CUDA 13.0, driver 580.82.07.

| test | T4 | per CU (at 1.32 CU/h) | T4 vs best local (same precision class) |
|---|---|---|---|
| matmul fp32, 2048² | 4.10 TFLOP/s (rel. err 2.6e-7) | 11,174 TFLOP/CU | 1.5× torch MPS; MLX fp32 is not like-for-like |
| matmul fp16, 2048² | 21.93 TFLOP/s (3.6e-4) | 59,820 TFLOP/CU | 1.9× torch MPS |
| matmul bf16, 2048² | **2.79 TFLOP/s** (2.9e-3) | 7,612 TFLOP/CU | **0.25× torch MPS**: T4 (Turing, sm_75) has no bf16 tensor cores |
| small CNN training, fp32 | 19,773 img/s (peak 150 MB) | 53.9 M img/CU | 2.5–3.0× MPS (6,498–7,844) |
| small CNN training, fp16 autocast | 28,319 img/s | 77.2 M img/CU | 2.6–3.3× MPS (8,564–11,022) |
| tiny transformer, fp32 | 118,316 tok/s | 323 M tok/CU | 1.7× MLX, 1.9–2.6× MPS |
| tiny transformer, fp16 autocast | 276,979 tok/s | 755 M tok/CU | 1.8× MLX bf16, 2.7–2.9× MPS |

Conclusions, limited to these small workloads:
- On a T4, use **fp16 autocast (with GradScaler)**, never bf16. `torch.cuda.is_bf16_supported()`
  returns True on a T4, but bf16 matmul runs at an eighth of fp16 speed. The skill and README now
  say so.
- A T4 is about 2–3× this M5 for small-model training, at 1.32 CU/h. Work that fits locally and
  runs for minutes is cheaper and faster to iterate locally; the T4 pays off for CUDA-only
  libraries, for runs long enough to free the laptop, or above the M5's 17 GB.

## 7. Checkpoint recovery (§6)

**LOCAL** (`acceptance/tests/test_ckpt.py`, 4 passed, CPU):
- the run is interrupted at step 100 and resumed in a new process;
- the parameter digest after 200 steps is bit-identical to the uninterrupted reference;
- the state restored is model, optimizer (AdamW moments), scheduler (OneCycle position),
  step, python/numpy/torch/CUDA RNG, the batch-sampler generator, config and provenance;
- resuming without a checkpoint exits with code 3 ("refusing to restart from step 0");
- a corrupt newest checkpoint (sha256 sidecar mismatch) falls back to the previous one;
- retention keeps the newest 3 checkpoints.

rcx-level checks:
- **TEST:** `rcx resume` of a job without checkpoint files fails the job loudly.
- **LIVE:** test B (§9) passed on a different T4 machine after A's runtime had been released and
  the release verified. Restored: model, optimizer, scheduler (lr 0.00240869 at step 100), RNG
  (python, numpy, torch, batch generator, CUDA). The result is bit-identical to A's uninterrupted
  run: max |Δloss| = 0.0 over all 200 steps, parameter digest `46dd159b4ab97c97` on both, and
  `did_not_restart = true`.

## 8. Budget and approval enforcement

- **TEST:**
  - grants are signed and scoped;
  - consumption is replay-protected by the ledger;
  - the concurrency limit holds under a race (a fresh, provider-reported balance is read inside
    a per-account lock);
  - reserve and monthly caps;
  - the over-budget burn rate is measured right after provisioning, and the job aborts and
    releases;
  - a fresh budget re-check runs at provisioning time (job state `refused`);
  - `--max-hours` is enforced on the VM.
- **LIVE (no compute):**
  - `rcx plan` shows the provider-reported balance and eligibility;
  - a cloud dry run is refused for an unauthorised repo;
  - no grants exist;
  - under `RCX_NO_GUI=1` every approval is denied (exit 77).

## 9. Live acceptance (§5–§7)

A and B were approved by the account owner in the RCX dialog (method `dialog`; no grants). C ran in the default mode `auto`, with nobody asked. Each wall-clock
column starts at provisioning. Commands are in `docs/LIVE_ACCEPTANCE.md`.

| | A: primary end to end | B: resume on a new runtime | C: secondary |
|---|---|---|---|
| job | `j-20261205-215800-981cf6` | `j-20261205-220215-3442d1` (`resume_of` A) | `j-20261206-211910-99946c` |
| approval | dialog, 21:58:05 | dialog, 22:02:43 | **automatic** (mode `auto`), requested by an agent, no grant, no dialog, 2026-12-06 21:19:10 |
| runtime | T4, endpoint `<endpoint>` | T4, another endpoint (another machine) | T4 (Tesla T4 15360 MB, driver 580.82.07, CUDA 13.0) on the secondary |
| rate | 1.32 CU/h, provider burn-rate delta | 1.32 CU/h | 1.32 CU/h |
| provisioned | +6.4 s | +7.9 s | +4 s |
| uploaded (5 files) | +12.1 s | +73.8 s (slow upload, cause unknown) | +11 s |
| Drive mounted | +63 s (browser consent: 46 s) | +156 s (consent again: 57 s) | **not asked**: Google wanted consent, rcx declined silently at +17 s (no browser tab, no notification); laptop relay. Dataset (12.6 MB) uploaded from the laptop and sha256-verified on the runtime by +25 s. No Drive API sign-in or share was used. |
| workload | 93 s: sysinfo, dataset staging + sha256, reference 200 steps, interrupt at 100, CUDA benchmarks | 51 s: dataset staging, restore 3 checkpoint files from A's Drive dir, steps 100–200, compare | ≈ 47 s: sysinfo, dataset staging + sha256, reference run (benchmarks off) |
| outputs | 10 files synced to Drive, read back and verified; fetched to the laptop and verified (0.2 MB) | 8 files, same checks | 9 files relayed in 1 bundle, sha256-verified, archived into the primary storage; persistence 9/9 against the runtime's manifest; fetched and verified (0.2 MB) |
| release | +162.6 s; provider no longer lists the endpoint; account at 0 runtimes, 0.0 CU/h | +217.3 s; same | +80 s; same |
| CU (rcx, measured rate × time) | **0.055** | **0.073** | **0.025** |
| budget / ceiling | 0.5 / 10.2 min | 0.5 / 6 min | 0.22 / 7.2 min |
| result | **PASS** (exit 0) | **PASS**: bit-identical resume (§7) | **PASS** (exit 0), with no human step at all |

Totals: **0.128 CU of the primary's 600** (A, B) and **0.025 CU of the secondary's 200** (C), against
the 0.25–0.3 CU expected for A and B and the 0.22 CU cap for C. No runtime was left allocated (`rcx usage`: 0 runtimes, 0.00 CU/h on both accounts).

Findings from the live runs:
1. **Drive consent is needed on every new runtime**, not once per account. Google asked on both
   A and B. rcx handled it (notification, URL file, mount retried) and each consent cost about
   1 min of T4 time (≈ 0.02 CU). The log and docs no longer say "one-time". This makes a click
   per Drive-backed runtime a provider-imposed human step. Since 2026-12-06, rcx no longer asks for
   it by default. Unattended jobs use the laptop relay (RUNBOOK §4); C verified this live. C ran for
   about 1 min, so only the final relay bundle occurred. Periodic mid-run bundles
   (every `checkpoint_sync_minutes`) are covered by tests on the fake runtime.
2. **The provider balance did not move.** `currentBalance` stayed exactly `600` after ≈ 0.13 CU
   of measured burn, while `consumptionRateHourly` reported 1.32 during both runtimes. Either the
   debit is delayed or batched, or it is rounded to whole units. That is not determinable yet;
   the ledger keeps sampling. rcx's budget enforcement uses its own measured spend
   (rate × time), so it does not depend on the debit timing.
3. **The runtime's Drive-mount `df` is not the Drive quota** (§2). Fixed.
4. **The T4 has no usable bf16** (§6). This is advice, not a code change.
5. The workload's loss stays near ln 10 because the dataset is synthetic and has no learnable
   signal at this scale. These tests check determinism, persistence and resume, not learning.

## 10. Commands demonstrated so far (exact)

```bash
uv run --no-project --python 3.12 --with pytest --with keyring --with packaging --with google-auth \
  --with google-auth-oauthlib --with requests pytest -q tests                                # 75 passed
cd ~/.research-compute/acceptance && uv run --with pytest pytest -q tests                # 4 passed
rcx run --target mps --kind debug --experiment acceptance-local -- uv run -q --extra mlx bash acceptance.sh
uv run python bench.py --devices mps --per-test-s 5 --out ../docs/evidence/bench-local-mps.json
rcx snapshot --json            # 13 files, 0.26 MB, nothing excluded, commit recorded
rcx plan --target colab --gpu T4 --kind smoke --max-hours 0.17 -- bash acceptance.sh   # 0.3 CU worst case
HOME=~/.agy2 rcx auth status   # both identities verified under agy2's HOME
rcx storage init && rcx data add <dir> --name rcx-acc-synth
rcx doctor
```

## 11. Windows live checks (2026-12-23)

One Windows 11 laptop without Drive for desktop, sharing the primary Drive with the Mac. Primary account only.

| check | result |
|---|---|
| Colab CLI sign-in, `rcx doctor --live` | **LIVE**: verified |
| Drive API sign-in with the user's own Desktop OAuth client, stored in Credential Manager | **LIVE**: verified. With the Drive API not yet enabled, the login stopped with a message naming it. |
| `rcx data add`, `verify`, `restore` of synthetic data (3 files, 5.2 MB, one non-ASCII name) | **LIVE**: SHA-256 verified, restored bytes identical |
| Restore of a dataset the Mac registered | **LIVE**: verified |
| Two writers | **LIVE**: Windows wrote only its own registry file; `datasets.json` kept the same SHA-256 |
| Local CPU job; MCP server start and tool list | **LIVE** |
| Mac reading a dataset registered from Windows | **PENDING** |
| Colab allocation from Windows; local PyTorch CUDA job | **PENDING**: not run |
