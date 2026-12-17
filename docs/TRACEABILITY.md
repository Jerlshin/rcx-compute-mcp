# Requirements traceability (Phase III)

Statuses are as in VERIFICATION.md: LIVE, TEST, LOCAL, PENDING (needs approved compute),
BLOCKED (needs a human action), NOT EXPOSED (no official interface reports it).

| § | requirement | implementation | evidence | status |
|---|---|---|---|---|
| 2 | Inspect implementation, docs, config, tests; run everything | baseline tarball + git `aa9ffca`; suite re-run after every change | VERIFICATION §1, §4 | LIVE / TEST |
| 2 | Recoverable baseline before changes | `~/.research-compute-baselines/rcx-baseline-20261205-phase3.tar.gz`, git history | file + `git log` | LIVE |
| 2 | Identities, profile isolation, Keychain storage | `rcx_keyring` per-profile namespace; `accounts.require_verified` (whoami vs config) | `rcx auth status`; Keychain dump (2 items, no global slot) | LIVE |
| 2 | Token refresh | CLI refresh writes back through the profile keyring | `mdat` changed past expiry, same item (VERIFICATION §2) | LIVE |
| 2 | Balances, runtime inventory | `colabcli.usage`, `ccu_info`, `sessions` | 600 / 200 CU, 0 runtimes, 0 CU/h; balance unchanged right after A+B (VERIFICATION §9, finding 2) | LIVE |
| 2 | CLI compatibility | pinned google-colab-cli 0.8.1 in private venv; guard passthrough | `rcx doctor`; `test_guard_parsing_and_passthrough` | LIVE / TEST |
| 3 | Tier, monthly CU, expiry, renewal, promo credits | not available from the provider; deposits inferred from `usage_samples` jumps | VERIFICATION §2 | NOT EXPOSED (hypothesis labelled) |
| 3 | GPU configurations | provider `eligibleGpus/ineligibleGpus/eligibleTpus` → router + budget | H100 ineligible on both accounts | LIVE |
| 3 | Drive quota and usage | Drive for desktop account record (runtime `df` dropped: it is the VM disk) | primary 5 TiB / 42.33 GB (2026-12-05 21:50) | LIVE (primary) / NOT EXPOSED (secondary) |
| 3 | Duration and concurrency limits | not exposed; rcx enforces ≤ 11.5 h and ≤ 2 concurrent | `config.toml [budget]`; tests | NOT EXPOSED / TEST |
| 3 | Explain 600 vs 200 without inventing | provider vs documented rules vs hypothesis kept separate | VERIFICATION §2 | done (unverified hypothesis) |
| 4 | Primary storage and layout | `storage.init`, `SUBDIRS` (+ `exports/`) | tree on Google Drive (`isUploaded = 1`, item IDs) | LIVE |
| 4 | Secondary (legacy `drive_api_all_accounts = false` only; default is ADR-007 shared primary storage): authorised datasets only, own output, no full-Drive sharing | Viewer share of `datasets/` + `ResearchCompute-secondary/`; offline `isShared` preflight | RUNBOOK §5; live refusal; `test_secondary_dataset_job_refused_before_approval_when_datasets_are_not_shared` | BLOCKED (your share) / LIVE (refusal) |
| 4 | Permissions, isolation, integrity, checkpoint persistence | `_rcx/files.json` + Drive read-back; sha256 dataset staging | A: 10/10, B: 8/8 Drive copies verified; checkpoint hash identical across runtime, Drive, laptop and B | LIVE |
| 4 | Stage datasets to the runtime SSD | runner `stage()` → `/content/rcx-data/<name>` | A and B: staged and sha256-verified in 1 s / 4 s | LIVE |
| 4 | No destructive operations | prune is dry-run by default; nothing deletes Drive data | code review | TEST |
| 5 | Cost estimate, strict budget, explicit approval before allocation | `rcx plan`, `--budget-cu`, approval dialog, provisioning lock | A and B each approved in the dialog; measured 1.32 CU/h vs 0.5 CU budget | LIVE |
| 5 | ≤ 10 min, ≈ 0.5 CU; abort if over budget | `--max-hours 0.17` (VM watchdog), measured-rate abort | A: 2.7 min, 0.055 CU; abort path `test_measured_rate_over_budget_aborts_and_releases` | LIVE / TEST |
| 5 | Steps 1–16 (provision … record CU) | engine phases + runner + `acceptance/` | VERIFICATION §9 A (`j-20261205-215800-981cf6`) | LIVE |
| 6 | Resume after termination, restore full state, no silent restart, separate approval | `rcx resume` + `RCX_RESUME`; runner refuses an empty source; `train.py --mode resume` | B (`j-20261205-220215-3442d1`): bit-identical on another T4; local tests; resume safety tests | LIVE / LOCAL / TEST |
| 7 | Secondary acceptance; explicit selection; no primary consumption; no auto-switch | `--account secondary` required; no failover code | `test_secondary_requires_explicit_choice_and_sweeps`, `test_unavailable_accelerator_falls_back_on_same_account_only`; live C `j-20261206-211910-99946c` (secondary T4, 0.025 CU, no human step; primary balance not used) | LIVE |
| 8 | Local CPU / MPS / MLX vs CUDA benchmarks, perf per CU | `acceptance/bench.py`, `bench_report.py` | `docs/evidence/bench-local-*.json`, `live-A-bench-*` | LOCAL / LIVE (T4) |
| 9 | Tested reference configs | see README "Reference configurations" (tested vs untested) | README | LOCAL / TEST, others marked untested |
| 10 | All agents discover the skill and run rcx from an arbitrary repo | shared skill links; invocation audit log | VERIFICATION §5 (5 of 8 LIVE; 3 blocked by their own auth or quota) | LIVE / BLOCKED |
| 11 | Security audit items | see AUDIT.md "Phase III audit" | 18 safety tests | TEST |
| 11 | Plaintext credential remediation plan, without touching credentials | AUDIT.md findings table | masked reads only | done (awaiting the owner's go-ahead) |
| 11 | Guard documented as a cooperative safeguard, not a sandbox | AUDIT.md, POLICY.md "Limits" | – | done |
| 12 | Autonomous plan → cost → approval → orchestration; human only for auth, approval, provider steps | skill workflow; `--json`; notifications for consent; standing grant + `repo authorize --tree` (RUNBOOK §3a); agents never shown a dialog; laptop relay when unattended jobs get no Drive consent | agent runs (§5); A/B: human steps were only approval and per-runtime Drive consent; unattended path: 3 tests (fake runtime) | LIVE (attended); TEST (unattended relay) |
| 13 | Documentation set | README, ARCHITECTURE, RUNBOOK, POLICY, AUDIT, VERIFICATION, LIVE_ACCEPTANCE, TRACEABILITY | this folder | done |
| 14 | Independent verification and evidence-backed verdicts | VERIFICATION §11 (after the live runs) | – | PENDING |
| 15 | Never purchase, activate billing, bypass restrictions, allocate unapproved, upload confidential data, expose tokens, delete data, leave runtimes, rebuild, over-engineer | guard blocks `pay`/`--auth adc`/`-c`/`stop --all`; approvals; repo authorisation; snapshot blocking; verified release + reaper | tests + masked reads + no compute used so far | TEST / LIVE |
| ext | Cross-account storage via the official Drive API (added after A/B) | `gdrive.py` (own OAuth client, per-account Keychain tokens, file-ID discovery, idempotent read-only share + shortcut, two-sided verification), `jobs.py` datasets phase, `storage.py` classification / cloud-copy check | `tests/test_drive.py` (10); RUNBOOK §5; VERIFICATION §3, §9 | TEST / LIVE (§9) |
| ext | Least privilege, credential isolation | primary `drive` (needed for Drive-for-desktop files; code limited to dataset version folders), secondary `drive.file` + `drive.metadata.readonly`; no Drive token on any runtime | tests (token scan, scope rules); AUDIT "cross-account storage" | TEST |
| ext | Upload once, verify before GPU, archive secondary outputs to primary | `--data PATH` dedup registration; sha256 of the cloud copy before provisioning; primary copy sha256-verified before release | tests; live C (§9) | TEST / LIVE (§9) |
