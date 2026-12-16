# Benchmark and Stress-Test Report

- **Date:** 2026-12-16
- **Host:** Apple Silicon (`macOS-27.2.1-arm64`), Python `3.12.16`
- **Isolation:** 100% deterministic fake provider / fake CLI (`tests/fake_colab.py`) and isolated
  temporary SQLite WAL databases. **Zero live Colab calls, zero real compute units spent.**

---

## 1. Bounded Concurrent Non-Allocating Inventory Probes

Measured `inventory.fleet_summary(live=True)` across 1, 2, 4, and 10 simulated accounts comparing
serial (`probe_max_workers = 1`) versus bounded concurrent probing (`4`, `8`, `10`).

### 1A. Subprocess Probes (`fake_colab.py` — `whoami`, `usage`, `_ccu-info` per account)

| Accounts | `probe_max_workers` | Median Wall Time (ms) | Min (ms) | Max (ms) | Healthy | Speedup vs 1 Worker |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 72.6 | 72.5 | 73.3 | 1 / 1 | 1.00x |
| 1 | 4 | 71.5 | 70.7 | 71.8 | 1 / 1 | 1.02x |
| 2 | 1 | 142.4 | 141.4 | 144.1 | 2 / 2 | 1.00x |
| 2 | 4 | 82.7 | 77.8 | 85.8 | 2 / 2 | 1.72x |
| 4 | 1 | 285.3 | 285.2 | 285.9 | 4 / 4 | 1.00x |
| 4 | 4 | 101.3 | 99.4 | 112.6 | 4 / 4 | 2.82x |
| 10 | 1 | 720.6 | 718.4 | 727.8 | 10 / 10 | 1.00x |
| 10 | 4 | 263.0 | 262.5 | 267.8 | 10 / 10 | 2.74x |
| 10 | 8 | 251.9 | 244.8 | 266.9 | 10 / 10 | 2.86x |

### 1B. Simulated Network Latency Probes (150 ms per Account API Round-Trip, 10 Accounts)

| Accounts | `probe_max_workers` | Wall Time (ms) | Speedup vs 1 Worker |
|---:|---:|---:|---:|
| 10 | 1 | 1,890.5 | 1.00x |
| 10 | 4 | 595.7 | 3.17x |
| 10 | 8 | 450.6 | 4.20x |
| 10 | 10 | 283.9 | 6.66x |

**Takeaway:** Bounded concurrent probing reduces 10-account fleet inventory checks from ~1.9 s to
~0.60 s at the default `probe_max_workers = 4` (and ~0.28 s at 10 workers) with zero SQLite lock
errors after fixing first-boot WAL initialization locking (`ledger._INIT_LOCK`).

---

## 2. Atomic SQLite Reservation Contention (`BEGIN IMMEDIATE`)

- **Workload:** 16 concurrent threads issuing 240 `acquire_reservation` -> `activate_reservation` ->
  `release_reservation` cycles across 10 accounts (`global_max_concurrent = 6`,
  `max_concurrent_per_account = 2`, `balance = 50 CU`, `reserve_cu = 15 CU`).

| Metric | Measured Result | Invariant Target | Pass |
|---|---:|---:|:---:|
| Total reservation attempts | 240 | 240 | Yes |
| Elapsed wall time | 0.179 s | — | — |
| Sustained throughput | **1,343.0 ops/s** | — | — |
| Median acquisition latency (p50) | **0.13 ms** | — | — |
| Tail acquisition latency (p95 / p99) | 26.38 ms / 140.05 ms | — | — |
| Acquired / Rejected | 56 / 184 | — | — |
| Peak simultaneous global slots | **6** | `<= 6` | **PASS** |
| Peak simultaneous per-account slots | **2** | `<= 2` | **PASS** |
| CU reserve violations (`balance - reserved < 15`) | **0** | `0` | **PASS** |
| SQLite lock / transaction errors | **0** | `0` | **PASS** |
| Leaked reservations after completion | **0** | `0` | **PASS** |

---

## 3. Persistent Priority Queue Throughput & Multi-Account Fairness

- **Workload:** 120 jobs enqueued across 10 accounts with intentionally skewed arrival (account 1
  submits 40 jobs; accounts 2–10 submit 8–9 jobs each; random priorities 20–90; 10 cancellations;
  `global_max_concurrent = 6`), then claiming the first wave via `queue_mgr.claim_next(max_claims=10)`.

| Fairness Policy | Enqueue 120 Jobs (ms) | Claim Wave Latency (ms) | Wave 1 Claimed (Cap = 6) | Distinct Accounts in Wave 1 |
|---|---:|---:|---:|---:|
| `fifo` | 110.2 | 3.85 | 6 | 5 / 6 |
| `priority` | 105.9 | 1.47 | 6 | 4 / 6 |
| `round_robin` | 111.9 | 1.62 | 6 | **6 / 6 (100% spread)** |
| `fair_share` | 116.5 | 1.51 | 6 | **6 / 6 (100% spread)** |

**Takeaway:** Both `round_robin` and `fair_share` achieve 100% account spread across available
global slots (~1.5 ms claim time) even under skewed bursty submissions.

---

## 4. Failure Classification & Circuit Breaker Stress

- **Workload:** 500 randomized provider error payloads drawn across all 10 failure classes across 10
  Colab accounts, with 60 persistent SQLite circuit-breaker updates.

| Metric | Measured Result | Invariant Target | Pass |
|---|---:|---:|:---:|
| Total classifications | 500 | 500 | Yes |
| Distinct `FailureKind` classes observed | **10 / 10** | 10 | **PASS** |
| Total wall time (incl. 60 SQLite breaker writes) | **54.7 ms** (~9,140 ops/s) | — | — |
| Colab `allow_provider_failover == True` violations | **0** | `0` | **PASS** |
| Persistent circuit breakers tripped cleanly | 16 | `> 0` | **PASS** |

---

## 5. Explainable Scheduler Latency (Cached Inventory, Persistent Audit Log)

Median `scheduler.schedule(..., persist=True)` wall time in milliseconds across 1, 2, 4, and 10
accounts for all 6 scheduling modes (including SQLite `scheduling_decisions` audit persistence):

| Mode | 1 Account (ms) | 2 Accounts (ms) | 4 Accounts (ms) | 10 Accounts (ms) |
|---|---:|---:|---:|---:|
| `explicit` | 4.45 | 5.48 | 5.64 | 5.20 |
| `primary_preference` | 4.41 | 5.29 | 5.25 | 5.17 |
| `lowest_cost` | 4.65 | 10.51 | 16.41 | 39.37 |
| `earliest_available` | 4.67 | 10.08 | 15.60 | 37.26 |
| `load_aware` | 4.72 | 10.04 | 15.49 | 36.98 |
| `authorized_multi_account` | 4.68 | 9.80 | 16.12 | 38.67 |

**Takeaway:** Single-account scheduling remains constant at ~5 ms regardless of registry size;
full multi-account evaluation scales linearly at ~3.7 ms per candidate account (~38 ms for 10
accounts including full rationale, score breakdown, policy checks, and SQLite audit record).

---

## 6. Automated Concurrency & Fault-Injection Test Coverage

In addition to the benchmarks above, the permanent automated test suite (`tests/`) runs:
- `test_randomized_ten_account_concurrency_stress`: 40 concurrent randomized multi-account queue,
  inventory, circuit-breaker, and reservation workers across 10 accounts (`12` threads).
- `test_concurrent_dataset_registry_mutations_and_drive_ids_locking`: concurrent `dataset_add`,
  `record_share`, and `drive_ids` updates verifying zero lost updates.
- `test_simultaneous_status_and_capacity_queries_across_different_home_envs`: 6 simultaneous
  subprocesses operating from distinct `$HOME` directories and working directories.
- `test_failed_runtime_termination_keeps_ledger_open_until_verified`,
  `test_corrupted_checkpoint_detected_on_resume_and_idempotent_archival`,
  `test_interrupted_api_upload_bounds_chunk_retries_without_hanging`,
  `test_timeout_during_assign_reconciles_existing_runtime_without_duplicate`.

Full test suite verification: **131 passed, 0 failed** in 93.92 s.
