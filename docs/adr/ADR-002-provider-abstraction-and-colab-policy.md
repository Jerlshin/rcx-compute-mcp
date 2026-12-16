# ADR-002: Provider Abstraction and Seamless Sequential Multi-Account Failover

- **Status:** Accepted (Updated 2026-12-16)
- **Date:** 2026-12-16
- **Modules:** `src/rcx/provider.py`, `src/rcx/scheduler.py`, `src/rcx/failures.py`, `src/rcx/jobs.py`

## Context

Autonomous coding agents frequently encounter HTTP 503 capacity errors, GPU usage limits (HTTP
429 / usage cap), active session caps (HTTP 412), or exhausted CU balances on a single Google Colab
account while other configured, paid accounts owned by the same researcher sit idle. Blocking
automatic account switching created an operational bottleneck for unattended training.

At the same time, parallel allocation races (issuing `colab new` simultaneously across multiple
accounts and killing the losers) risk duplicate VM leaks and double CU billing, and operators must
still be able to pin a single account (`--account <alias>`) or opt out of failover entirely.

## Decision

1. **Configurable `ComputeProvider` capabilities (`src/rcx/provider.py`):**
   - Every provider reports a `ProviderCapabilities` record:
     - `supports_non_allocating_availability`
     - `supports_cross_account_failover`
     - `supports_speculative_provisioning`
     - `supports_parallel_allocation_race`
     - `supports_first_available_authorized`
   - `ColabProvider.capabilities()` reads `[scheduling] allow_account_failover` and
     `allow_multi_account` (both default `true`) to enable sequential cross-account failover and
     first-available selection while keeping `supports_parallel_allocation_race = False` and
     `supports_speculative_provisioning = False` so no duplicate VMs are ever allocated.
2. **Seamless sequential failover in `scheduler.py` and `jobs.py`:**
   - Default `primary_preference` prefers the primary account first (for fast direct Drive API
     transfers) and populates `fallback_accounts` with all remaining enabled accounts.
   - If the primary account is full, out of CU, breaker-open, or fails during provisioning with
     HTTP 503, GPU usage/rate limits, HTTP 412 concurrency limits, ineligibility, auth failure, or
     restriction, `Engine._allocate_round()` immediately releases the failed account's reservation
     and tries the next enabled account — selecting the **first account that grants access**.
   - On account switch (`Engine._switch_account()`), RCX updates ledger attribution, rewrites
     `upload/job.json` and `remote_job.json` for the winning account's Drive/dataset paths,
     guarantees zero primary Drive tokens are sent to secondary runtimes, and archives outputs back
     into the primary Drive tree with SHA-256 verification.
3. **Explicit pinning, grant scoping & opt-out:**
   - `--account <alias>` strictly pins a job to one account with zero cross-account failover.
   - Account-scoped approval grants restrict failover strictly to accounts authorized by the grant.
   - Setting `[scheduling] allow_account_failover = false` (and `allow_multi_account = false`)
     disables automatic account switching globally.

## Consequences

- **Positive:** Autonomous training pipelines seamlessly absorb single-account HTTP 503 and usage
  errors across 2, 4, or N accounts without manual intervention, duplicate VMs, or credential
  leakage.
- **Trade-offs / Provider Notice:** Google Colab's FAQ advises against using multiple accounts to
  work around access or resource restrictions; operators accept this policy choice by leaving
  `allow_account_failover = true` or may disable it via `allow_account_failover = false`.
