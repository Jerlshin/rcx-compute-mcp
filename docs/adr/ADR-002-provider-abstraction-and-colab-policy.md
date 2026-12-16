# ADR-002: Provider Abstraction and Fail-Closed Google Colab Anti-Circumvention Policy

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/provider.py`, `src/rcx/scheduler.py`, `src/rcx/failures.py`

## Context

RCX needed two things that are in tension if conflated:

1. A clean, extensible scheduling and provisioning architecture capable of supporting multiple compute accounts, future compute providers (where selecting the first available authorized resource across pools is permitted), and deterministic fake providers for automated testing.
2. Strict compliance with Google Colab's published FAQ, which disallows *"using multiple accounts to work around access or resource usage restrictions"* on managed Colab runtimes.

## Decision

1. **Explicit `ComputeProvider` abstraction with `ProviderCapabilities`:**
   - Every provider declares a frozen `ProviderCapabilities` record:
     - `supports_non_allocating_availability`
     - `supports_cross_account_failover`
     - `supports_speculative_provisioning`
     - `supports_parallel_allocation_race`
     - `supports_first_available_authorized`
   - `ColabProvider` hardcodes **all five** flags to `False`. Colab exposes non-allocating `ccu-info` (balance, burn rate, active assignments, eligibility) and `assignments`, but no live GPU stock probe, and prohibits cross-account circumvention.
2. **Fail-closed enforcement across three layers:**
   - **Classification layer (`failures.py`):** When `provider == "colab"`, `ClassifiedFailure.allow_provider_failover` is unconditionally `False` regardless of caller arguments.
   - **Scheduler layer (`scheduler.py`):**
     - Multi-account scheduling modes (`load_aware`, `lowest_cost`, `earliest_available`, `authorized_multi_account`) fail closed to the single primary account unless explicitly authorized via `[scheduling] allow_multi_account = true` or `--accounts ...`.
     - If the primary Colab account is currently limited, restricted, unauthenticated, or at/below reserve, multi-account auto-routing fails closed rather than silently routing around a Colab limit.
     - `select_first_available_authorized()` refuses any Colab account (`colab_first_available_prohibited`) and only permits first-available selection on providers whose `ProviderCapabilities.supports_first_available_authorized` is `True`.
   - **Execution engine (`jobs.py`):** Once a job is assigned to an account, `Engine.provision()` may only try same-account accelerator fallbacks (`--fallback-gpu` / `--gpu auto`); it never switches accounts on HTTP 503, 412, 429, 403, or quota exhaustion.
3. **Permitted multi-account usage:**
   - Users and authorized agents may run **independent** research jobs on distinct explicitly chosen or authorized accounts (`--account compute_02`, `--accounts primary,compute_02` with `allow_multi_account = true`) while each account's CU balance, concurrency cap, credentials, and failures remain strictly isolated.

## Consequences

- **Positive:** Clean provider-agnostic interface for testing and future non-Colab providers; provably fail-closed Google Colab policy compliance verified by unit, scheduler, and adversarial tests.
- **Trade-offs:** When a Colab GPU returns HTTP 503 on account A, RCX will wait/retry on account A or fall back to another eligible GPU on account A — it will never automatically jump to account B.
