# ADR-001: Dynamic N-Account Registry and Configuration Schema v2

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/config.py`, `src/rcx/registry.py`, `config.example.toml`

## Context

The initial RCX implementation supported at most two hardcoded account assumptions:

1. `config._merge()` merged user `config.toml` onto `DEFAULT_TOML` recursively, which silently re-injected phantom `[accounts.primary]` and `[accounts.secondary]` tables whenever a user used arbitrary aliases or ran with only one account.
2. Several modules (`cli.py`, `storage.py`, `guard.py`, `doctor.py`, `reaper.py`, `jobs.py`) assumed either literal account names (`"primary"`, `"secondary"`) or exactly one secondary account (`next(k for k in accts if k != primary)`).
3. Adding a third or fourth compute account required ad-hoc manual edits without schema validation, atomic persistence, or migration tooling.

## Decision

1. **Configuration-driven N-account registry (Schema v2, backwards compatible with v1):**
   - Arbitrary account aliases matching `^[a-z][a-z0-9_-]{0,63}$` (excluding reserved names such as `all`, `auto`, `local`, `none`, `default`) are declared under `[accounts.<alias>]`.
   - Account names never encode roles; roles are declared explicitly via `role = "primary"` or `role = "secondary"`.
   - Rich per-account fields (`enabled`, `provider`, `priority`, `max_concurrent`, `reserve_cu`, `max_job_cu`, `max_job_hours`, `monthly_cu_cap`, `allowed_accelerators`, `denied_accelerators`, `tags`, `notes`) override global `[budget]` defaults cleanly via `config.effective_budget(account)`.
2. **Explicit invariants enforced by `registry.validate()` and `config.primary_account()`:**
   - Exactly **one** enabled account with `role = "primary"` must exist at all times. Zero or multiple enabled primary accounts fail closed with `ConfigError`.
   - Zero, one, or any number of secondary accounts may exist (`1`, `2`, `4`, `10+` accounts).
   - Duplicate non-empty emails across accounts are rejected.
   - `_merge_config()` replaces the `[accounts]` map wholesale when the user defines `[accounts.*]`, preventing phantom example accounts from leaking into runtime state.
3. **Locked, atomic, injection-safe configuration mutations:**
   - `registry.py` serializes TOML using escaped strings/arrays and round-trip parses the rendered document with `tomllib.loads()` before writing atomically under an exclusive lock (`state/config.lock`).
   - Every mutation writes a timestamped backup (`0600`) to `state/config-backups/` and supports `rcx config rollback`.
4. **Zero-reauth idempotent migration:**
   - Existing v1 configs (`primary` / `secondary`) continue working unmodified.
   - `rcx config migrate [--dry-run]` upgrades v1 to v2 without changing account aliases, Keychain service names, session paths, or Drive OAuth profiles.

## Consequences

- **Positive:** Arbitrary scaling from 1 to N accounts with zero source edits; dynamic enable/disable/add/remove via CLI; strong validation prevents misconfigured primary storage; zero re-authentication for existing installs.
- **Trade-offs:** Operators with 2+ secondary accounts must explicitly pass `--to <account>` on `rcx data share` / `unshare` instead of relying on an implicit single secondary.
