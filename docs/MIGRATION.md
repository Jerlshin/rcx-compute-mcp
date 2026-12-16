# Migration Guide: Schema v1 (Two-Account) to Schema v2 (N-Account Registry)

This guide explains how existing RCX installations safely upgrade from the original two-account
(`primary` / `secondary`) configuration to the generalized N-account orchestration registry
without re-authenticating or losing historical state.

## Backwards Compatibility Guarantees

- **Zero forced re-authentication:** Existing macOS Keychain items
  (`research-compute/colab/<account>/google-colab-cli`, `research-compute/drive/<account>`,
  `research-compute/approval-key`) and `state/profiles/<account>/` directories remain bound to
  your existing account aliases (`primary`, `secondary`).
- **Existing v1 configs keep working immediately:** RCX reads schema v1 `config.toml` files
  directly and defaults missing per-account fields (`enabled = true`, `provider = "colab"`,
  `priority = 10/100`) in memory.
- **Additive SQLite ledger:** `state/ledger.sqlite` adds new tables (`reservations`, `queue`,
  `circuit_breakers`, `account_health`, `availability_cache`, `scheduling_decisions`) strictly via
  `CREATE TABLE IF NOT EXISTS`. Existing `usage_samples`, `rate_observations`, `jobs`, `runtimes`,
  `grant_usage`, and `events` rows are untouched, and older RCX versions continue reading the
  ledger safely.
- **Storage, datasets, and checkpoints preserved:** `My Drive/ResearchCompute/` layout is
  unchanged (adding only the optional `checkpoints/` top-level directory); existing dataset
  registrations in `registry/datasets.json` and past job artifacts remain valid.

## Step 1: Take a Local Backup (Recommended)

Before upgrading code or migrating `config.toml`, create a private backup archive (contains account
emails, no credentials):

```bash
cd ~/.research-compute
ts=$(date +%Y%m%d-%H%M%S)
sqlite3 state/ledger.sqlite ".backup state/ledger-$ts.sqlite"
tar -czf ~/rcx-pre-v2-backup-$ts.tgz \
  config.toml state/ledger-$ts.sqlite state/grants.json state/repos.json state/drive_ids.json 2>/dev/null
chmod 600 ~/rcx-pre-v2-backup-$ts.tgz
```

## Step 2: Update Code and Refresh Skills

```bash
cd ~/.research-compute
git fetch origin
git checkout <branch-or-tag>
./install.sh
```

`install.sh` is idempotent: it keeps your existing `config.toml`, re-syncs the private `venv/`
from `requirements.lock`, and updates the symlinked agent skills (`research-compute`,
`colab-operator`).

## Step 3: Validate Your Existing Configuration (Read-Only)

Run read-only validation before changing anything:

```bash
rcx config validate --json
rcx doctor --json
```

Verify that `"ok": true` and that your primary storage account is reported accurately.

## Step 4: Preview and Apply the Idempotent Schema v2 Migration

First preview the migration without modifying `config.toml`:

```bash
rcx config migrate --dry-run --json
```

Inspect the preview output (`migrated`, `dry_run`, `changes`, `validation`). When satisfied, apply
the migration:

```bash
rcx config migrate --json
```

What `rcx config migrate` does:
1. Acquires an exclusive lock (`state/config.lock`).
2. Writes a verbatim backup copy (`0600`) to `state/config-backups/config-<timestamp>.toml`.
3. Sets `schema = 2`, ensures `[scheduling]` and `[resilience]` sections exist (`mode = "primary_preference"`,
   `allow_multi_account = true`, `allow_account_failover = true` for seamless cross-account failover;
   opt out anytime with `allow_account_failover = false`), normalizes per-account `enabled`, `role`,
   `provider`, and `priority`, and migrates legacy `[budget.monthly_cu].<account>` entries cleanly
   without duplicating or dropping keys.
4. Round-trip parses the rendered TOML with `tomllib.loads()` and runs `registry.validate()`.
5. Atomically replaces `config.toml` (`os.replace`, mode `0600`).

Running `rcx config migrate` a second time is a safe no-op (`"migrated": false, "already_current": true`).

## Step 5: Verify Existing Credentials and Fleet Health (Zero CU Spent)

```bash
rcx accounts list --json
rcx auth status --json
rcx capacity --live --json
rcx doctor --live --json
```

Confirm:
- All previously signed-in accounts still report `verified: true` without re-running `rcx auth login`.
- Existing `rcx jobs`, `rcx usage`, and `rcx data list` show your full historical records.
- The LaunchAgent reaper (`rcx reap --dry-run`) runs cleanly against the upgraded config and ledger.

## Step 6: Adding a 3rd, 4th, or Nth Compute Account (Optional)

Add new compute accounts dynamically with zero source-code edits:

```bash
rcx accounts add compute_03 --email you.three@example.com --role secondary --priority 30 --max-concurrent 2 --reserve-cu 15
rcx accounts add compute_04 --email you.four@example.com  --role secondary --priority 40 --max-concurrent 1 --reserve-cu 15

# Human sign-in in your own terminal (one isolated Keychain slot per alias):
rcx auth login compute_03
rcx auth login compute_04

# Optional: Drive API setup if you want Drive-mounted read-only dataset sharing on the new account
rcx drive setup compute_03 --client-json ~/Downloads/client_secret_03.json
rm ~/Downloads/client_secret_03.json
rcx drive login compute_03

# Verify the expanded fleet:
rcx accounts status --live --json
rcx capacity --live --json
```

> **Note for 2+ secondary accounts:** `rcx data share NAME --to <account>` and
> `rcx data unshare NAME --to <account>` require an explicit `--to` alias whenever more than one
> secondary account exists, preventing accidental sharing with the wrong account.

## Rollback Procedure

### Configuration Rollback Only

Every `rcx config migrate` and `rcx accounts add/remove/enable/disable` writes a timestamped
backup under `state/config-backups/`. Restore the latest backup (or a specific path):

```bash
rcx config rollback --json
# or restore a specific backup file:
rcx config rollback --from ~/.research-compute/state/config-backups/config-<timestamp>.toml --json
rcx config validate --json
```

### Full Code + Config Rollback

```bash
cd ~/.research-compute
rcx config rollback
git switch main           # or git switch --detach <previous-commit>
./install.sh
rcx doctor
```

Because SQLite schema extensions are strictly additive (`CREATE TABLE IF NOT EXISTS`), rolling
back the code does **not** require restoring `state/ledger.sqlite`. Restore your pre-migration
ledger backup only if you explicitly wish to discard records written after the upgrade.
