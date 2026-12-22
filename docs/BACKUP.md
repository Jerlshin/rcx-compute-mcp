# Backup, recovery and rollback

## What holds state

| item | where | contents | back up? |
|---|---|---|---|
| source | git (this repository) | code, docs, tests | GitHub is the source of truth |
| configuration | `config.toml` (git-ignored, mode 600) + automatic `state/config-backups/*.toml` | account registry, budgets, scheduling, resilience, agent dirs | yes, privately |
| ledger | `state/ledger.sqlite` (WAL) | usage samples, observed rates, jobs, runtimes, events, reservations, queue, circuit breakers, account health, availability cache, scheduling decisions | yes: compute accounting & orchestration history |
| approvals | `state/grants.json`, `state/repos.json` | signed grants, repository authorisations (HMAC-signed with the Keychain key) | optional; re-approve instead |
| job runs | `runs/<job>/` | logs, fetched outputs, status, manifests | as needed (outputs are also on Drive) |
| research data | primary Drive `My Drive/ResearchCompute/` | datasets, registry, run outputs, checkpoints | Google Drive is the durable store; use your normal Drive backup |
| credentials | login Keychain items `research-compute/*` | Colab and Drive tokens, Drive OAuth clients, approval key | **no**: re-create by signing in again |
| machine notes | `local/` (git-ignored) | your private audit notes | optional, privately |

## Backup

```bash
cd ~/.research-compute
ts=$(date +%Y%m%d)
sqlite3 state/ledger.sqlite ".backup state/ledger-$ts.sqlite"         # consistent copy while rcx runs
tar -czf ~/rcx-local-backup-$ts.tgz config.toml state/ledger-$ts.sqlite state/grants.json state/repos.json local 2>/dev/null
chmod 600 ~/rcx-local-backup-$ts.tgz
```

Keep that archive private: it contains your account e-mails. It holds no credentials.

## Recovery

- **New machine:** follow [INSTALL.md](INSTALL.md), restore `config.toml` and `state/ledger.sqlite`
  from the archive, then sign in again (`rcx auth login`, `rcx drive setup/login`). Grants signed
  with the old machine's approval key no longer verify; approve again.
- **Interrupted job (laptop slept, engine killed):** `rcx monitor JOB` or the reaper resumes the
  engine from its recorded phase without a second runtime.
- **Lost or released runtime:** `rcx resume JOB` starts a new runtime (new approval) and the
  training code resumes from the newest valid checkpoint on Drive (`RCX_RESUME=1`).
- **Checkpoint corruption:** checkpoints carry sha256 sidecars; the reference trainer falls back
  past a corrupt file. `_rcx/files.json` lists the sha256 of every synced file.
- **Orphaned runtime:** `rcx reap` stops rcx-owned runtimes by endpoint and reports any session
  it does not own; `colab sessions` (through the guard) shows what the provider still lists.
- **Lost Drive API token** (revoked, or client deleted after 6 months unused): `rcx drive status`
  names the account. Re-create the client if needed and run `rcx drive login ACCOUNT`.

## Rollback

### Configuration-only rollback (v2 migration or account edits)

Every `rcx config migrate` and `rcx accounts add|remove|enable|disable` saves a verbatim `0600`
backup in `state/config-backups/`:

```bash
rcx config rollback --json                     # restores the latest backup after validation
rcx config rollback --backup state/config-backups/config-<ts>.toml --json
```

### Code rollback

```bash
cd ~/.research-compute
git log --oneline                 # pick the last good commit or tag
git switch --detach <commit>      # or: git checkout <tag>
./install.sh                      # re-syncs the venv to that commit's requirements.lock
rcx doctor
git switch main                   # return to the current version later
```

The ledger schema is strictly additive (`CREATE TABLE IF NOT EXISTS` only, no destructive
migrations), so an older rcx reads a newer ledger safely. Restore `state/ledger.sqlite` from a
backup only if a newer version damaged it. See [docs/MIGRATION.md](MIGRATION.md) for the full
upgrade and rollback walkthrough.
