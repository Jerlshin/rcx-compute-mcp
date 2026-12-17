# Security

## Model

rcx runs on one macOS user account and acts for that user with their own Google accounts. It
protects against **mistakes and over-eager agents**: unapproved spending, the wrong account,
uploading secrets or confidential data, leaking credentials to a cloud runtime, and runtimes left
running. It is **not a sandbox** against a process that deliberately bypasses it. Such a process,
running as the same user, could call the Colab CLI in the private venv directly or read the
user's Keychain.

## Where credentials live

| credential | stored | used by | never |
|---|---|---|---|
| Colab CLI OAuth token, per account | login Keychain, `research-compute/colab/<account>/google-colab-cli` | the official CLI, run by rcx on the laptop | written to a file, printed, sent to a runtime |
| Drive API OAuth client (Personal mode), per account | login Keychain, `research-compute/drive/<account>` / `oauth_client` | `gdrive.py` on the laptop | shared between accounts (import refuses a client already used by any other account) |
| Drive API refresh token, per account | login Keychain, `research-compute/drive/<account>` / `oauth_token` | `gdrive.py` on the laptop | written to a job file, printed, or sent to any runtime |
| Drive API short-lived access token (~1 h) for the **primary** (the storage account) | minted in memory by `gdrive.py` on the laptop; written to `drive_token.json` (`0600`) on the job's runtime when `[autonomy] drive_api_upload = true` and Drive is not mounted. With `drive_api_all_accounts = true` (default) that includes runtimes of the other configured accounts: one storage, many compute accounts (ADR-007) | `remote/runner.py` (refreshed about every 20 min until the run, final sync included, has ended; then blanked by the laptop, and scrubbed and deleted by the runner at exit) | a refresh token or client secret; set `drive_api_all_accounts = false` to keep it off non-primary runtimes (ADR-005 isolation), or `drive_api_upload = false` to disable it everywhere |
| Approval HMAC key | login Keychain, `research-compute/approval-key` | signing grants and repository authorisations | exposed in files (grants carry only the signature) |

Downloaded OAuth client JSON files should be deleted after `rcx drive setup` imports them. rcx
keeps no long-lived token files on the laptop. A legacy shared Colab `token.json` blocks every call
until removed. Secret patterns (`ya29.*`, `1//0*`, `GOCSPX-*`, bearer headers, `hf_*`, API keys)
are automatically redacted from `rcx.log`, `runner.log`, SQLite ledger events, notifications, JSON
CLI outputs, and optional MCP server responses.

## Least privilege

- Colab CLI: Google's own client and scopes. `--auth adc`, `-c`, `colab pay` and
  `GOOGLE_APPLICATION_CREDENTIALS` are refused or removed.
- Drive API, primary: `drive`. Datasets uploaded by Drive for desktop are not visible to a
  `drive.file` app. rcx's code only touches `ResearchCompute/datasets/<name>/<version>`
  folders, found by file ID with the parent chain verified, and folders it created itself.
- Drive API, secondary: `drive.file` + `drive.metadata.readonly`. It can create its own
  shortcut folder and verify the shared files' metadata. It cannot modify or re-share the
  primary's data.
- Account isolation across arbitrary N accounts: every configured alias has its own Keychain
  service (`research-compute/colab/<alias>/google-colab-cli`), Drive Keychain item
  (`research-compute/drive/<alias>`), session state file (`state/profiles/<alias>/sessions.json`),
  and independent ledger accounting. Disabled accounts are refused by both `rcx` and the guarded
  `colab` wrapper.
- Sharing: `reader` permission for one named secondary account on one dataset version folder, with
  no notification e-mail. Never `anyone` or `domain`. Only after approval naming the share. Only
  for datasets classified `personal`, `research` or `open-source`. With 2+ secondary accounts,
  `rcx data share` / `unshare` requires an explicit `--to <account>` target.
- Configuration integrity: `registry.py` validates account aliases against strict regexes, round-trip
  parses serialized TOML with `tomllib.loads()` before atomic writes under `state/config.lock`, and
  writes `0600` backups before every mutation.

## Data that is never uploaded

Snapshots exclude `.env*`, private keys, credential files, virtual environments, caches, data and
model weights, plus anything excluded by `.rcxignore` / `.rcx.toml`. A content scan blocks the
upload if a credential-looking value is found. Datasets classified `corporate` or `confidential`
are refused by `rcx data add` and by sharing. Repositories need a one-time human authorisation
before any snapshot of them leaves the machine.

## This repository

- No credentials, account identifiers, Drive item IDs, runtime identifiers or personal paths are
  committed. `config.toml`, `state/`, `runs/`, `venv/` and `local/` are git-ignored.
- `scripts/privacy_check.py` and Gitleaks run in CI on every push.
- Evidence logs under `docs/evidence/` are passed through `scripts/sanitize_evidence.py` before
  they are committed.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository (Security → Advisories → Report a
vulnerability) rather than a public issue. Don't include live credentials in reports.
