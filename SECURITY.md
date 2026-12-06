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
| Drive API OAuth client (Personal mode), per account | login Keychain, `research-compute/drive/<account>` / `oauth_client` | `gdrive.py` on the laptop | shared between accounts (import refuses a client already used by the other account) |
| Drive API token, per account | login Keychain, `research-compute/drive/<account>` / `oauth_token` | `gdrive.py` on the laptop | written to a job file or sent to any runtime (a test scans job files and the fake VM for it) |
| Approval HMAC key | login Keychain, `research-compute/approval-key` | signing grants and repository authorisations | exposed in files (grants carry only the signature) |

Downloaded OAuth client JSON files should be deleted after `rcx drive setup` imports them. rcx
keeps no token files. A legacy shared Colab `token.json` blocks every call until removed.

## Least privilege

- Colab CLI: Google's own client and scopes. `--auth adc`, `-c`, `colab pay` and
  `GOOGLE_APPLICATION_CREDENTIALS` are refused or removed.
- Drive API, primary: `drive`. Datasets uploaded by Drive for desktop are not visible to a
  `drive.file` app. rcx's code only touches `ResearchCompute/datasets/<name>/<version>`
  folders, found by file ID with the parent chain verified, and folders it created itself.
- Drive API, secondary: `drive.file` + `drive.metadata.readonly`. It can create its own
  shortcut folder and verify the shared files' metadata. It cannot modify or re-share the
  primary's data.
- Sharing: `reader` permission for one named account on one dataset version folder, with no
  notification e-mail. Never `anyone` or `domain`. Only after a human approval that names it. Only
  for datasets classified `personal`, `research` or `open-source`.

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
