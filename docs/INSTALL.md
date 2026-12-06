# Installing rcx on a new machine

Time: about 15 minutes, most of it Google sign-ins. Nothing here costs money: no billing account,
no paid API, no compute units.

## 1. Prerequisites

- macOS on Apple Silicon (rcx uses the login Keychain, `osascript` dialogs and `caffeinate`).
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12 if needed).
- One Google account with Colab compute units (e.g. Google AI Pro). A second account is optional.
- Optional but recommended: [Google Drive for desktop](https://www.google.com/drive/download/)
  signed in as the **primary** account. rcx writes datasets and secondary-job outputs into its
  local `My Drive/ResearchCompute`, and Drive for desktop uploads them. The secondary account does
  not need it.

## 2. Install

```bash
git clone https://github.com/Jerlshin/rcx-compute-mcp.git ~/.research-compute
cd ~/.research-compute
./install.sh
```

Any directory works as the install root: the launchers find it from their own location.
`install.sh` is idempotent. It:
1. creates `venv/` from `requirements.lock` (`uv pip sync`) and points it at `src/`;
2. creates `config.toml` from `config.example.toml` (mode 600) if missing;
3. links `rcx` and `colab` into `~/.local/bin`, never replacing a file it did not create;
4. generates the `colab-operator` skill from the installed Colab CLI and links both skills into
   the agent skill directories (`rcx skills install`).

Add `~/.local/bin` to `PATH` if the installer says so. Set `RCX_NO_LINK=1` to skip steps 3–4,
for example for a second checkout used only for development.

## 3. Configure

Edit `config.toml`:

| key | meaning |
|---|---|
| `accounts.primary.email` | Google account that owns the authoritative storage and is the default for compute |
| `accounts.primary.local_drive_mount` | its Drive for desktop folder, e.g. `~/Library/CloudStorage/GoogleDrive-you@example.com/My Drive` |
| `accounts.secondary.*` | optional second account; delete the table if you have one account |
| `accounts.*.monthly_allocation_cu`, `renewal_day` | what your plan gives you; Google does not report it, so rcx uses what you declare |
| `[budget]` | reserve, per-job cap, max hours, concurrency |
| `[agents] skill_dirs` | agent skill directories to link into |
| `[policy] employer_path_markers` | path fragments that trigger an "employer work" warning when authorising a repo |

Then run `rcx doctor`.

## 4. Add Google accounts (Colab)

```bash
rcx auth login primary      # opens Google sign-in; choose the primary account, paste the code back
rcx auth login secondary    # same for the secondary
rcx auth status             # verified identity, provider-reported balance and burn rate per account
```

rcx verifies that each token belongs to the configured e-mail. On a mismatch it signs that profile
out again. Signing in to Antigravity or any other Google tool does **not** sign in the Colab CLI.

## 5. Google Drive API (automatic dataset sharing; optional)

Only needed for secondary-account jobs that read datasets from the primary Drive, and for API-based
SHA-256 verification of cloud copies. For each account, signed in **as that account**:

1. Open `https://console.cloud.google.com/auth/overview/personal?authuser=EMAIL` and choose
   **Create a new project**.
2. Application type **Desktop app**, accept the terms, **Continue**, **Download JSON**.
3. Open `https://console.cloud.google.com/apis/library/drive.googleapis.com?authuser=EMAIL`, check
   that the new project is selected, and click **Enable**.
4. In a terminal:
   ```bash
   rcx drive setup primary --client-json ~/Downloads/client_secret_….json
   rm ~/Downloads/client_secret_….json
   rcx drive login primary
   ```

"Personal mode" apps can only be authorised by the account that created them. They need no
branding, verification or publishing, and their tokens do not expire after 7 days. rcx stores each
account's client and token in the Keychain and refuses to reuse one account's client for the other.
`rcx drive status` must show both accounts `verified`. Background:
[RUNBOOK §5](RUNBOOK.md#5-secondary-account-dataset-access-automatic-least-privilege).

## 6. Agent skills

`rcx skills status` lists every link. To add an agent, append its skills directory to
`[agents] skill_dirs` and run `rcx skills install`. Agents then find the `research-compute` skill on
their own. The skill tells them to plan with `rcx plan`, work inside your grant without asking,
and never sign in, approve or switch accounts themselves.

To let agents train and do research **without asking you**, authorise a folder of repositories and
create one long-lived grant ([RUNBOOK §3a](RUNBOOK.md#3a-fully-autonomous-agents)):
```bash
rcx repo authorize ~/research --tree --classification research
rcx approve --accounts primary --gpus T4,L4,A100 --max-jobs 40 --max-cu 120 --max-hours 6 \
            --valid-hours 336 --repo ~/research --note "autonomous research"
```

## 7. Optional: reaper

```bash
rcx reaper install     # LaunchAgent: every 15 min, stops idle rcx runtimes and reports orphans
```

## Update

```bash
cd ~/.research-compute
git pull --ff-only
./install.sh                    # re-syncs the venv to requirements.lock and refreshes skill links
rcx doctor
```

`rcx self-update [--version X]` upgrades only the Colab CLI inside the venv. If you do that,
regenerate the lock (`uv pip compile requirements.in -o requirements.lock --python-version 3.12`)
and run the tests. Rollback: [BACKUP.md](BACKUP.md#rollback).

## Uninstall

See [RUNBOOK §10](RUNBOOK.md#10-uninstall). In short: `rcx reaper uninstall`, sign out
(`rcx auth logout`, `rcx drive logout` for each account), remove the links that
`rcx skills status` and `~/.local/bin/{rcx,colab}` show, then delete the install root. Your
`My Drive/ResearchCompute` data is left alone.
