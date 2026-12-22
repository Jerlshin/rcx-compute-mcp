# Installing rcx on a new machine

Time: about 15 minutes, most of it Google sign-ins. Nothing here costs money: no billing account,
no paid API, no compute units.

## 1. Prerequisites

- macOS on Apple Silicon (rcx uses the login Keychain, `osascript` dialogs and `caffeinate`). On Windows follow [WINDOWS.md](WINDOWS.md) instead.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12 if needed).
- One or more Google accounts with Colab compute units (e.g. Google AI Pro). Exactly one enabled
  account is designated `role = "primary"` (authoritative storage); any number of secondary compute
  accounts may be added dynamically.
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

Edit `config.toml` (or add/manage accounts dynamically with `rcx accounts add|enable|disable|remove`):

| key | meaning |
|---|---|
| `schema` | `2` (schema v1 configs remain supported; upgrade idempotently with `rcx config migrate`) |
| `accounts.<alias>.role` | `"primary"` (exactly one enabled account owns authoritative storage) or `"secondary"` (0..N compute accounts) |
| `accounts.<alias>.email` | Google account email verified at login; must be unique across configured accounts |
| `accounts.<alias>.enabled` | `true` or `false` (`rcx accounts enable\|disable <alias>`) |
| `accounts.<alias>.local_drive_mount` | Drive for desktop folder on the primary account, e.g. `~/Library/CloudStorage/GoogleDrive-you@example.com/My Drive` |
| `accounts.<alias>.quota_project` | optional GCP project ID with `colaboratory.googleapis.com` enabled for Public API LRO allocation (`rcx public-api setup`) |
| `accounts.<alias>.priority`, `max_concurrent`, `reserve_cu`, `max_job_cu`, `monthly_cu_cap`, `allowed_accelerators`, `denied_accelerators` | optional per-account overrides of `[budget]` defaults |
| `[scheduling]` | default scheduling mode (`primary_preference`), `allow_multi_account` (`true`), `allow_account_failover` (`true`), `global_max_concurrent`, queue `fairness` |
| `[capacity]` | `wait_minutes`, `retry_minutes`, `use_public_api` (`true`), `allow_high_mem_fallback` (`true`) |
| `[resilience]` | `probe_max_workers`, circuit breaker thresholds/cooldowns, `ambiguous_503_max_retries`, `availability_cache_ttl_seconds` |
| `[budget]` | global default reserve, per-job cap, max hours, per-account concurrency |
| `[agents] skill_dirs` | agent skill directories to link into |
| `[policy] employer_path_markers` | path fragments that trigger an "employer work" warning when authorising a repo |

Then run `rcx config validate` and `rcx doctor`.

## 4. Add Google accounts (Colab)

```bash
rcx accounts add compute_03 --email you.three@example.com --role secondary   # optional: 3rd, 4th, Nth account
rcx auth login primary         # opens Google sign-in; choose the primary account, paste the code back
rcx auth login secondary       # repeat for each configured compute alias
rcx auth status                # verified identity, provider-reported balance and burn rate per account
rcx capacity --live            # unified fleet inventory + local Apple Silicon
```

rcx verifies that each token belongs to the configured e-mail. On a mismatch it signs that profile
out again. Signing in to another Google tool does **not** sign in the Colab CLI.

## 4b. Enable Colab Public API (recommended for fast headless A100/GPU allocation)

Google's official Colab Public REST API (`colaboratory.googleapis.com`) allocates runtimes via
Long-Running Operations (`:wait` up to 200 s) instead of legacy `/tun/m/assign`'s ~30 s HTTP 503
cutoff, and supports automatic `SHAPE_HIGHMEM` fallback on `NO_RUNTIMES`. Enabling the service on
your own GCP quota project is free and requires no billing account:

```bash
rcx public-api setup                          # auto-detects Drive OAuth GCP project per account
rcx public-api setup primary --project ID     # or specify an explicit GCP project ID
rcx public-api status
```

If an account does not have `quota_project` configured (or `colaboratory.googleapis.com` returns
`SERVICE_DISABLED` / `401` / `403`), `rcx` falls back transparently to legacy `colab new`.

## 5. Google Drive API (recommended)

With it, the runtime of **every** account (ADR-007) uploads checkpoints and outputs straight into the primary
Drive inside Google's network, and reads datasets, resume checkpoints and the HF cache from there. Without it,
durability comes from the laptop relay (~2.4 MB/s, laptop must stay awake). Only the **primary** needs this
setup; the secondary needs it only in legacy isolation mode (`[autonomy] drive_api_all_accounts = false`).
Signed in **as the primary**:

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
`rcx drive status` must show the primary `verified` (and the secondary too in legacy mode). Background:
[RUNBOOK §5](RUNBOOK.md#5-drive-api-setup-and-legacy-secondary-dataset-access).

## 6. Agent skills

`rcx skills status` lists every link. To add an agent, append its skills directory to
`[agents] skill_dirs` and run `rcx skills install`. Agents then find the `research-compute` skill on
their own. By default (`[approval] mode = "auto"`) they plan with `rcx plan` and run without
asking you; the `[budget]` limits in `config.toml` are the only gate, so set them to what you are
willing to spend. Set `mode = "ask"` for a dialog or grant per run
([RUNBOOK §3](RUNBOOK.md#3-approvals)).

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
