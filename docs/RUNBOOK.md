# Runbook

## 1. Manage accounts and sign in (human only)

RCX supports any number of accounts (1, 2, 4, 10+) with arbitrary lowercase aliases and exactly one
enabled `role = "primary"` storage account. Manage accounts without editing code:

```bash
rcx accounts list             # configured accounts, roles, priorities, validation status
rcx accounts add compute_03 --email you.three@example.com --role secondary --priority 30
rcx accounts disable compute_03
rcx accounts enable compute_03
rcx config validate           # verify registry invariants (exactly one enabled primary)

rcx auth login primary        # opens a URL; sign in as <primary-account>, paste the code back
rcx auth login compute_03     # same, for any secondary account alias
rcx auth status               # verified email per account + provider-reported balance / burn rate / runtimes
rcx capacity --live           # bounded concurrent fleet inventory + local Apple Silicon + queue
```
- Run this in your own terminal. Login refuses to run without a TTY, so agents cannot start it.
- Pick the right Google account on the consent page. If the email doesn't match the config, `rcx`
  signs out **that profile only** and exits with code 3.
- Each account's token goes to its own Keychain item
  (`research-compute/colab/<account>/google-colab-cli`). Antigravity's sign-ins (`~/.gemini`,
  `~/.agy2`) are separate and are neither read nor changed. Signing in to Antigravity does **not**
  sign the Colab CLI in.
- To sign in again later: `rcx auth login primary --force`. To sign out: `rcx auth logout secondary`.

## 2. Verify allocation, renewal and quotas

| what | how | label |
|---|---|---|
| balance, current burn rate, active runtimes | `rcx usage --live`, `rcx auth status` | provider-reported |
| per-accelerator burn rate | measured automatically at each provisioning (`rcx gpus`) | observed |
| real GPU model and VRAM | recorded from `nvidia-smi` on each job (`rcx gpus`, `rcx status JOB`) | observed |
| GPU availability | recorded at each allocation attempt (`rcx gpus`) | observed, not a promise |
| monthly allocation, deposit day | the Google One / Colab pages in a browser → `config.toml` | **declared** |
| deposits | inferred from upward balance jumps in the ledger (`rcx budget`) | inferred |
| Drive storage quota | `rcx storage quota` (Drive API `about`) | provider-reported |

The CLI has no API for the plan's monthly allocation or renewal date. Check them while signed in
to each account:
- https://colab.research.google.com/signup ("Colab Paid Services Pricing" / your subscription);
- https://one.google.com.

Then record them:
```toml
[accounts.primary]
monthly_allocation_cu = 0   # replace with the real number
renewal_day = 0             # day of month units arrive
```

## 3. Approvals

**Default: no approvals** (`[approval] mode = "auto"` in `config.toml`). Every runtime, sweep,
resume, raw `colab new`, dataset share and repository authorisation is approved automatically and
recorded in the ledger (`rcx` events: `APPROVED automatically`). Repositories are authorised on
first cloud use as `research`. Paths matching `[policy] employer_path_markers` are refused instead.
What still stops a run is the budget: account reserve, per-job CU cap, max hours, concurrency and
optional monthly caps (`[budget]`), all checked against the provider-reported balance. Jobs never
wait for Drive consent (§4).

Set `mode = "ask"` to restore approvals. Then every runtime that consumes compute units needs one of
the following, checked in this order:
1. A **grant**: a pre-approved, bounded batch that you create:
   ```bash
   rcx approve --gpus T4,L4 --max-jobs 5 --max-cu 30 --max-hours 3 --valid-hours 24 --repo ~/path/to/repo
   rcx grants                    # list (shows signature validity, remaining jobs and CU)
   rcx grants --revoke GRANT_ID
   ```
   Creating a grant opens the approval dialog itself. Grants are HMAC-signed with a key kept in your
   Keychain, so editing `state/grants.json` invalidates them.
2. A **macOS dialog** (Approve / Deny) when **you** run rcx. It times out after 5 minutes and
   counts as denied.
3. A **terminal prompt**, only when there is no GUI and the caller isn't an agent.

**Agents never get a dialog.** A request from Claude Code, Codex or Antigravity that no grant
covers is denied at once (exit **77**) and you get a notification, so an agent never stalls
waiting for a click. Set `[autonomy] agent_dialogs = true` in `config.toml` to have agents' requests
open the dialog instead. Creating a grant and authorising repositories always need your own click,
including when an agent starts the command. There is no environment variable or flag that approves
automatically.

**Repo authorisation**, once per repository: `rcx repo authorize PATH --classification
research|personal|open-source`, or once for a whole folder: `rcx repo authorize ~/research --tree`
(every repository below it, including ones created later; paths matching
`[policy] employer_path_markers` are excluded and still need their own authorisation).
`corporate` and `confidential` are refused. `rcx repo list` lists authorisations and
`rcx repo revoke PATH [--tree]` removes one.

### 3a. Fully autonomous agents

Do this once, in your own terminal; agents then train, evaluate and iterate without asking:
```bash
rcx repo authorize ~/research --tree --classification research
rcx approve --accounts primary --gpus T4,L4,A100 --max-jobs 40 --max-cu 120 --max-hours 6 \
            --valid-hours 336 --repo ~/research --note "autonomous research"
```
The grant is the agents' spending limit. Every job, sweep, resume and raw `colab new` draws
estimated CU and a job from it. The account reserve, per-job cap, concurrency limit, release
verification and "no account switching" all still apply. A batch spanning both accounts always
needs you. Check headroom with `rcx grants`, stop everything with `rcx grants --revoke ID`.
Drive consent no longer blocks unattended jobs (§4).

## 4. Drive on the runtime

Each job mounts the account's Drive on the VM (`colab drivemount`) so checkpoints and outputs
survive the runtime. If Google asks for consent, the job cannot mount Drive without you. You get a
notification with the exact command:
```bash
RCX_ACCOUNT=primary colab drivemount -s <session>
```
When you approved the job yourself, it waits up to 10 minutes. Without Drive it is **not started**
and the runtime is released. To run anyway, accept the risk explicitly with `--drive-optional`, or
use `--no-drive`.

**Unattended jobs** (mode `auto`, or a grant) use the Drive API first on the primary account, unless
the job requests a Hugging Face cache on the mounted filesystem. Jobs that try the mount do so
without opening a browser and can continue through the laptop relay if consent is required or
mounting times out.

**Every job: direct Drive API upload into the primary Drive (default).** If `rcx drive login primary` has
been done, the runtime (of whichever account computes it, ADR-007) uploads checkpoints and outputs straight to
`My Drive/ResearchCompute/runs/<repo>/<experiment>/<job>/`. It uses the Drive API inside Google's
network (resumable 64 MiB chunks), and Google's sha256 of every upload is checked against the
runtime's. The laptop carries none of the data. It creates the job folder and gives the runtime
only a 1-hour access token, refreshed about every 20 minutes until the run ends; the refresh token and client secret stay
in the Keychain. That token can reach the whole primary Drive, which is the same access Colab's
own Drive mount gives a runtime. Non-primary runtimes never mount their own Drive. Keep the token off
non-primary runtimes with `[autonomy] drive_api_all_accounts = false`, or off every runtime with
`[autonomy] drive_api_upload = false`.

**Jobs without Drive API access** (primary Drive login missing, or the switches above turned off) get
their durability from the **laptop relay**:
- rcx uploads the job's registered datasets and, for `rcx resume`, the previous job's checkpoints
  from the primary storage, sha256-verified on the runtime;
- every `checkpoint_sync_minutes`, the runner bundles new and changed run files. The engine
  streams each bundle to disk, verifies it and every file's sha256, archives the files into
  `My Drive/ResearchCompute/runs/<repo>/<experiment>/<job>/` and acknowledges with an upload, so
  the runtime frees the space. Bundles whose files all have newer versions waiting are skipped.
  The runtime packs no new bundle while two are unconfirmed. The relay moves about 2.4 MB/s
  (`colab download`), roughly an hour per 9 GB checkpoint, so large checkpoints belong on the
  Drive API path;
- after the run, persistence is verified against the runtime's `files.json`
  (`persistence.method = laptop relay`).

If the runtime is lost, everything up to the last relay cycle is safe and `rcx resume` restarts
from it. The relay needs the laptop awake (the engine runs under `caffeinate`). Set
`[autonomy] unattended_drive = "wait"` to make unattended jobs require Drive like attended ones.

## 5. Drive API setup and legacy secondary dataset access

> **Default since 1.2.0 (ADR-007):** only the **primary** needs the one-time setup below. Every account's runtime
> then reads datasets and writes run files straight to the primary Drive with the primary's short-lived token;
> nothing is shared with other accounts. The secondary's own setup and the dataset sharing described here apply
> only in legacy isolation mode (`[autonomy] drive_api_all_accounts = false`).

In legacy mode rcx shares datasets with the secondary itself, through the official Google Drive API. The
secondary never gets the primary's credentials or its whole Drive. It gets **read-only access to
exactly the dataset versions a job uses**, and only after you approve that job (the dialog names
each share).

### One-time setup (per account: about 2 minutes, then one consent)

The Drive API needs an OAuth client that belongs to you. The Colab CLI's token can't be used:
it belongs to Google's Colab client, and Google refuses Drive API calls from it without a quota
project. rcx therefore uses **one Google Auth Platform "Personal mode" project per account**. A
Personal-mode client can only be authorised by the account that created it, so the accounts stay
separate by construction. It needs no branding, verification or publishing, has no 7-day token
expiry, and costs nothing (no billing account, only the free Drive API).

For each account (primary first), signed in as that account:
1. https://console.cloud.google.com/auth/overview/personal?authuser=ACCOUNT_EMAIL →
   **Create a new project** (e.g. `rcx-drive-primary`).
2. Application type **Desktop app** (the "AI-powered agent" option is not needed) → accept the
   terms → **Continue** → **Download JSON**. The secret is shown only once.
3. https://console.cloud.google.com/apis/library/drive.googleapis.com?authuser=ACCOUNT_EMAIL →
   with that project selected → **Enable**.
4. In a terminal:
   ```bash
   rcx drive setup primary --client-json ~/Downloads/client_secret_….json   # into the Keychain
   rm ~/Downloads/client_secret_….json                                     # the Keychain has it now
   rcx drive login primary          # browser consent as the primary (scope: drive)
   ```
   Legacy isolation mode only: then the same for `secondary` (scopes `drive.file` + `drive.metadata.readonly`).
5. `rcx drive status` shows the primary (and, in legacy mode, the secondary) `verified`.

rcx refuses to reuse one account's client for the other, and refuses to store a token for the
wrong account or for a consent with unticked boxes. To rotate a client secret, use **Add secret**
on the client page, run `rcx drive setup ACCOUNT --client-json NEW.json` (the existing consent is
kept), then disable and delete the old secret. Google deletes OAuth clients that are unused for
six months; rcx then reports the error and you repeat steps 1–4.

Scopes, and why:
- **primary `drive`**: everything in `ResearchCompute/` was created by Drive for desktop, and
  `drive.file` cannot touch files another client created. rcx's code shares only one registered
  dataset version folder at a time, after checking by file ID that its parents are
  `ResearchCompute/datasets/<name>/`.
- **secondary `drive.file` + `drive.metadata.readonly`**: it creates and manages only its own
  `ResearchCompute-shared` folder and shortcuts. It can read metadata (to verify sizes and sha256)
  but cannot download or change your other files through rcx.

### What happens on a secondary job with `--data`

Legacy isolation mode only. Before any GPU is allocated, and after your approval:
1. The primary's cloud copy is verified file by file: sha256 as Google reports it. A dataset that
   is still uploading is waited for (up to `[storage] dataset_sync_wait_minutes`, default 30); a
   mismatch refuses the job.
2. The dataset version folder is shared with the secondary as **Viewer**, without a notification
   email. An existing share is reused.
3. In the secondary's My Drive, rcx creates (or reuses) `ResearchCompute-shared/datasets/<name>/`
   and a shortcut `<version>` → the shared folder. Folders rcx creates carry an `appProperties`
   tag; a same-named folder rcx did not create stops the job rather than being touched.
4. The secondary's view is verified with its own credentials: it can download, and it sees every
   file with the right size and sha256.
5. The runtime then reads `/content/drive/MyDrive/ResearchCompute-shared/datasets/<name>/<version>`
   through its own Drive mount, copies it to the SSD and verifies sha256 again.

Outputs: the secondary writes to its own `ResearchCompute-secondary/` (durable during the run).
At the end, rcx fetches and verifies the artifacts, copies them into the primary's
`ResearchCompute/runs/…` (verified again), and only then releases the runtime. Drive for desktop
uploads that copy under the primary account, so it counts against the primary's 5 TiB.

```bash
rcx data verify NAME            # primary cloud copy (sha256) + recorded shares
rcx data share NAME --to secondary     # share ahead of time (asks for approval)
rcx data unshare NAME --to secondary   # remove the secondary's access and its shortcut
```

Without Drive API access, rcx falls back to a share you made by hand: Viewer on
`ResearchCompute/datasets` plus a shortcut in `My Drive/ResearchCompute-shared`. If neither
exists, a secondary `--data` job is refused before approval.

## 6. Running and following jobs

```bash
rcx plan …                      # always first: explainable schedule, rationale, worst-case CU
rcx run --gpu L4 --max-hours 2 --experiment baseline -- python train.py
rcx run --account compute_03 --gpu T4 --queue --priority 80 -- python train.py
rcx queue                       # queued jobs and active atomic reservations
rcx queue dispatch              # dispatch eligible queued jobs up to concurrency caps
rcx queue cancel JOB            # cancel a queued job and free pending reservation
rcx jobs                        # recent jobs     rcx status JOB --json   rcx logs JOB -n 100
rcx wait JOB --timeout 540      # bounded wait (agents: loop on this)
rcx stop JOB                    # graceful (SIGTERM → final sync → fetch → release)   --now: immediate
rcx resume JOB [--account X]    # new job from same snapshot, restores verified checkpoints from primary Drive
rcx monitor JOB                 # restart a dead engine (the reaper also does this)
```

## 7. Budget policy (`config.toml [budget]`)

| setting | default |
|---|---|
| `reserve_cu` | 15 (never go below) |
| `max_job_cu` | 40 |
| `max_job_hours` | 6 (hard limit 11.5; Colab runtimes live at most ~12 h) |
| `max_concurrent_per_account` | 2 |
| `idle_stop_minutes` | 30 |
| `checkpoint_sync_minutes` | 10 |
| `[budget.monthly_cu]` | optional local cap per account |

Rates start from **unverified seed values**. The first real provisioning of each accelerator
measures the true rate. If that rate makes the job exceed its budget, the runtime is released at
once (`aborted`).

## 8. Reaper

`rcx reaper status|install|uninstall`. It is a LaunchAgent `com.user.research-compute.reaper`
that runs `rcx reap --quiet` every 15 minutes. Each run it:
- stops rcx/wrapper runtimes that have been idle longer than `idle_stop_minutes`;
- **reports** runtimes it didn't create (browser notebooks, other tools) and never stops them;
- restarts dead job engines;
- closes ledger rows for runtimes that no longer exist.

Run it manually with `rcx reap --dry-run`. Logs go to `state/logs/reaper.*.log`.

## 9. Troubleshooting

| symptom | action |
|---|---|
| `not signed in` (exit 4) | `rcx auth login <account>` in a terminal |
| exit 77 `NOT APPROVED` | dialog denied or timed out; or no GUI and an agent context. Approve, or create a grant. |
| `budget policy refused` | read the listed violation; lower `--max-hours`, use a cheaper accelerator, wait for runtimes to end |
| `waiting` | All candidate accounts returned a retryable failure (`transient_capacity`, `ambiguous_provider`, `rate_limited`, `concurrency_limit`, or `network_failure`). `rcx status JOB --json` reports `failure_classification` and `retry_status` (attempt, backoff, next retry, deadline). `rcx stop JOB` cancels while it waits within about 1 s; a stop that arrives during an allocation attempt takes effect when that attempt returns, and a runtime it still obtained is released at once. |
| `ambiguous_provider` (HTTP 503 on a new account) | If an account has never succeeded on Colab before, HTTP 503 may mean Colab Terms of Service have not been accepted yet. Open `https://colab.research.google.com/` once in a browser as that account. When `allow_account_failover = true` (default), RCX automatically tries your other enabled accounts; if all fail ambiguously, retries are capped by `ambiguous_503_max_retries`. |
| `account_restricted` / circuit breaker open | Colab returned HTTP 403 or abuse/restriction text, or repeated failures tripped the breaker. Inspect `rcx capacity --json` and `rcx doctor --json`. Unpinned jobs automatically skip circuit-broken accounts and try remaining healthy accounts; pinned `--account` jobs fail fast. |
| `corrupted resume checkpoint … sha256 mismatch` | `runner.py` verified restored checkpoints against `_rcx/files.json` and detected corruption. Inspect the Drive run folder and recover an intact checkpoint before resuming. |
| `multiple secondary accounts exist … pass --to` | When 2+ secondary accounts are configured, pass `--to <alias>` explicitly on `rcx data share` / `unshare`. |
| `unavailable` | The allowed accelerators could not be allocated. `rcx status JOB --json` and `rcx logs JOB` show classified failure details and hints. Use `--gpu auto --vram-gb N` or `--fallback-gpu` for same-account alternatives. |
| `snapshot blocked` | a credential-looking string is in a tracked file; remove it, or exclude the file in `.rcxignore` |
| `lost` | Colab reclaimed the runtime; `rcx resume JOB` restores from Drive checkpoints |
| 401/403 from the CLI | `rcx auth status`; then `rcx auth login <account> --force` |
| `Google Drive for desktop is not running` (primary Drive job refused) | Start Google Drive and wait until `rcx doctor` shows `[ok] primary storage really syncing`. Otherwise the VM and the laptop would create two `ResearchCompute` folders. `--no-drive` runs anyway, with outputs only at the end. |
| job waits on "approve Drive access as …" | Open the link in `runs/<job>/drive_consent_url.txt` in a browser signed in to that account and approve. The job retries for 10 min; if it never mounts, the runtime is released. |
| a Drive consent page on every job | Expected: Google asks for Drive consent on every new Colab runtime, not once per account. Approve it promptly; the runtime is billed while it waits. |
| "datasets in the primary Drive is not shared with anyone" (secondary job) | Nothing was provisioned. Do §5: share `ResearchCompute/datasets` with the secondary as Viewer, and add the shortcut in its `My Drive/ResearchCompute-shared`. |
| job state `refused` | The fresh budget/concurrency re-check at provisioning time failed: another job took the slot or the balance changed. Nothing was allocated. |
| `X is not eligible for <account>` | The provider reports that accelerator as ineligible (currently H100 on both accounts). Pick another; `rcx gpus` shows eligibility. |
| `RELEASE NOT VERIFIED` in a job log / notification | `rcx auth status` (runtimes, burn rate), then `rcx reap`. The ledger row stays open until the provider no longer lists the runtime. |
| `resume requested but … holds no checkpoint files` | The source job never wrote checkpoints, so rcx refuses to restart silently from step 0. Fix the checkpointing and start a new run. |
| `dataset … sha256 mismatch after staging` | The Drive copy differs from the registered version (corruption, or an edit by hand). Re-register it with `rcx data add`. |
| `Drive upload of … did not finish`, `ConnectionAbortedError 10053`, `bad record mac` in `rcx.log` | The network damages or drops the data (seen on a phone hotspot). Nothing wrong is stored: TLS and Google's SHA-256 reject it. Change the network, or lower `[storage] transfer_workers`, then run the same command; it continues. |
| `Drive consent for … did not complete` / Google shows `client_user_mismatch` | That account's client belongs to another account's Personal-mode project. Create the client while signed in as this account (§5 steps 1–3) and run `rcx drive setup ACCOUNT --client-json …` again. |
| `that client already belongs to primary` | You imported the primary's client for the secondary. Each account needs its own Personal-mode project and client. |
| `Drive access for ACCOUNT expired or was revoked` | Run `rcx drive login ACCOUNT`. If Google deleted the client after six months without use, re-create it first (§5). |
| `rcx drive status` shows `client project NO` | No client imported for that account yet: §5. |
| an agent with its own `HOME` (agy2) sees odd behaviour | rcx pins its own process to your real HOME. Check `state/invocations.jsonl` for the caller and `rcx doctor`. |
| `colab … refuses: legacy token file` | `~/.config/colab-cli/token.json` would be shared by both accounts. Move it away; sign in with `rcx auth login`. |
| anything else | `rcx doctor --live`, `state/logs/rcx.log`, `runs/<job>/engine.log`, `runs/<job>/exec.log` |

Upgrade the official CLI: `rcx self-update` (into the private venv). Then run `rcx skills install`
to refresh Google's skill text and `rcx doctor`.

## 10. Uninstall

This removes only what this install created:
```bash
rcx reaper uninstall
rm ~/.local/bin/rcx ~/.local/bin/colab
rcx skills status                      # lists every skill link rcx made; remove those, e.g.
rm ~/.agents/skills/{research-compute,colab-operator} ~/.claude/skills/{research-compute,colab-operator} \
   ~/.gemini/config/skills/{research-compute,colab-operator}
rcx auth logout primary; rcx auth logout secondary                 # before removing the venv
rcx drive logout primary; rcx drive logout secondary               # Drive API tokens (revoked at Google)
security delete-generic-password -s research-compute/approval-key   # HMAC key for grants
rm -rf ~/.research-compute                                          # keeps nothing; copy runs/ first if needed
```
`My Drive/ResearchCompute` is left alone. Delete it in Drive yourself if you want to.
