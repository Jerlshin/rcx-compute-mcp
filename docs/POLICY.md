# Policy: Google's rules and how each constraint is enforced

## Colab FAQ (https://research.google.com/colaboratory/faq.html, read 2026-12-05)

The page says: "The following are disallowed from all managed Colab runtimes". The list includes:
- "using multiple accounts to work around access or resource usage restrictions"
- "employing techniques such as containerization to circumvent anti-abuse policies"
- "connecting to remote proxies", "mining cryptocurrency", "file hosting, media serving, or other
  web service offerings not related to interactive compute with Colab", …

Rules that apply only to free runtimes ("without a positive Colab compute unit balance") include
"remote control such as SSH shells". **"Paid users whose compute unit balance is exhausted will
revert to the free-of-charge tier policies and restrictions."** For that reason `rcx` treats a
zero balance as a hard stop. `colab ssh -- CMD` is only for diagnostics on paid runtimes.

On runtimes, the FAQ says:
- "notebooks can run for at most 12 hours, depending on availability and your usage patterns".
  `rcx` caps jobs at 11.5 h and requires checkpointing for anything longer.
- "Idle timeouts only apply if code execution terminates." This is why the runner runs inside a
  busy kernel cell.
- "Colab does not publish these limits, in part because they can vary over time." So no
  accelerator, rate or lifetime is ever promised; they are only observed.

On Google AI plans, the FAQ says they include "a monthly allotment of Colab compute units" and
that the units "are deposited each month based on when your Google AI plan entitlement began".
It gives **no per-plan numbers**.

### Multi-account failover & owner-controlled scheduling policy

By default (`[scheduling] allow_multi_account = true`, `allow_account_failover = true`), RCX is
configured for seamless autonomous agent training across all enabled configured accounts:

- **Default unpinned runs (`rcx run ...` without `--account`):** RCX prefers the designated
  primary account first (for fast direct Drive API transfers) and **automatically fails over
  sequentially across all remaining enabled accounts** (`secondary`, `compute_03`, `compute_04`, …)
  whenever an account hits HTTP 503, GPU usage/rate limits (HTTP 429), concurrency limits
  (HTTP 412), insufficient CU, accelerator ineligibility (HTTP 400), auth errors, or restrictions,
  selecting the **first account that grants access**.
- **Sequential, never parallel races:** RCX tries candidate accounts one at a time and releases
  each failed account's atomic reservation before trying the next — avoiding duplicate VM
  allocations and double CU billing.
- **Explicit pinning & opt-out:**
  - Pass `--account <alias>` to pin a job strictly to one account (no cross-account failover).
  - Pass `--accounts a,b` to limit failover to a specific subset of accounts.
  - Set `[scheduling] allow_account_failover = false` and `allow_multi_account = false` in
    `config.toml` to disable automatic account switching entirely and stay strictly on the primary
    account unless `--account` is passed.
- **Provider Terms notice:** Google Colab's published FAQ states that *"using multiple accounts to
  work around access or resource usage restrictions"* is disallowed on managed runtimes. Enabling
  or disabling `allow_account_failover` is an explicit owner policy decision; each configured
  account still maintains completely isolated credentials, independent CU accounting, non-zero paid
  CU balance checks (never reverting to free tier), and zero cross-account credential sharing.
  Compute-unit aggregates shown by `rcx capacity` remain `observability_only_non_transferable = true`.

## Constraint → enforcement

| constraint (requirement) | where it is enforced |
|---|---|
| Don't disrupt existing account configs. Don't assume Antigravity auth signs in the Colab CLI. | Separate Keychain profiles. `~/.gemini`, `~/.agy2` and the CLI's default token slot are never touched. Login is separate and explicit (`rcx auth login`). |
| Strict isolation; never overwrite one account's credentials with another's | `rcx_keyring` namespaces by profile and fails closed. Per-account `--config` session files. `--auth adc` / `-c` are refused and `GOOGLE_APPLICATION_CREDENTIALS` is dropped. Identity is verified after login, and a wrong account is signed out of that profile only. |
| No system-level privileges | Everything is user-level: `~/.research-compute`, `~/.local/bin`, one user LaunchAgent. No `sudo`. |
| Never promise an accelerator Google can't provide | The catalog is labelled "nothing here is a promise". Availability is recorded only from real allocation attempts. `unavailable` is a normal outcome. |
| Exclude secrets, envs, caches, datasets, confidential data; inspect manifests | `snapshot.py` categories plus `.rcxignore` / `.rcx.toml`. The content scan **blocks** credentials. `rcx snapshot --show` and the manifest list every file with its sha256. Repo authorisation is required, and corporate/confidential repos are refused. |
| Never overwrite local source with remote changes | Outputs go to `runs/<job>/outputs/` and Drive only. Nothing writes into the repo. |
| Keep primary Drive credentials minimal on runtimes | Refresh tokens and client secrets never leave Keychain. Runtimes, of any configured account under `drive_api_all_accounts = true` (default, ADR-007: one storage, many compute accounts), get only a short-lived (~1 h) primary access token, `0600`, refreshed only until the run (final sync included) ends, then blanked, scrubbed and deleted on VM exit. `drive_api_all_accounts = false` restores the isolation model (no primary token on non-primary runtimes; per-version Viewer shares or the laptop relay). Data outside `storage.SHAREABLE` never runs on another account's runtime, including through failover. |
| Runtime storage is ephemeral | Drive sync while running and at the end. **Drive is required by default** for jobs you approve: without it the job does not start. Grant-approved (unattended) jobs that get no Drive consent run with the laptop relay instead: sha256-verified bundles every `checkpoint_sync_minutes` into the primary storage. Final fetch to the laptop. Checkpoints are versioned on Drive. |
| Never purchase CUs, upgrade or enable billable services | `colab pay` is refused. Nothing calls billing endpoints. A zero balance blocks jobs. |
| Approval before compute (owner's choice) | The owner chose full autonomy: `[approval] mode = "auto"` approves every runtime-creating path automatically and records it in the ledger; the budget limits (reserve, per-job cap, hours, concurrency, monthly caps) remain the hard gate. Mode `ask` restores per-run approval (grant, dialog or TTY prompt; default deny). Explicit `--account` pins a single account, and `[scheduling] allow_account_failover = false` disables automatic cross-account failover. |
| Prevent unexpected expenditure | Worst-case estimate before approval. Probe-then-commit with the real burn rate. In-job budget and reserve monitoring. VM-side max-hours watchdog. Idle reaper. Release in `finally`. |

## Limits of these controls (honest)

The guard and the approvals stop **accidental** or rule-following agent spending. Every agent here
runs as your macOS user, and Codex runs with `danger-full-access`. An agent that deliberately set
out to misbehave could call the private venv's CLI directly with the profile variables, and the
Keychain would not stop it, because the token item is readable by the same interpreter. The real
backstops are:
- your Colab balance and the 11.5 h cap;
- the reaper;
- reviewing `rcx jobs` and `rcx budget`.
