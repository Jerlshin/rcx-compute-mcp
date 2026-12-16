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

### Consequence for N accounts (1, 2, 4, 10+)

Secondary compute accounts are used **only when explicitly chosen or explicitly authorized**:
- `rcx … --account <alias>`, or `RCX_ACCOUNT=<alias> colab …`;
- `[scheduling] allow_multi_account = false` by default (`allow_auto_secondary = false` legacy
  alias); multi-account scheduling modes (`load_aware`, `lowest_cost`, `earliest_available`,
  `authorized_multi_account`) **fail closed** to the single designated primary account unless
  explicitly authorized via `--accounts ...` or `allow_multi_account = true`;
- `rcx` refuses a cloud job that has only `RCX_ACCOUNT=<non-primary>` set in the environment; it
  requires `--account <alias>`.

Even when multiple Colab accounts are configured and authorized for independent concurrent
workloads:
- `ColabProvider` hardcodes `supports_cross_account_failover = False`,
  `supports_speculative_provisioning = False`, `supports_parallel_allocation_race = False`, and
  `supports_first_available_authorized = False`;
- `failures.classify()` forces `allow_provider_failover = False` for every Colab error;
- `scheduler.select_first_available_authorized()` refuses Colab accounts (`colab_first_available_prohibited`);
- `rcx` **never** retries on another Colab account after an account hits HTTP 503, 412, 429, 403,
  an empty balance, or a budget limit;
- if the primary Colab account is currently restricted, unauthenticated, circuit-broken, or at/below
  reserve, multi-account auto-routing fails closed rather than silently routing around a Colab limit.

Accelerator fallback (`--fallback-gpu` / `--gpu auto`) always stays on the **same account**.
Running independent research experiments on separately authorized accounts with independent CU
accounting is ordinary use; switching accounts or racing allocations *to get around a restriction*
is prohibited and structurally prevented. Compute-unit aggregates shown by `rcx capacity` are
strictly marked `observability_only_non_transferable = true`.

## Constraint → enforcement

| constraint (requirement) | where it is enforced |
|---|---|
| Don't disrupt existing account configs. Don't assume Antigravity auth signs in the Colab CLI. | Separate Keychain profiles. `~/.gemini`, `~/.agy2` and the CLI's default token slot are never touched. Login is separate and explicit (`rcx auth login`). |
| Strict isolation; never overwrite one account's credentials with another's | `rcx_keyring` namespaces by profile and fails closed. Per-account `--config` session files. `--auth adc` / `-c` are refused and `GOOGLE_APPLICATION_CREDENTIALS` is dropped. Identity is verified after login, and a wrong account is signed out of that profile only. |
| No system-level privileges | Everything is user-level: `~/.research-compute`, `~/.local/bin`, one user LaunchAgent. No `sudo`. |
| Never promise an accelerator Google can't provide | The catalog is labelled "nothing here is a promise". Availability is recorded only from real allocation attempts. `unavailable` is a normal outcome. |
| Exclude secrets, envs, caches, datasets, confidential data; inspect manifests | `snapshot.py` categories plus `.rcxignore` / `.rcx.toml`. The content scan **blocks** credentials. `rcx snapshot --show` and the manifest list every file with its sha256. Repo authorisation is required, and corporate/confidential repos are refused. |
| Never overwrite local source with remote changes | Outputs go to `runs/<job>/outputs/` and Drive only. Nothing writes into the repo. |
| Don't expose the primary Drive or its credentials to secondary accounts | Refresh tokens and client secrets never leave Keychain. Secondary runtimes never receive any primary Drive token (`is_primary` defense-in-depth in `setup_drive_api()` / `_push_token()`). Secondaries get Viewer access to specific dataset versions only via shortcut or laptop relay. Primary-only short-lived access tokens (`drive_api_upload = true`) are `0600` and scrubbed on VM exit. |
| Runtime storage is ephemeral | Drive sync while running and at the end. **Drive is required by default** for jobs you approve: without it the job does not start. Grant-approved (unattended) jobs that get no Drive consent run with the laptop relay instead: sha256-verified bundles every `checkpoint_sync_minutes` into the primary storage. Final fetch to the laptop. Checkpoints are versioned on Drive. |
| Never purchase CUs, upgrade or enable billable services | `colab pay` is refused. Nothing calls billing endpoints. A zero balance blocks jobs. |
| Approval before compute (owner's choice) | The owner chose full autonomy: `[approval] mode = "auto"` approves every runtime-creating path automatically and records it in the ledger; the budget limits (reserve, per-job cap, hours, concurrency, monthly caps) remain the hard gate. Mode `ask` restores per-run approval (grant, dialog or TTY prompt; default deny). Secondary-account use still requires an explicit `--account`, and there is no automatic account switching. |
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
