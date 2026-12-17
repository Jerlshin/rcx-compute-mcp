# ADR-007: One storage, many compute accounts

- **Status:** Accepted (supersedes ADR-005 decision 3, "never send primary tokens to secondary runtimes")
- **Date:** 2026-12-17
- **Modules:** `src/rcx/config.py`, `src/rcx/jobs.py`, `src/rcx/gdrive.py`, `src/rcx/remote/runner.py`

## Context

ADR-005 made the primary Drive the single authoritative store but let only **primary** runtimes upload to it
through the Drive API. A job that ran on another account (chosen by the scheduler or reached through
capacity failover) had no fast path to the primary Drive. An unattended runtime cannot mount Drive (Google asks
for a browser click on every new runtime), so these jobs fell back to the **laptop relay**:

- checkpoints reached the primary storage only every `checkpoint_sync_minutes`, through `colab download`
  (about 2.4 MB/s), and only while the laptop was awake;
- datasets were uploaded from the laptop instead of being read from the primary Drive;
- a mount, where one happened, wrote into the *secondary's* own small Drive (`ResearchCompute-secondary`).

In production (job j-20261217-125153-a1d8db) an A100 job failed over from the primary (`NO_RUNTIMES`) to the
secondary and lost direct Drive durability for its whole run. Compute capacity is what the accounts pool;
storage should not depend on which account won the allocation.

## Decision

1. **Storage account ≠ compute account.** `config.storage_account()` (the primary) owns every durable byte.
   Every Drive lookup the engine makes uses it: the run folder, token minting, dataset/resume/HF-cache folders,
   the persistence check, the fetch after release and `rcx pull`.
   `jobs.run_folder_names()` is the single definition of a run's location:
   `<primary drive_root>/runs/<repo>/<experiment>/<job>`.
2. **`[autonomy] drive_api_all_accounts = true` (default).**
   - Runtimes of every enabled account get the primary's short-lived (~1 h) Drive access token, under the same
     rules as primary runtimes: `0600`, refreshed by the laptop, not refreshed once the runner finalises,
     scrubbed on exit.
   - The refresh token and the client secret still never leave the Keychain.
   - `false` restores the ADR-005 isolation model (per-version read-only shares and the laptop relay).
3. **Non-primary runtimes never mount Drive.** A mount is always the runtime account's *own* My Drive, which is
   not the storage. Such runtimes use, in order: the Drive API with the primary token, then the laptop relay.
4. **Datasets are not shared with other accounts** under shared storage. The runtime reads the primary's
   sha256-verified cloud copy through the Drive API, or the laptop uploads the registered files.
   - Classification still applies: data outside `storage.SHAREABLE` never runs on another account's runtime.
   - This holds at plan time, and engine-time failover drops non-primary candidates for such jobs.

## Consequences

- **Positive:**
  - Failover and multi-account scheduling no longer cost durability.
  - Checkpoints move at Google-internal bandwidth from every account.
  - Resume, `rcx pull` and the HF cache work the same whichever account computed.
- **Trade-off:**
  - A primary access token with the `drive` scope is present on runtimes of the other configured accounts for
    the life of the job. Every configured account belongs to the same person, and the token gives exactly what a
    primary Drive mount would.
  - Operators who want strict isolation set `drive_api_all_accounts = false` (or `drive_api_upload = false`).
- Long jobs still depend on the laptop engine staying awake to refresh the token. The runner keeps everything
  on the VM, and the fallback package now includes every file not confirmed on Drive.
