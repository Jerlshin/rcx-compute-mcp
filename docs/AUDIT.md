# Audit (2026-12-05)

## Reference environment

| item | finding |
|---|---|
| Machine | Apple Silicon laptop (Apple M5, 10 cores, 17 GB unified memory), macOS (Darwin 27.2). |
| Local ML | MPS/MLX. Routing assumes about 9 GB of unified memory usable for ML (`routing.local_usable_gpu_gb`). |
| Python / tools | `uv` and Python 3.12. rcx runs in its own venv `<install root>/venv`. Nothing is installed globally. |
| PATH | `~/.local/bin` holds the `rcx` and `colab` symlinks (`install.sh` never replaces a file it did not create). |
| SSH | `colab ssh -- CMD` uses the user's existing public key. |

## Google Colab CLI

The official CLI is `googlecolab/google-colab-cli` 0.8.1. It shipped with the blog post of June 5, 2026, and its repo HEAD `e8c602a` is from Dec 4, 2026. Relevant behaviour:
- OAuth tokens are stored through `keyring` under one fixed service. That is why
  `rcx_keyring` adds per-account profiles.
- The token's scopes include `cloud-platform`, `colaboratory` and `drive.file`.
- The bundled skill `colab-operator` (Apache-2.0) is generated at install time from the installed
  package, with a local-policy note added, and linked for all agents. It is not stored in this repository.
- `colab usage` reports the balance, burn rate and active assignments. It does **not** report the
  plan allocation, renewal date or price per accelerator.

## Agents (as audited on the reference machine)

| agent | how it runs | skills dir |
|---|---|---|
| Claude Code (`claude` plus four account wrappers) | separate `CLAUDE_CONFIG_DIR` per account; their `skills/` dirs link to one shared directory | configured in `[agents] skill_dirs` |
| Codex (`codex`) | `~/.codex`, full-access sandbox, no approval prompts | `~/.agents/skills` |
| Antigravity (`agy`) | `~/.gemini` | `~/.gemini/config/skills` |
| Antigravity, second account (`agy2`) | wrapper with a different `HOME` whose `.gemini/config` links to the first | same as `agy` |

`rcx` resolves paths from the real home directory (`pwd`), so an agent with a different `$HOME`
doesn't split state. Phase III found one remaining case and fixed it. In-process Keychain calls (the
token check and the approval HMAC key) followed `$HOME`, so under such an agent rcx failed closed and
was unusable; no data leaked. Now:
- rcx pins its own process to the real HOME and gives local jobs the agent's HOME back;
- the token check reads item attributes only.

## Credential hygiene outside rcx

The audit also found credential-hygiene issues in *other* tools' configuration on the reference
machine (an inline agent token and an inline API key in shell start-up files). They are not rcx
defects, rcx never reads them, and they were not changed: remediation is the owner's decision.
Details are kept in the machine's local, unpublished audit (`local/`, git-ignored).

## Phase III audit of rcx itself

| area | result |
|---|---|
| plaintext credentials (rcx) | Colab tokens live only in per-account Keychain items. rcx never reads the secret to check sign-in. Logs are redacted by the CLI's formatter. Grants and repo authorisations are HMAC-signed, with the key in the Keychain. The rcx tree holds no token files. |
| snapshot exclusions | `.env*`, keys, credentials, venvs, caches, data and weights are excluded. A credential-looking file blocks the upload. Symlinks and symlinked parents that resolve outside the repo are excluded, and an explicit `--include` of one is refused. (tests) |
| path traversal / unsafe extraction | The VM runner rejects absolute paths, `..` and link members. Local artifact extraction uses `tarfile` `filter="data"`. (tests) |
| cross-account leakage | Per-profile keyring namespace that fails closed. A legacy shared `token.json` blocks every call. Jobs fail over to another enabled account only on capacity errors, when `config.allow_account_failover()` allows it; storage stays the primary Drive (ADR-007). `RCX_ACCOUNT=secondary` alone is not enough for rcx jobs. (tests) |
| budget races | Provisioning runs under a per-account file lock, after a fresh provider-reported balance and concurrency re-check. (test: 3 parallel jobs, limit 2 → 1 refused) |
| approval reuse | Grant counters are mirrored in the ledger, so restoring an older grant file cannot replay a used grant. (test) |
| runtime ownership / orphans | The ledger records each runtime's endpoint. Release is verified against the provider's session list. The reaper stops leaked rcx runtimes by endpoint and only *reports* unknown sessions. The guard refuses `colab stop --all`. (tests) |
| network interruption / supervisor crash / sleep | The engine is resumable by phase. The VM watchdog enforces `--max-hours` independently of the laptop. Checkpoints sync to Drive every 10 min. (tests for crash and lost runtime; sleep is not live-tested) |
| failed Drive mounts | A primary Drive job is refused unless Drive for desktop really syncs. Consent is requested once per job (Google asks on every new runtime), with a notification and the URL in a 0600 file; the mount is retried for 10 min, and if it still fails the runtime is released. (tests) |
| checkpoint corruption | `_rcx/files.json` holds the sha256 of every run file; Drive copies are read back and retrieved artifacts verified. Staged datasets are sha256-verified on the SSD. The reference trainer writes atomically with sidecars and falls back past corrupt checkpoints. (tests) |
| file permissions | `state/`, `state/profiles/*`, `runs/` are 0700. The consent URL file and the invocation log are 0600. |
| cross-account storage | Drive API tokens per account in the Keychain, laptop-side only; no Drive credential reaches any runtime (test scans the runtime and job files for the token). Shares are read-only, one dataset version folder each, created only after a human approval that names them, and only for `personal`/`research`/`open-source` datasets. The parent chain is verified by file ID, so nothing outside `ResearchCompute/datasets` can be shared. Re-runs reuse permissions and shortcuts. A folder rcx did not create is never reused or changed. (tests with a fake Drive that enforces the OAuth scope rules) |
| audit trail | `state/invocations.jsonl` records argv, cwd and caller process chain for every `rcx` call (no environment values except the agent selectors `CLAUDE_CONFIG_DIR`/`HOME`). |

**Nature of the guard:** the approval and budget controls are a *cooperative safeguard* for agents
that use `rcx`/`colab` from `PATH`. They are **not a sandbox**. A process running as your user
could call the CLI in the private venv directly or read the Keychain item. The agents' own
permission settings (codex: `danger-full-access`, `approval_policy = "never"`) don't stop that
either. See POLICY.md "Limits".

## Verification status of the stated requirements

| claim | status |
|---|---|
| Both accounts have Google AI Pro with Colab compute units | **LIVE**: `rcx auth status` shows a provider-reported balance for each account (VERIFICATION §2). |
| Monthly allocation (often quoted as 200 CU/month for AI Pro) | **Unverified.** Only third-party pages give a number; Google's FAQ only says "a monthly allotment". Declare it in config after checking your account. |
| Renewal dates | **Unverified.** The FAQ says units arrive "based on when your Google AI plan entitlement began". Declare the date in config; `rcx budget` also infers deposits from balance jumps. |
| 5 TB Drive storage for the primary | **LIVE**: Drive for desktop reports a 5,497.56 GB (5 TiB) limit for the primary account (VERIFICATION §2). |
| GPU eligibility (T4, L4, A100, G4, H100; TPU v5e-1, v6e-1) | The CLI accepts these names. Availability varies by account and moment; it is recorded on each allocation attempt (`rcx gpus`). T4 is **LIVE** on both accounts. |
| Per-accelerator CU/h | Seeds come from third-party pages and are marked unverified. Each is replaced by the observed provider burn-rate delta on first use (T4: 1.32 CU/h observed). |
| A100 40 vs 80 GB | Recorded from `nvidia-smi` on the first A100 job (not yet run). |

## Sources

- https://github.com/googlecolab/google-colab-cli and its `colab_cli/SKILL.md`
- https://developers.googleblog.com/introducing-the-google-colab-cli/
- https://research.google.com/colaboratory/faq.html
- https://cloud.google.com/colab/pricing
- https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/ (third-party rate figures)
