# ADR-008: One host platform layer; machines are independent controllers

- Status: accepted (2026-12-22)
- Relates to: ADR-003, ADR-004, ADR-007 (all unchanged)

## Context
rcx used macOS facilities directly (`fcntl`, `pwd`, `security`, `osascript`, `launchctl`, `caffeinate`, `/bin/bash`). It
could not be imported on Windows. The code that runs on Colab (`remote/runner.py`) is Linux code and stays so.

## Decision
1. **`rcx.platform.host`** is the only place that knows the operating system: locks, private files, processes, dialogs,
   the periodic task, credential store name, Drive for desktop discovery, device list. The rest of rcx calls it. No new
   abstraction for anything that already works everywhere (SQLite, `subprocess`, `pathlib`).
2. **Windows uses Win32 through `ctypes`**, no extra runtime dependency: `LockFileEx`, protected owner+SYSTEM ACLs, job
   objects that kill the whole process tree of a local job, `SetThreadExecutionState`, Task Scheduler.
3. **Credentials** go to the OS store: Keychain, Credential Manager, or Secret Service. Credential Manager holds at most
   2560 bytes per item, and an OAuth token can be longer, so longer values are split and protected by a hash. No store,
   or a store that fails, is an error. There is no file fallback.
4. **Engine identity** is the engine lock, which the OS releases when the process dies. The recorded pid counts only with
   its start time, so a reused pid is never taken for an engine.
5. **Storage without a mount.** The Drive API, already used for verification, also serves the registry, manifests,
   uploads and restores. It is the same tree and the same `rcx data` / `rcx storage` commands, not a second archive tool.
6. **Machines are independent controllers.** Each has its own ledger. Google Drive has no locks or transactions, so rcx
   does not pretend to coordinate through it: each machine writes only its own registry file and reads all of them merged,
   runtimes of another machine are
   never stopped or adopted, a copied state directory manages nothing. Budgets are per machine, and documented as such.

## Alternatives
- *WSL*: no rcx change, but a second OS to maintain, no Credential Manager, GPU and Drive paths through a VM.
- *pywin32 / psutil*: more dependencies for a dozen calls.
- *A lease file on Drive for multi-machine locks*: Drive offers no compare-and-swap, so two holders are possible.

## Consequences
- macOS behaviour is unchanged; CI runs one suite on macOS, Windows and Ubuntu.
- An existing installation keeps writing `registry/datasets.json`; every other machine writes
  `registry/datasets-<host id>.json`. rcx versions that know only one file do not see the other machines' datasets.
- Linux as a host works in tests with a Secret Service, but is not a supported desktop target yet.
