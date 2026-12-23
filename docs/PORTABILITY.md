# Portability: audit, test matrix, security review

## Audit (rcx 1.2.0 → this version)

**Stays Linux** (runs on Colab, not on your machine): `src/rcx/remote/runner.py`, the launcher text in `jobs.py`, and
everything under `/content`. Local paths that reach it are converted to `/`, UTF-8 and LF.

| Host-side area (1.2.0) | Problem on Windows | Now |
|---|---|---|
| `util.py`, `jobs.py`, `queue_mgr.py`: `fcntl.flock` | module missing | `host.lock` (`flock` / `LockFileEx`) |
| `paths.py`: `pwd`, `chmod`, `venv/bin` | import fails; mode bits mean nothing | `host.real_home`, `restrict`, `venv_script` |
| `rcx_keyring`: `security` | not available | `CredentialManager`, 2560-byte limit handled |
| `approval.py`, `util.notify`: `osascript` | not available | native message box with timeout |
| `jobs.py`: `/bin/bash -lc`, `caffeinate`, `start_new_session` | not available | `host.shell_argv`, `keep_awake`, job objects |
| `jobs.py`, `reaper.py`: `os.kill(pid, 0)` | **terminates or signals** the process | `host.pid_alive` plus start time |
| `reaper.py`: `launchctl`, plist | not available | `host.task_*` (Task Scheduler) |
| `guard.py`, `cli.py`: `os.execve` | returns to the shell too early, loses the exit code | `host.exec_replace` |
| `storage.py`, `doctor.py`: DriveFS path, `fileproviderctl`, `statvfs` | macOS only | `host.drivefs_dir`, `sync_state`, `disk_free` |
| `storage.py`, `gdrive.py`, `snapshot.py`: `str(path)` as manifest key | `\` in manifests, other versions per OS | POSIX paths, one sort order |
| `storage.py`: `rglob` | follows junctions out of a dataset | `util.walk`, junctions treated as links |
| `snapshot.py`: worktree bytes and modes | CRLF, no executable bit | bytes and modes as git records them |
| `skills.py`: symlinks | need a privilege | copies with an ownership record |
| `router.py`, `inventory.py`: MPS/MLX assumed | wrong device | `hardware.py`, CUDA target |
| everywhere: text I/O with the locale encoding | cp1252 | UTF-8 mode in every launcher, explicit encodings |

## Test matrix

The same suite runs on three systems in CI (`.github/workflows/ci.yml`), against fakes, without credentials or runtimes.

| | macOS | Windows | Ubuntu |
|---|---|---|---|
| unit, scheduler, ledger, MCP, CLI | yes | yes | yes |
| end-to-end with the fake Colab VM (real runner) | native | runner through a test-only POSIX shim | native |
| Keychain call format | yes | – | – |
| Credential Manager, Task Scheduler, job objects, ACLs, long paths | – | real OS calls | – |
| `install.ps1` in a folder with spaces, `&` and non-ASCII letters | – | yes | – |
| tests that need file symlinks | yes | if the account may create them | yes |

`tests/test_portability.py` holds the host-specific and multi-machine tests.

## Security review

- **Secrets**: only in the OS store. Windows items are per user, on this machine only (no roaming). Any process of the
  same user can read them, as with the macOS Keychain after "always allow".
- **Files**: `state\`, `runs\`, `config.toml`, tokens and secrets handed to a job have an ACL for you and SYSTEM only.
  Administrators can still take ownership, as root can on macOS.
- **Guard**: `colab.exe` on PATH is the guarded one. The unguarded CLI stays in the private `venv`. As before, this
  prevents accidents; it does not stop a program that deliberately calls the CLI inside the venv.
- **Commands**: arguments are passed without a shell. The commands are `.exe` files because `cmd` would re-read the
  arguments of a `.cmd` file.
- **Isolation**: launchers start Python with `-I`, so `PYTHONPATH` and the current folder cannot inject code.
- **Cleanup**: the reaper is off until you install it, acts on this machine's ledger only, and refuses a copied state.
- **Paths**: names from manifests and archives are checked for traversal, drive letters, streams (`a:b`) and device names.

## Installed on a real machine (2026-12-22, sanitized)

Windows 11 x64 laptop, 12 GB NVIDIA GPU, ordinary user, no symlink privilege, no Drive for desktop.

| Check | Result |
|---|---|
| `install.ps1`, first run and update; `rcx.exe`, guarded `colab.exe` on PATH | ok |
| `rcx doctor`: official CLI 0.8.1, credential store, owner-only state, GPU and driver found | ok |
| Credential Manager round trip with values up to 9000 bytes, nothing left behind | ok |
| Local run on the CUDA target | started; that Python had no PyTorch, so CUDA itself was **not** exercised |
| Google sign-in, Drive API, Colab allocation | **not run**: they need the account owner |

## Not covered

Live Drive results on Windows are in [VERIFICATION.md](VERIFICATION.md) section 11. No Colab runtime has been
allocated from Windows.
Drive for desktop discovery on Windows follows Google's documented registry settings and its local account database; it is
tested with fakes only. A race of two machines allocating on one account is limited by Google, not by rcx.
