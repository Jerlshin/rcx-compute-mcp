# rcx on Windows

rcx runs natively on Windows 10/11 x64 as an ordinary user, without WSL. Google Colab runtimes stay Linux: only the
machine you type on changes. What differs from macOS and why is in [ADR-008](adr/ADR-008-host-platform-layer.md); the
audit, test matrix and security review are in [PORTABILITY.md](PORTABILITY.md).

> The official `google-colab-cli` 0.8.1 documents macOS and Linux only. It starts and its commands load on Windows,
> and rcx keeps its token in Windows Credential Manager, but Google does not support it there.

## Install or update

```powershell
winget install --id astral-sh.uv      # and Git.Git, if missing
git clone https://github.com/Jerlshin/rcx-compute-mcp.git $HOME\.research-compute   # any folder works
cd $HOME\.research-compute
.\install.ps1                         # run it again after `git pull` to update
```

If scripts are blocked: `powershell -ExecutionPolicy Bypass -File .\install.ps1`. If company policy blocks that too,
ask IT; do not work around it.

The installer creates `venv\` from the locked dependencies, `config.toml` (never overwritten), owner-only `state\` and
`runs\`, `bin\rcx.exe` and the guarded `bin\colab.exe`. It copies the two commands to `%USERPROFILE%\.local\bin` and the
agent skills to the folders in `[agents]`. A command or skill that is not rcx's own is left alone, and PATH is not
changed: you get a message if the folder is missing from it. `-NoLink` (or `RCX_NO_LINK=1`) skips commands and skills.
`RCX_HOME` and `RCX_RUNS` work as on macOS. Keep the folder **out of OneDrive or any synchronised folder**; `rcx doctor`
checks this, because the ledger is a live SQLite database.

## Set up

1. `config.toml`: set `accounts.primary.email`. A single account is complete. To add compute accounts later:
   `rcx accounts add NAME --email ADDRESS`; they need no Drive setup, everything is stored in the primary Drive.
2. `rcx auth login primary`: one browser consent, in your own terminal.
3. Storage, either or both:
   - **Drive API** (no Drive for desktop needed): create a Desktop OAuth client as in [RUNBOOK section 5](RUNBOOK.md),
     then `rcx drive setup primary --client-json FILE` and `rcx drive login primary`. You can use the same client file as
     on your Mac, or a second client of the same Google Cloud project. Sign in again on this machine; tokens are never
     copied. Delete the file afterwards: the credential store has it.
   - **Drive for desktop**: set `accounts.primary.local_drive_mount = "auto"`, or name the folder (`'G:\My Drive'`, in
     single quotes). No drive letter is assumed. rcx refuses a mount that the Drive API shows to belong to another account.
4. `rcx storage init`, then `rcx doctor` and `rcx host`.

## Local jobs

`rcx run --target cuda -- python train.py` runs here. Before the job starts, rcx computes something on the GPU with the
*same Python*: a CPU-only PyTorch build or an old driver stops the job with the reason. Nothing is ever moved to a cloud
runtime because a local run failed. MPS and MLX are refused on Windows.

- `-- prog arg ...` starts the program directly; no shell changes the arguments.
- One quoted string (`-- "a && b"`) runs in `cmd`; choose `--local-shell powershell` or `bash` (Git Bash) instead.
- Commands for Colab always run in bash on the runtime, whatever this option says.
- While a job runs, Windows is asked not to sleep. The power plan is not changed, and closing the lid still sleeps.
- `[routing] local_cuda_gb` limits the VRAM that automatic routing plans with (default: the card's memory minus 1 GB).

## Archive and restore

```powershell
rcx data add D:\corpus --name corpus          # hash, check quota, upload, verify on Google's side, register
rcx data verify corpus                        # compare Google's SHA-256 values with the manifest
rcx data restore corpus E:\work\corpus        # download, then check count, size and SHA-256
```

An interrupted transfer continues when you run the same command again. The source is never deleted. Restore never
overwrites a file with other content, checks the free space of the destination volume first, and stores names Windows
cannot hold (`a:b`, `aux.txt`) percent-escaped and tells you.

## Agents (MCP)

```powershell
claude mcp add rcx --scope user -- "$HOME\.research-compute\bin\rcx.exe" mcp serve
```

For other agents, `rcx mcp info` prints the launch command. Use `rcx.exe` or that command, not a `.cmd` wrapper: MCP
clients start servers without a shell. rcx never edits an agent's configuration.

## Reaper

`rcx reap --dry-run` shows what it would do. `rcx reaper install [--interval 900]` registers one Task Scheduler task for
this installation, as you, with least privileges, only while you are signed in, never two at once; installing again
replaces it. `rcx reaper status` and `uninstall` manage it. The installer does not enable it.

## A Mac and a PC with the same accounts

| Shared through Google | Kept per machine |
|---|---|
| the primary Drive tree, account quotas and balances | ledger, budget, queue, sessions, approvals, credentials |

- Each machine stops, restarts and adopts only what its own ledger knows. A runtime started by rcx elsewhere is reported
  as unmanaged and never touched; adopting one that runs another machine's job is refused.
- Both machines can register datasets (`rcx data add`, or a job with new `--data`). Each writes only its own file in
  `registry/` and reads all of them, so neither can overwrite the other. No claim is needed. Update every machine: an
  older rcx does not see the other files. A dataset registered elsewhere appears once Drive has synced it.
- Do not register the same content under the same name on both machines at the same moment: Drive can then hold two
  folders of that name.
- **Budgets and concurrency limits are per machine.** Two machines can together spend up to the sum of both budgets, and
  can
  try to allocate on one account at the same moment. A runtime that the other machine created seconds ago shows no job
  yet, so a recovery after HTTP 503, or `--adopt`, could still pick it up. To rule both out, give each machine its share
  in `[budget]` and its own compute accounts (`enabled = false` for the others).
- Never copy or synchronise `state\`. A copied one is detected and refuses to manage anything.

## Remove or go back

`.\install.ps1 -Uninstall` removes the commands, skills and task. Configuration, ledger, runs and credentials stay;
`rcx auth logout NAME` and `rcx drive logout NAME` remove credentials. To go back to an earlier version, check out its tag
and run its installer; config, ledger and Drive layout are unchanged (schema 2). Versions up to 1.2.0 do not run on
Windows.

## Known limits

- Without Drive for desktop, datasets stream over the network and `rcx data` needs a connection.
- Drive for desktop on Windows gives no per-file upload state: rcx proves uploads through the Drive API or not at all.
- The time a job takes to start is dominated by process creation, which antivirus software can slow down.
- Windows on ARM, AMD and Intel GPUs are not supported as compute targets.
