"""Small shared helpers: atomic files, logging, notifications, formatting."""

from __future__ import annotations

import contextlib
import fcntl

import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rcx import paths


def now() -> float:
    return time.time()


def iso(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")


def dur(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def new_id(prefix: str = "") -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}{stamp}-{secrets.token_hex(3)}"


def write_json(path: Path, data: Any, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except json.JSONDecodeError:
        return default


def log(message: str, *, level: str = "info", component: str = "rcx") -> None:
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log_file = paths.LOGS / "rcx.log"
    try:
        if log_file.exists() and log_file.stat().st_size > 5 * 1024 * 1024:
            os.replace(log_file, log_file.with_suffix(".log.1"))
    except OSError:
        pass
    line = f"{datetime.now().isoformat(timespec='seconds')} {level.upper():5} [{component}:{os.getpid()}] {message}\n"
    with open(log_file, "a") as f:
        f.write(line)


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Exclusive advisory lock across processes (released on exit or crash)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def provision_lock(account: str):
    """Serialises "check budget -> allocate runtime" per account (engine and raw-CLI guard)."""
    return file_lock(paths.profile_dir(account) / "provision.lock")


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def gui_available() -> bool:
    """True when a macOS GUI session can show dialogs (not over plain SSH)."""
    if sys.platform != "darwin" or os.environ.get("RCX_NO_GUI"):
        return False
    if os.environ.get("SSH_CONNECTION") and not os.environ.get("TERM_PROGRAM"):
        return False
    return Path("/usr/bin/osascript").exists()


def notify(title: str, message: str) -> None:
    """Best-effort macOS notification; never raises."""
    if not gui_available():
        return
    script = 'on run argv\n display notification (item 2 of argv) with title (item 1 of argv)\nend run'
    try:
        subprocess.run(["/usr/bin/osascript", "-e", script, title, message[:240]],
                       capture_output=True, timeout=10)
    except Exception:
        pass


def human_mb(n_bytes: float) -> str:
    mb = n_bytes / 1e6
    return f"{mb/1000:.2f} GB" if mb >= 1000 else f"{mb:.1f} MB"


def table(rows: list[list[Any]], headers: list[str]) -> str:
    cols = [headers] + [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cols) for i in range(len(headers))]
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("  ".join("-" * w for w in widths))
    for r in cols[1:]:
        lines.append("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def caller_chain(depth: int = 8) -> list[str]:
    """Names of the ancestor processes (e.g. zsh <- node(claude) <- ...), best effort, no arguments."""
    chain, pid = [], os.getppid()
    for _ in range(depth):
        try:
            out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=2).stdout.strip()
        except Exception:
            break
        if not out:
            break
        ppid, _, comm = out.partition(" ")
        chain.append(os.path.basename(comm.strip()))
        if not ppid.strip().isdigit() or int(ppid) <= 1:
            break
        pid = int(ppid)
    return chain


def audit_invocation(argv: list[str]) -> None:
    """Append who ran which rcx command (no environment values except the agent selectors)."""
    try:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "argv": argv[:12], "cwd": os.getcwd(),
               "callers": caller_chain(),
               "claude_config_dir": os.environ.get("CLAUDE_CONFIG_DIR"), "home": os.environ.get("RCX_CALLER_HOME") or os.environ.get("HOME"),
               "codex": bool(os.environ.get("CODEX_SANDBOX") or os.environ.get("CODEX_HOME")
                             or os.environ.get("CODEX_MANAGED_BY_NPM") or os.environ.get("CODEX_THREAD_ID"))}
        f = paths.STATE / "invocations.jsonl"
        with open(f, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        os.chmod(f, 0o600)
    except Exception:
        pass
