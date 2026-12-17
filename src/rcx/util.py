"""Small shared helpers: atomic files, locks, secret redaction, logging, notifications, formatting."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rcx import paths

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
     "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{16,}"), r"\1[REDACTED]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._-]{15,}"), "[REDACTED_ACCESS_TOKEN]"),
    (re.compile(r"\b1//0[A-Za-z0-9._-]{15,}"), "[REDACTED_REFRESH_TOKEN]"),
    (re.compile(r"\bGOCSPX-[A-Za-z0-9_-]{8,}"), "[REDACTED_CLIENT_SECRET]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r'(?i)("?(?:access_token|refresh_token|client_secret|id_token)"?\s*[:=]\s*"?)[^"\s,&}]{8,}("?)'),
     r"\1[REDACTED]\2"),
    (re.compile(r"(?i)(colab-runtime-proxy-token=)[^&\s\"']+"), r"\1[REDACTED]"),
)

_SENSITIVE_DICT_KEYS = frozenset({
    "access_token", "refresh_token", "client_secret", "id_token", "oauth_token",
    "private_key", "secret_key", "api_key", "password", "proxy_token",
})


def redact_secrets(text: str, extra_secrets: tuple[str, ...] | list[str] = ()) -> str:
    """Mask OAuth tokens, client secrets, API keys, and private keys before logging or emitting."""
    if not text:
        return text
    out = str(text)
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    for rx, repl in _SECRET_PATTERNS:
        out = rx.sub(repl, out)
    return out


def redact_obj(obj: Any, extra_secrets: tuple[str, ...] | list[str] = ()) -> Any:
    """Recursively redact secrets from dicts/lists/strings for structured JSON output and ledger events."""
    if isinstance(obj, str):
        return redact_secrets(obj, extra_secrets)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _SENSITIVE_DICT_KEYS and v not in (None, "", False, True):
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_obj(v, extra_secrets)
        return out
    if isinstance(obj, list):
        return [redact_obj(x, extra_secrets) for x in obj]
    if isinstance(obj, tuple):
        return [redact_obj(x, extra_secrets) for x in obj]
    return obj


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


def write_text_atomic(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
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


def read_session_json(path: Path) -> dict[str, Any]:
    """Read a Colab CLI sessions JSON file safely while coordinating with `StateStore`'s lock.

    `google-colab-cli`'s `StateStore._write_data()` truncates and rewrites `sessions.json`
    in place while holding `<path>.lock`. Acquiring a shared `LOCK_SH` on `<path>.lock` (with
    brief retries for unlocked external writers) guarantees readers never observe a half-written
    or empty session file.
    """
    if not path.exists():
        return {}
    lock_path = Path(f"{path}.lock")
    for attempt in range(4):
        try:
            if lock_path.parent.exists():
                with open(lock_path, "a") as lf:
                    fcntl.flock(lf, fcntl.LOCK_SH)
                    try:
                        raw = path.read_text()
                    finally:
                        fcntl.flock(lf, fcntl.LOCK_UN)
            else:
                raw = path.read_text()
            if not raw or raw.isspace():
                return {}
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            if attempt < 3:
                time.sleep(0.02 * (2 ** attempt))
    return {}


def log(message: str, *, level: str = "info", component: str = "rcx") -> None:
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log_file = paths.LOGS / "rcx.log"
    try:
        if log_file.exists() and log_file.stat().st_size > 5 * 1024 * 1024:
            os.replace(log_file, log_file.with_suffix(".log.1"))
    except OSError:
        pass
    safe = redact_secrets(message)
    line = f"{datetime.now().isoformat(timespec='seconds')} {level.upper():5} [{component}:{os.getpid()}] {safe}\n"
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


@contextlib.contextmanager
def try_file_lock(path: Path) -> Iterator[bool]:
    """Non-blocking exclusive advisory lock; yields True if acquired, False otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lf:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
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
        subprocess.run(["/usr/bin/osascript", "-e", script, title, redact_secrets(message)[:240]],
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
        safe_argv = [redact_secrets(a) for a in argv[:16]]
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "argv": safe_argv, "cwd": os.getcwd(),
               "callers": caller_chain(),
               "claude_config_dir": os.environ.get("CLAUDE_CONFIG_DIR"),
               "home": os.environ.get("RCX_CALLER_HOME") or os.environ.get("HOME"),
               "codex": bool(os.environ.get("CODEX_SANDBOX") or os.environ.get("CODEX_HOME")
                             or os.environ.get("CODEX_MANAGED_BY_NPM") or os.environ.get("CODEX_THREAD_ID"))}
        f = paths.STATE / "invocations.jsonl"
        with open(f, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        os.chmod(f, 0o600)
    except Exception:
        pass
