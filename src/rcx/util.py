"""Small shared helpers: atomic files, locks, secret redaction, logging, notifications, formatting."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rcx import paths
from rcx.platform import host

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
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        host.set_mode(tmp, mode)
        host.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        host.set_mode(tmp, mode)
        host.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_text(path: Path, text: str) -> None:
    """UTF-8 with \\n on every host: most of these files are read by a Linux runtime or compared by hash."""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def extract_tar(tf: Any, dest: Path) -> None:
    """Extract an archive made on a Linux runtime. Names this host cannot store (Windows: `:`, `aux`, ...) are
    escaped by `host.local_name`; absolute paths, `..` and links out of `dest` are refused."""
    dest.mkdir(parents=True, exist_ok=True)
    for m in tf:
        if m.name.startswith("/") or ".." in Path(m.name).parts:
            raise RuntimeError(f"unsafe archive path {m.name}")
        tf.extract(m.replace(name=host.local_name(m.name), deep=False), host.long_path(dest), filter="data")


def write_private(path: Path, data: str | bytes) -> None:
    """Create or truncate an owner-only file; the content is written only after access is restricted."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        host.restrict(path)
        f.write(data.encode("utf-8") if isinstance(data, str) else data)


def read_json(path: Path, default: Any = None) -> Any:
    for attempt in range(6):
        try:
            return json.loads(host.read_bytes(path).decode("utf-8"))
        except FileNotFoundError:
            return default
        except json.JSONDecodeError:
            return default
        except PermissionError:         # Windows: the file is being replaced at this very moment
            if attempt == 5 or os.name != "nt" or path.is_dir():
                raise
            time.sleep(0.02 * 2 ** attempt)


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
                    host.lock(lf, shared=True)
                    try:
                        raw = path.read_text(encoding="utf-8")
                    finally:
                        host.unlock(lf)
            else:
                raw = path.read_text(encoding="utf-8")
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
            host.replace(log_file, log_file.with_suffix(".log.1"))
    except OSError:
        pass
    safe = redact_secrets(message)
    line = f"{datetime.now().isoformat(timespec='seconds')} {level.upper():5} [{component}:{os.getpid()}] {safe}\n"
    with open(log_file, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Exclusive advisory lock across processes (released on exit or crash)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lf:
        host.lock(lf)
        try:
            yield
        finally:
            host.unlock(lf)


@contextlib.contextmanager
def try_file_lock(path: Path) -> Iterator[bool]:
    """Non-blocking exclusive advisory lock; yields True if acquired, False otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lf:
        if not host.lock(lf, blocking=False):
            yield False
            return
        try:
            yield True
        finally:
            host.unlock(lf)


def provision_lock(account: str):
    """Serialises "check budget -> allocate runtime" per account (engine and raw-CLI guard)."""
    return file_lock(paths.profile_dir(account) / "provision.lock")


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def gui_available() -> bool:
    """True when this session can show an approval dialog (not over plain SSH)."""
    return host.gui_available()


def notify(title: str, message: str) -> None:
    """Best-effort desktop notification; never raises."""
    if not gui_available():
        return
    try:
        host.notify(title, redact_secrets(message)[:240])
    except Exception:
        pass


def walk(root: Path):
    """os.walk that lists links to folders but never enters them, Windows junctions included (os.walk and rglob do)."""
    for dp, dirs, files in os.walk(root):
        yield dp, list(dirs), files
        dirs[:] = [d for d in dirs if not os.path.isjunction(os.path.join(dp, d))]


def require_space(dest: Path, need: float, what: str, *, margin: float = 1e9) -> None:
    """Refuse before the first byte when the volume that holds `dest` cannot take `need` bytes (plus 1 GB)."""
    if need < 50e6:
        return
    free = host.disk_free(Path(dest))
    if free < need + margin:
        raise SystemExit(f"rcx: {what} needs {human_mb(need)} but the volume of {dest} has {human_mb(free)} free "
                         f"({human_mb(margin)} is kept in reserve)")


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
    return host.ancestors(depth)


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
        with open(f, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        host.restrict(f)
    except Exception:
        pass
