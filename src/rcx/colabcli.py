"""Thin, account-aware wrapper around the official Google Colab CLI binary."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence
from urllib.parse import quote

from rcx import paths
from rcx.platform import host

KEYRING_BACKEND = "rcx_keyring.ProfileKeyring"
PROFILE_ENV = "RCX_COLAB_PROFILE"
NO_AUTH_COMMANDS = {"version", "logout", "help", "skill", "readme", "--help", "-h"}
_SIGNED_IN_CACHE: dict[tuple[str, str], float] = {}
_SIGNED_IN_TTL_S = 60.0
_HTTP_LOCAL = threading.local()
_PROXY_REFRESH_MARGIN = timedelta(minutes=5)


def clear_signed_in_cache(account: str | None = None) -> None:
    if account is None:
        _SIGNED_IN_CACHE.clear()
    else:
        for k in [k for k in _SIGNED_IN_CACHE if k[0] == account]:
            _SIGNED_IN_CACHE.pop(k, None)


def _signed_in_state(account: str) -> tuple[bool, str | None]:
    """Return `(signed_in, transient_error)`.

    Retries transient Keychain failures (e.g. while the Mac is locked or waking)
    and caches positive lookups briefly to avoid spawning /usr/bin/security on
    every poll/upload inside one process. Distinguishes a genuinely absent token
    `(False, None)` from a transient OS/Keychain lock `(False, err_str)`.
    """
    key = (account, str(paths.ROOT))
    if time.monotonic() < _SIGNED_IN_CACHE.get(key, 0.0):
        return True, None
    last_err: str | None = None
    for attempt in range(4):
        try:
            import rcx_keyring

            ok = rcx_keyring.token_present(account)
            if ok:
                _SIGNED_IN_CACHE[key] = time.monotonic() + _SIGNED_IN_TTL_S
            return ok, None
        except Exception as e:
            last_err = str(e) or type(e).__name__
            if attempt < 3:
                time.sleep(min(2 ** attempt, 4))
    return False, last_err


def signed_in(account: str) -> bool:
    """True when `account` has a Colab token in the login Keychain.

    Retries transient Keychain failures (e.g. while the Mac is locked or waking)
    and caches positive lookups briefly to avoid spawning /usr/bin/security on
    every poll/upload inside one process.
    """
    ok, _ = _signed_in_state(account)
    return ok


def _require_signed_in(account: str) -> None:
    if signed_in is not _REAL_SIGNED_IN:
        if signed_in(account):
            return
        raise ColabError(f"account '{account}' is not signed in; run `rcx auth login {account}` "
                         "in your own terminal")
    ok, err = _signed_in_state(account)
    if ok:
        return
    if err:
        raise KeychainUnavailableError(
            f"{host.credential_store} temporarily unavailable for '{account}': {err}"
        )
    raise ColabError(f"account '{account}' is not signed in; run `rcx auth login {account}` "
                     "in your own terminal")


_REAL_SIGNED_IN = signed_in


class ColabError(RuntimeError):
    def __init__(self, message: str, result: subprocess.CompletedProcess | None = None):
        super().__init__(message)
        self.result = result


class KeychainUnavailableError(ColabError):
    """Raised when the OS Keychain is transiently locked or unreachable."""


LEGACY_TOKEN = paths.REAL_HOME / ".config" / "colab-cli" / "token.json"


def legacy_token_present() -> bool:
    """The official CLI falls back to this single, profile-less file if the keyring read fails.
    It would be shared by both accounts, so rcx refuses to run while it exists."""
    return LEGACY_TOKEN.exists()


def colab_env(account: str, base: dict | None = None) -> dict[str, str]:
    if legacy_token_present():
        raise ColabError(f"{LEGACY_TOKEN} exists: the Colab CLI would share it between accounts. "
                         "Move it away (it is a legacy token cache) and sign in with `rcx auth login`.")
    env = dict(base if base is not None else os.environ)
    env["PYTHON_KEYRING_BACKEND"] = KEYRING_BACKEND
    env[PROFILE_ENV] = account
    # The official CLI keeps settings/history in ~/.config/colab-cli and reads ~/.ssh keys:
    # always point it at the real home, even when an agent runs with another $HOME.
    host.pin_home(env, paths.REAL_HOME)
    env["PYTHONUTF8"] = "1"          # the same text encoding on every host (a no-op on macOS and Linux)
    # Never let ambient ADC credentials leak into a profile.
    env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return env


def base_cmd(account: str, config_path: Path | None = None) -> list[str]:
    cfg = config_path or paths.sessions_file(account)
    return [str(paths.COLAB_BIN), "--config", str(cfg)]


def run(account: str, args: Sequence[str], *, timeout: float | None = 300, capture: bool = True,
        check: bool = False, interactive: bool = False,
        env_extra: dict[str, str] | None = None,
        config_path: Path | None = None) -> subprocess.CompletedProcess:
    """Run `colab <args>` for an account. Non-interactive calls get stdin=/dev/null,
    so a missing login fails fast instead of waiting for an auth code."""
    if not interactive and args and args[0] not in NO_AUTH_COMMANDS:
        _require_signed_in(account)
    cmd = base_cmd(account, config_path=config_path) + list(args)
    try:
        res = subprocess.run(
            cmd, env={**colab_env(account), **(env_extra or {})}, text=True, timeout=timeout,
            stdin=None if interactive else subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
    except subprocess.TimeoutExpired as e:
        raise ColabError(f"colab {' '.join(args[:2])} timed out after {timeout}s") from e
    if check and res.returncode != 0:
        raise ColabError(f"colab {' '.join(args[:2])} failed (exit {res.returncode}): "
                         f"{_tail(res.stderr or res.stdout)}", res)
    if args and args[0] == "logout":
        clear_signed_in_cache(account)
    return res


def popen(account: str, args: Sequence[str], *, log_path: Path) -> subprocess.Popen:
    """Start a long-running colab command detached from this process group."""
    with open(log_path, "ab") as log:
        return subprocess.Popen(base_cmd(account) + list(args), env=colab_env(account),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


# -------------------------------------------- fast Contents API & retries ----

def _http():
    sess = getattr(_HTTP_LOCAL, "session", None)
    if sess is None:
        import requests

        sess = requests.Session()
        _HTTP_LOCAL.session = sess
    return sess


def _session_record(account: str, name: str, *, refresh: bool = False) -> dict | None:
    """Return session dict from sessions.json when it points to a real HTTP(S) runtime proxy."""
    from rcx import util

    if refresh:
        try:
            sessions(account)
        except ColabError:
            return None
    data = util.read_session_json(paths.sessions_file(account))
    s = data.get(name)
    if not isinstance(s, dict):
        return None
    url = str(s.get("url") or "")
    token = str(s.get("token") or "")
    if not (url.startswith(("http://", "https://")) and token):
        return None
    exp_raw = s.get("token_expires_at")
    if not refresh and exp_raw:
        try:
            dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt - datetime.now(timezone.utc) <= _PROXY_REFRESH_MARGIN:
                return _session_record(account, name, refresh=True)
        except ValueError:
            pass
    return s


def _contents_req(account: str, session_name: str, method: str, remote_path: str, *,
                  params: dict | None = None, json_data: dict | None = None,
                  timeout: tuple[float, float] = (30.0, 300.0)):
    """Direct Jupyter Contents API request against the runtime proxy (returns None if unavailable)."""
    import requests

    rec = _session_record(account, session_name)
    if rec is None:
        return None
    quoted = quote(remote_path.strip("/"), safe="/")
    refreshed = False
    for attempt in range(3):
        url = f"{rec['url'].rstrip('/')}/api/contents/{quoted}"
        req_params = {"authuser": "0", "colab-runtime-proxy-token": rec["token"], **(params or {})}
        try:
            r = _http().request(
                method, url, params=req_params, json=json_data, timeout=timeout,
                headers={"X-Colab-Client-Agent": "colab-cli"},
            )
        except requests.RequestException:
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            return None
        if r.status_code in (401, 403) and not refreshed:
            refreshed = True
            rec = _session_record(account, session_name, refresh=True)
            if rec is None:
                return None
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(2 ** attempt)
            continue
        return r
    return None


_EXEC_TIMEOUT_RE = re.compile(r"timeout|timed out", re.I)
_EXEC_RETRY_RE = re.compile(r"timeout|timed out|connection|502|503|504|429", re.I)
_EXEC_KILL_GRACE_S = 30.0


def exec_code(account: str, session: str, code: str, *, timeout: float = 180,
              retries: int = 3, restart_on_timeout: bool = False, retry_on_timeout: bool = True) -> str:
    """Run Python code on the runtime via `colab exec`, retrying hung cold-kernel startups.

    `colab exec --timeout N` is an idle limit (fail after N seconds without any kernel output), so the
    caller's full `timeout` is passed through unchanged: code that prints nothing until it finishes gets
    the whole budget. A timed-out `colab exec` does not stop the kernel cell, which keeps running on the
    runtime; callers running code that must not run twice pass `retry_on_timeout=False` so a timeout is
    raised at once instead of re-submitting the code next to the still-running first execution.
    """
    last_err = ""
    idle_s = max(15, int(timeout))
    for attempt in range(max(1, retries)):
        _require_signed_in(account)
        cmd = base_cmd(account) + ["exec", "-s", session, "--timeout", str(idle_s)]
        try:
            # A little grace beyond the CLI's own idle limit lets it fail cleanly (and clear its session
            # state) before the subprocess is killed.
            res = subprocess.run(cmd, input=code, text=True, capture_output=True,
                                 env=colab_env(account), timeout=idle_s + _EXEC_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            last_err = f"`colab exec` did not answer within {idle_s + _EXEC_KILL_GRACE_S:g} s"
            if retry_on_timeout and attempt < retries - 1:
                if restart_on_timeout:
                    try:
                        run(account, ["restart-kernel", "-s", session], timeout=60)
                    except ColabError:
                        pass
                time.sleep(min(2 ** attempt, 5))
                continue
            raise ColabError(last_err) from None
        if res.returncode == 0:
            return res.stdout or ""
        last_err = _tail(res.stderr or res.stdout)
        if attempt < retries - 1 and _EXEC_RETRY_RE.search(last_err) \
                and (retry_on_timeout or not _EXEC_TIMEOUT_RE.search(last_err)):
            time.sleep(min(2 ** attempt, 5))
            continue
        raise ColabError(last_err, res)
    raise ColabError(last_err)


def mkdir_remote(account: str, session: str, remote_dir: str) -> None:
    """Create a directory tree on the runtime without starting a Jupyter kernel when possible.

    Falls back to retried `colab exec` (with kernel restart on cold-start hang) if the
    Contents API is unavailable (e.g. fake test CLI) or rejects directory creation.
    """
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    if parts and _session_record(account, session) is not None:
        ok = True
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            # `/content` always exists on Colab; skip creating the root segment.
            if cur == "content":
                continue
            r = _contents_req(account, session, "PUT", cur, json_data={"type": "directory"}, timeout=(30.0, 60.0))
            if r is None or r.status_code not in (200, 201, 409):
                ok = False
                break
        if ok:
            return
    out = exec_code(account, session, f"import os; os.makedirs({remote_dir!r}, exist_ok=True); print('ok')",
                    timeout=60, retries=3, restart_on_timeout=True)
    if "ok" not in out:
        raise ColabError(f"could not create remote dir {remote_dir}")


def upload_file(account: str, session: str, local_path: str | Path, remote_path: str, *,
                timeout: float = 900, retries: int = 3) -> None:
    """Upload a file to the runtime (fast persistent Contents API when available, else CLI with retries)."""
    lp = Path(local_path)
    if _session_record(account, session) is not None:
        b64 = base64.b64encode(lp.read_bytes()).decode("ascii")
        payload = {
            "name": remote_path.rstrip("/").rsplit("/", 1)[-1],
            "path": remote_path,
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        r = _contents_req(account, session, "PUT", remote_path, json_data=payload,
                          timeout=(30.0, min(timeout, 300.0)))
        if r is not None and r.status_code in (200, 201):
            return
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            run(account, ["upload", "-s", session, str(lp), remote_path], timeout=timeout, check=True)
            return
        except ColabError as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(min(2 ** attempt, 5))
    assert last_err is not None
    raise last_err


def download_file(account: str, session: str, remote_path: str, local_path: str | Path, *,
                  timeout: float = 900, retries: int = 3, quiet_missing: bool = False) -> bool:
    """Download a file from the runtime (fast persistent Contents API when available, else CLI with retries).

    Returns True on success, False if missing and quiet_missing=True, else raises ColabError.
    """
    lp = Path(local_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    if _session_record(account, session) is not None:
        r = _contents_req(account, session, "GET", remote_path, params={"content": "1"},
                          timeout=(30.0, min(timeout, 300.0)))
        if r is not None:
            if r.status_code == 404:
                if quiet_missing:
                    return False
                raise ColabError(f"remote file not found: {remote_path}")
            if r.status_code == 200:
                try:
                    data = r.json()
                except ValueError:
                    data = None
                if isinstance(data, dict) and data.get("type") != "directory":
                    content = data.get("content", "")
                    fmt = data.get("format")
                    if fmt == "base64":
                        raw = base64.b64decode(content)
                    elif fmt == "json":
                        raw = json.dumps(content, indent=2).encode("utf-8")
                    else:
                        raw = str(content).encode("utf-8")
                    tmp = lp.with_name(f".{lp.name}.part")
                    tmp.write_bytes(raw)
                    host.replace(tmp, lp)
                    return True
    last_err = ""
    for attempt in range(max(1, retries)):
        res = run(account, ["download", "-s", session, remote_path, str(lp)], timeout=timeout)
        if res.returncode == 0 and lp.exists():
            return True
        last_err = _tail(res.stderr or res.stdout)
        if re.search(r"not found|404|no such file", last_err, re.I):
            if quiet_missing:
                return False
            raise ColabError(last_err, res)
        if attempt < retries - 1:
            time.sleep(min(2 ** attempt, 5))
    if quiet_missing:
        return False
    raise ColabError(f"download {remote_path} failed: {last_err}")


def _tail(text: str | None, n: int = 6) -> str:
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    return " | ".join(lines[-n:])


# ---------------------------------------------------------------- parsers ----

@dataclass
class Usage:
    balance: float
    rate_hourly: float
    assignments: int


_USAGE_RE = {
    "balance": re.compile(r"Current balance:\s*([-\d.]+)"),
    "rate": re.compile(r"Usage rate:\s*([-\d.]+)"),
    "assign": re.compile(r"Active assignments:\s*(\d+)"),
}


def parse_usage(text: str) -> Usage:
    vals = {k: rx.search(text or "") for k, rx in _USAGE_RE.items()}
    if not all(vals.values()):
        raise ValueError(f"unrecognised `colab usage` output: {text!r}")
    return Usage(float(vals["balance"].group(1)), float(vals["rate"].group(1)),
                 int(vals["assign"].group(1)))


@dataclass
class Assignment:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    status: str | None = None


_SESSION_RE = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s*\|\s*(?P<rest>.*)$")


def parse_sessions(text: str) -> list[Assignment]:
    out = []
    for line in (text or "").splitlines():
        m = _SESSION_RE.match(line.strip())
        if not m:
            continue
        fields = {}
        for part in m.group("rest").split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        out.append(Assignment(m.group("name"), m.group("endpoint"), fields.get("hardware", ""),
                              fields.get("shape", ""), fields.get("variant", ""), fields.get("status")))
    return out


@dataclass
class Identity:
    email: str
    scopes: list[str]
    expires: str


def parse_whoami(text: str) -> Identity:
    email = re.search(r"Email:\s*(\S+)", text or "")
    exp = re.search(r"Expires in:\s*(\S+)", text or "")
    scopes = re.findall(r"^\s*-\s*(\S+)", text or "", re.M)
    if not email or "@" not in email.group(1):
        raise ValueError("could not read the signed-in email from `colab whoami`")
    return Identity(email.group(1).lower(), scopes, exp.group(1) if exp else "?")


def hardware_to_accelerator(hardware: str) -> str:
    """Map `Hardware: ...` labels from `colab sessions` to accelerator ids."""
    from rcx import config

    h = (hardware or "").upper()
    norm = h.replace("-", "").replace(" ", "")
    known = list(dict.fromkeys(["H100", "A100", "L4", "T4", "G4", "V5E1", "V6E1", *config.accelerator_catalog().keys()]))
    for acc in known:
        if acc in norm:
            return acc
    return "CPU" if not h or "CPU" in h or "NONE" in h else h


# ---------------------------------------------------------- high level ----

def usage(account: str) -> Usage:
    res = run(account, ["usage"], timeout=90)
    if res.returncode != 0:
        raise ColabError(f"`colab usage` failed for {account}: {_tail(res.stderr or res.stdout)}", res)
    return parse_usage(res.stdout)


def sessions(account: str) -> list[Assignment]:
    res = run(account, ["sessions"], timeout=90)
    if res.returncode != 0:
        raise ColabError(f"`colab sessions` failed for {account}: {_tail(res.stderr or res.stdout)}", res)
    return parse_sessions(res.stdout)


def whoami(account: str) -> Identity:
    res = run(account, ["whoami"], timeout=60)
    if res.returncode != 0:
        raise ColabError(f"`colab whoami` failed for {account}: {_tail(res.stderr or res.stdout)}", res)
    return parse_whoami(res.stdout)


# ------------------------------------------------- provider details ----

def session_endpoint(account: str, name: str, session_file: Path | None = None) -> str | None:
    """Server endpoint id of a named session, from the account's session file."""
    from rcx import util

    data = util.read_session_json(session_file or paths.sessions_file(account))
    s = data.get(name)
    return s.get("endpoint") if isinstance(s, dict) else None


def endpoint_alive(account: str, endpoint: str) -> bool | None:
    """Is this endpoint in the provider's live assignment list? None = could not ask."""
    try:
        return any(a.endpoint == endpoint for a in sessions(account))
    except ColabError:
        return None


_PUBLIC_RUNTIME_ID_RE = re.compile(r"^(?:runtimes/)?r-[0-9a-f-]+$", re.I)


def _is_public_api_runtime_id(endpoint: str | None) -> bool:
    return bool(endpoint and _PUBLIC_RUNTIME_ID_RE.match(endpoint.strip()))


def _public_runtime_alive(account: str, quota_project: str, runtime_name: str) -> bool | None:
    """Check whether `runtime_name` is still listed by `GET /v1beta/runtimes` (None = could not query)."""
    target = runtime_name if runtime_name.startswith("runtimes/") else f"runtimes/{runtime_name}"
    try:
        pr = public_probe(account, quota_project=quota_project)
    except ColabError:
        return None
    if not pr.get("ok"):
        return None
    rts = pr.get("active_runtimes") or []
    return any(str(rt.get("name") or "") == target for rt in rts)


def release_verified(account: str, name: str, endpoint: str | None, attempts: int = 3,
                     wait_s: float | None = None, *, runtime_name: str | None = None,
                     session_file: Path | None = None) -> dict:
    """Stop a runtime and confirm on the provider side that it is gone.

    `colab stop -s NAME` removes the local record even if the server call fails, so the check
    uses the server endpoint id, and later attempts stop by endpoint. For runtimes created via
    the Colab Public API, also performs `DELETE /v1beta/{runtime_name}` and verifies absence via
    Public API when the endpoint is a `r-...` Public API runtime id.

    CLI, provider and Keychain errors never escape (callers release from `finally` blocks): they are
    retried within `attempts` and, if the runtime cannot be confirmed gone, reported as
    `verified=False` with a `detail` naming the last error.
    """
    wait_s = float(os.environ.get("RCX_RELEASE_WAIT_S", 8.0)) if wait_s is None else wait_s
    log = []
    if endpoint is None:
        # Discover endpoint from provider session list before stopping so release can still be verified.
        try:
            for a in sessions(account):
                if a.name == name:
                    endpoint = a.endpoint
                    break
        except (ColabError, OSError):
            pass
    rname = runtime_name or _lookup_public_runtime_name(account, name, endpoint)
    qproj = public_api_quota_project(account)
    is_pub_id = _is_public_api_runtime_id(endpoint)
    if not rname and is_pub_id and endpoint:
        rname = endpoint if endpoint.startswith("runtimes/") else f"runtimes/{endpoint}"

    def _still_alive() -> bool | None:
        try:
            if is_pub_id and qproj and rname:
                return _public_runtime_alive(account, qproj, rname)
            if endpoint is None:
                return None
            return endpoint_alive(account, endpoint)
        except (ColabError, OSError):
            return None

    target = name
    stop_err: str | None = None
    for i in range(attempts):
        cfg_for_stop = session_file if (i == 0 and session_file is not None) else None
        try:
            res = run(account, ["stop", "-s", target], timeout=300, config_path=cfg_for_stop)
            log.append(f"stop -s {target}: exit {res.returncode}")
            stop_err = None
        except (ColabError, OSError) as e:
            # Keychain locked, CLI timeout or a CLI that cannot start: never escape the caller's cleanup path.
            stop_err = f"`colab stop -s {target}` failed: {str(e)[:200] or type(e).__name__}"
            log.append(stop_err)
        if endpoint is None and not rname:
            if not stop_err:
                return {"verified": None, "log": log, "detail": "endpoint unknown; release not verifiable"}
            if i + 1 >= attempts:
                return {"verified": False, "log": log, "detail": f"{stop_err}; endpoint unknown"}
            time.sleep(wait_s * (i + 1))
            continue
        # If this runtime is tracked via Public API and either has a `r-...` id or Tunnel still lists it,
        # invoke DELETE /v1beta/{runtime_name}?allowMissing=true as belt-and-suspenders.
        alive = None if is_pub_id else _still_alive()
        if alive is False:
            _forget_public_runtime(account, name, endpoint or "", rname or "")
            return {"verified": True, "log": log}
        if qproj and (rname or endpoint):
            try:
                dres = public_delete_runtime(
                    account, quota_project=qproj, runtime_name=rname, session=name, endpoint=endpoint,
                )
                log.append(f"public-api delete: ok={dres.get('ok')} deleted={dres.get('deleted') or dres.get('reason')}")
                alive2 = _still_alive()
                if alive2 is False:
                    _forget_public_runtime(account, name, endpoint or "", rname or "")
                    return {"verified": True, "log": log}
            except ColabError as e:
                log.append(f"public-api delete error: {str(e)[:120]}")
        target = endpoint or name
        time.sleep(wait_s * (i + 1))
    alive = _still_alive()
    if alive is False:
        _forget_public_runtime(account, name, endpoint or "", rname or "")
        return {"verified": True, "log": log}
    detail = "runtime still listed by the provider" if alive else "provider could not be queried"
    if stop_err:
        detail = f"{detail}; last stop error: {stop_err}"
    return {"verified": False, "log": log, "detail": detail}


def _probe_cmd() -> list[str]:
    override = os.environ.get("RCX_CCU_PROBE")  # test harness only
    if override:
        return host.split(override)
    return [str(host.venv_python(paths.VENV)), "-I", "-m", "rcx.ccu_probe"]


def ccu_info(account: str, timeout: float = 90) -> dict:
    """Raw provider record: currentBalance, consumptionRateHourly, assignmentsCount,
    eligibleGpus, ineligibleGpus, eligibleTpus (provider-reported)."""
    _require_signed_in(account)
    try:
        res = subprocess.run(_probe_cmd(), env=colab_env(account), capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise ColabError(f"ccu-info timed out for {account}") from e
    except OSError as e:
        raise ColabError(f"ccu-info could not run: {e}") from e
    if res.returncode != 0:
        raise ColabError(f"ccu-info failed for {account}: {_tail(res.stderr or res.stdout, 3)}")
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as e:
        raise ColabError(f"ccu-info returned no JSON for {account}") from e


def eligibility(account: str, max_age_s: float = 6 * 3600, refresh: bool = True) -> dict | None:
    """Cached provider-reported accelerator eligibility for an account (None if unknown)."""
    from rcx import util

    f = paths.profile_dir(account) / "ccu_info.json"
    cached = None
    try:
        cached = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):
        pass
    if cached and time.time() - cached.get("ts", 0) < max_age_s:
        return cached
    if not refresh:
        return cached
    try:
        info = ccu_info(account)
    except ColabError:
        return cached
    info["ts"] = time.time()
    util.write_json(f, info)
    return info


def accelerator_eligible(info: dict | None, accelerator: str) -> bool | None:
    if not info:
        return None
    acc = accelerator.upper()
    if acc in ("CPU", "NONE"):
        return True
    if acc in {x.upper() for x in info.get("ineligibleGpus", []) + info.get("ineligibleTpus", [])}:
        return False
    return acc in {x.upper() for x in info.get("eligibleGpus", []) + info.get("eligibleTpus", [])}


def _public_api_cmd() -> list[str] | None:
    override = os.environ.get("RCX_PUBLIC_API_HELPER")
    if override:
        return host.split(override)
    if os.environ.get("RCX_COLAB_BIN"):
        return None
    py = host.venv_python(paths.VENV)
    if not py.exists():
        return None
    return [str(py), "-I", "-m", "rcx.public_api"]


def public_api_quota_project(account: str) -> str | None:
    """Return the account's configured GCP quota project when Colab Public API is enabled."""
    from rcx import config

    cap = config.load().get("capacity") or {}
    if not bool(cap.get("use_public_api", True)):
        return None
    if _public_api_cmd() is None:
        return None
    try:
        proj = config.account(account).quota_project.strip()
    except SystemExit:
        return None
    return proj or None


def _run_public_api(account: str, args: Sequence[str], *, timeout: float = 260.0) -> dict:
    _require_signed_in(account)
    cmd = _public_api_cmd()
    if cmd is None:
        raise ColabError("Colab Public API helper is not available in this environment")
    try:
        res = subprocess.run(
            [*cmd, *args], env=colab_env(account), capture_output=True, text=True,
            stdin=subprocess.DEVNULL, timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise ColabError(f"public-api {args[0] if args else ''} timed out after {timeout:g}s") from e
    except OSError as e:
        raise ColabError(f"public-api helper could not run: {e}") from e
    if res.returncode != 0:
        tail = _tail(res.stderr or res.stdout, 4)
        low = tail.lower()
        if any(k in low for k in ("keychain", "keyring", "credential manager", "secitem", "failed to retrieve password", "user interaction is not allowed")):
            raise KeychainUnavailableError(f"{host.credential_store} temporarily unavailable for '{account}': {tail}")
        raise ColabError(f"public-api failed for {account}: {tail}")
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as e:
        raise ColabError(f"public-api returned invalid JSON for {account}: {_tail(res.stdout or res.stderr, 2)}") from e


def _lookup_public_runtime_name(account: str, session: str | None, endpoint: str | None) -> str | None:
    from rcx import util

    p = paths.profile_dir(account) / "public_runtimes.json"
    if not p.exists():
        return None
    data = util.read_session_json(p)
    for key in (session, endpoint):
        if key and isinstance(data.get(key), dict) and data[key].get("runtime_name"):
            return str(data[key]["runtime_name"])
    for rec in data.values():
        if not isinstance(rec, dict) or not rec.get("runtime_name"):
            continue
        if (session and rec.get("session") == session) or (endpoint and rec.get("endpoint") == endpoint):
            return str(rec["runtime_name"])
    return None


def _forget_public_runtime(account: str, *keys: str) -> None:
    from rcx import util

    p = paths.profile_dir(account) / "public_runtimes.json"
    if not p.exists():
        return
    key_set = {k for k in keys if k}
    if not key_set:
        return
    with util.file_lock(p.with_name(f"{p.name}.lock")):
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        changed = False
        for k in list(data.keys()):
            rec = data.get(k)
            if k in key_set or (
                isinstance(rec, dict)
                and (rec.get("endpoint") in key_set or rec.get("session") in key_set or rec.get("runtime_name") in key_set)
            ):
                data.pop(k, None)
                changed = True
        if changed:
            try:
                util.write_json(p, data, mode=0o600)
            except OSError:
                pass


def pending_public_ops_dir():
    """CreateRuntime operations whose outcome the engine never saw (see `public_create_runtime`)."""
    return paths.STATE / "public_ops_pending"


def public_create_runtime(
    account: str,
    session_name: str,
    accelerator: str,
    *,
    quota_project: str,
    high_mem: bool = False,
    wait_seconds: float = 200.0,
) -> dict:
    """Create a Colab runtime via the official Public REST API (`colaboratory.googleapis.com`).

    A pending-operation record is written before the call and removed by the helper once the operation
    has either failed or been handed back here. If it survives (deadline, network error, helper killed),
    `reaper.reconcile_pending_public_ops` resolves the operation later and deletes a runtime nobody adopted.
    """
    import uuid

    from rcx import util

    cfg = paths.sessions_file(account)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    req_id = str(uuid.uuid4())
    pdir = pending_public_ops_dir()
    pdir.mkdir(parents=True, exist_ok=True)
    pending = pdir / f"{req_id}.json"
    util.write_json(pending, {"account": account, "project": quota_project, "session": session_name,
                              "accelerator": accelerator, "request_id": req_id, "created": time.time()}, mode=0o600)
    args = [
        "create", "--project", quota_project, "--config", str(cfg),
        "--session", session_name, "--accelerator", accelerator,
        "--wait-seconds", f"{max(30.0, float(wait_seconds)):g}",
        "--request-id", req_id, "--pending-file", str(pending),
    ]
    if high_mem:
        args.append("--high-mem")
    res = _run_public_api(account, args, timeout=max(90.0, float(wait_seconds) + 60.0))
    if res.get("ok"):
        pending.unlink(missing_ok=True)
    return res


def public_operation(account: str, *, quota_project: str, name: str) -> dict:
    """Poll a CreateRuntime long-running operation (`done`, `failed`, `runtime_name`, `endpoint`)."""
    return _run_public_api(account, ["operation", "--project", quota_project, "--name", name], timeout=60.0)


def public_delete_runtime(
    account: str,
    *,
    quota_project: str,
    runtime_name: str | None = None,
    session: str | None = None,
    endpoint: str | None = None,
) -> dict:
    """Delete a runtime via `DELETE /v1beta/{runtime_name}?allowMissing=true`."""
    args = ["delete", "--project", quota_project, "--config", str(paths.sessions_file(account))]
    if runtime_name:
        args += ["--runtime-name", runtime_name]
    if session:
        args += ["--session", session]
    if endpoint:
        args += ["--endpoint", endpoint]
    return _run_public_api(account, args, timeout=60.0)


def public_probe(account: str, *, quota_project: str) -> dict:
    """Non-allocating probe of Colab Public API subscription, eligible specs, and active runtimes."""
    return _run_public_api(account, ["probe", "--project", quota_project], timeout=45.0)


def public_enable_service(account: str, *, quota_project: str) -> dict:
    """Enable `colaboratory.googleapis.com` on `quota_project` (free; no billing required) and probe."""
    return _run_public_api(account, ["enable", "--project", quota_project], timeout=120.0)


def _adopt_cmd() -> list[str] | None:
    override = os.environ.get("RCX_ADOPT_HELPER")
    if override:
        return host.split(override)
    # Test suites override RCX_COLAB_BIN with fake_colab.py; fall back to local sessions.json adoption there.
    if os.environ.get("RCX_COLAB_BIN"):
        return None
    py = host.venv_python(paths.VENV)
    if not py.exists():
        return None
    return [str(py), "-I", "-m", "rcx.adopt_session"]


def unmanaged_assignments(
    account: str,
    *,
    accelerator: str | None = None,
    high_mem: bool = False,
    exclude_endpoints: set[str] | None = None,
) -> list[Assignment]:
    """Return live server-side assignments not registered in local sessions.json (name == '?')."""
    want = accelerator.upper() if accelerator else None
    if want == "NONE":
        want = "CPU"
    excl = exclude_endpoints or set()
    out: list[Assignment] = []
    for a in sessions(account):
        if a.name != "?" or a.endpoint in excl:
            continue
        acc = hardware_to_accelerator(a.hardware)
        if want and acc != want:
            continue
        if high_mem and acc in ("CPU", "T4", "A100") and "HIGH" not in (a.shape or "").upper():
            continue
        out.append(a)
    return out


def adopt_assignment(
    account: str,
    session_name: str,
    *,
    endpoint: str | None = None,
    accelerator: str | None = None,
    high_mem: bool = False,
    exclude_endpoints: set[str] | None = None,
    timeout: float = 60.0,
) -> dict:
    """Adopt a live server-side assignment into this account's sessions.json under `session_name`.

    Uses the private venv helper (official `colab_cli` client + `StateStore`) on real installations
    so runtime proxy tokens never appear on stdout or in logs. Falls back to `colab sessions` +
    local `sessions.json` when running against the fake test CLI.
    """
    _require_signed_in(account)
    cfg = paths.sessions_file(account)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cmd = _adopt_cmd()
    if cmd is not None:
        full_cmd = [*cmd, "--config", str(cfg), "--session", session_name]
        if endpoint:
            full_cmd += ["--endpoint", endpoint]
        if accelerator:
            full_cmd += ["--accelerator", accelerator]
        if high_mem:
            full_cmd.append("--high-mem")
        for ep in sorted(exclude_endpoints or ()):
            full_cmd += ["--exclude-endpoint", ep]
        try:
            res = subprocess.run(
                full_cmd, env=colab_env(account), capture_output=True, text=True,
                stdin=subprocess.DEVNULL, timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise ColabError(f"adopt-session timed out for {account}") from e
        except OSError as e:
            raise ColabError(f"adopt-session could not run: {e}") from e
        if res.returncode != 0:
            raise ColabError(f"adopt-session failed for {account}: {_tail(res.stderr or res.stdout, 3)}")
        try:
            return json.loads(res.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as e:
            raise ColabError(f"adopt-session returned invalid JSON for {account}") from e

    # Fallback path (test harness with fake_colab.py): match via `colab sessions` and update sessions.json.
    excl = set(exclude_endpoints or ())
    want = accelerator.upper() if accelerator else None
    if want == "NONE":
        want = "CPU"
    try:
        local = json.loads(cfg.read_text() or "{}") if cfg.exists() else {}
    except (OSError, json.JSONDecodeError):
        local = {}
    stored_eps = {v.get("endpoint") for v in local.values() if isinstance(v, dict) and v.get("endpoint")}
    chosen: Assignment | None = None
    for a in sessions(account):
        acc = hardware_to_accelerator(a.hardware)
        if endpoint:
            if a.endpoint != endpoint:
                continue
            if a.endpoint in excl:
                return {"adopted": False, "reason": f"endpoint {endpoint} is excluded"}
            if want and acc != want:
                return {"adopted": False, "reason": f"endpoint {endpoint} is {acc}, expected {want}"}
            chosen = a
            break
        if a.endpoint in excl or a.endpoint in stored_eps or a.name != "?":
            continue
        if want and acc != want:
            continue
        if high_mem and acc in ("CPU", "T4", "A100") and "HIGH" not in (a.shape or "").upper():
            continue
        chosen = a
        break
    if chosen is None:
        return {"adopted": False, "reason": "no matching unmanaged server assignment found"}
    acc_val = hardware_to_accelerator(chosen.hardware)
    local[session_name] = {
        "name": session_name,
        "token": "adopted",
        "url": "adopted",
        "endpoint": chosen.endpoint,
        "variant": chosen.variant or ("GPU" if acc_val != "CPU" else "DEFAULT"),
        "accelerator": "NONE" if acc_val == "CPU" else acc_val,
        "machine_shape": "HIGH_RAM" if "HIGH" in (chosen.shape or "").upper() else "STANDARD",
    }
    from rcx import util

    util.write_text(cfg, json.dumps(local, indent=2))
    return {
        "adopted": True,
        "endpoint": chosen.endpoint,
        "accelerator": acc_val,
        "variant": local[session_name]["variant"],
        "machine_shape": local[session_name]["machine_shape"],
    }
