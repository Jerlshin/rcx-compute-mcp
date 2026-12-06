"""Thin, account-aware wrapper around the official Google Colab CLI binary."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rcx import paths

KEYRING_BACKEND = "rcx_keyring.ProfileKeyring"
PROFILE_ENV = "RCX_COLAB_PROFILE"
NO_AUTH_COMMANDS = {"version", "logout", "help", "skill", "readme", "--help", "-h"}


def signed_in(account: str) -> bool:
    try:
        import rcx_keyring

        return rcx_keyring.token_present(account)
    except Exception:
        return False


class ColabError(RuntimeError):
    def __init__(self, message: str, result: subprocess.CompletedProcess | None = None):
        super().__init__(message)
        self.result = result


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
    env["HOME"] = str(paths.REAL_HOME)
    # Never let ambient ADC credentials leak into a profile.
    env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return env


def base_cmd(account: str, config_path: Path | None = None) -> list[str]:
    cfg = config_path or paths.sessions_file(account)
    return [str(paths.COLAB_BIN), "--config", str(cfg)]


def run(account: str, args: Sequence[str], *, timeout: float | None = 300, capture: bool = True,
        check: bool = False, interactive: bool = False,
        env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run `colab <args>` for an account. Non-interactive calls get stdin=/dev/null,
    so a missing login fails fast instead of waiting for an auth code."""
    if not interactive and args and args[0] not in NO_AUTH_COMMANDS and not signed_in(account):
        raise ColabError(f"account '{account}' is not signed in; run `rcx auth login {account}` "
                         "in your own terminal")
    cmd = base_cmd(account) + list(args)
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
    return res


def popen(account: str, args: Sequence[str], *, log_path: Path) -> subprocess.Popen:
    """Start a long-running colab command detached from this process group."""
    log = open(log_path, "ab")
    return subprocess.Popen(base_cmd(account) + list(args), env=colab_env(account),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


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
    h = (hardware or "").upper()
    for acc in ("H100", "A100", "L4", "T4", "G4", "V5E1", "V6E1"):
        if acc in h.replace("-", "").replace(" ", ""):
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
    try:
        data = json.loads((session_file or paths.sessions_file(account)).read_text() or "{}")
    except (OSError, json.JSONDecodeError):
        return None
    s = data.get(name)
    return s.get("endpoint") if isinstance(s, dict) else None


def endpoint_alive(account: str, endpoint: str) -> bool | None:
    """Is this endpoint in the provider's live assignment list? None = could not ask."""
    try:
        return any(a.endpoint == endpoint for a in sessions(account))
    except ColabError:
        return None


def release_verified(account: str, name: str, endpoint: str | None, attempts: int = 3,
                     wait_s: float | None = None) -> dict:
    """Stop a runtime and confirm on the provider side that it is gone.

    `colab stop -s NAME` removes the local record even if the server call fails, so the check
    uses the server endpoint id, and later attempts stop by endpoint.
    """
    wait_s = float(os.environ.get("RCX_RELEASE_WAIT_S", 8.0)) if wait_s is None else wait_s
    log = []
    target = name
    for i in range(attempts):
        res = run(account, ["stop", "-s", target], timeout=300)
        log.append(f"stop -s {target}: exit {res.returncode}")
        if endpoint is None:
            return {"verified": None, "log": log, "detail": "endpoint unknown; release not verifiable"}
        alive = endpoint_alive(account, endpoint)
        if alive is False:
            return {"verified": True, "log": log}
        target = endpoint
        time.sleep(wait_s * (i + 1))
    alive = endpoint_alive(account, endpoint)
    return {"verified": alive is False, "log": log,
            "detail": "runtime still listed by the provider" if alive else "provider could not be queried"}


def _probe_cmd() -> list[str]:
    override = os.environ.get("RCX_CCU_PROBE")  # test harness only
    if override:
        return shlex.split(override)
    return [str(paths.VENV / "bin" / "python"), "-I", "-m", "rcx.ccu_probe"]


def ccu_info(account: str, timeout: float = 90) -> dict:
    """Raw provider record: currentBalance, consumptionRateHourly, assignmentsCount,
    eligibleGpus, ineligibleGpus, eligibleTpus (provider-reported)."""
    if not signed_in(account):
        raise ColabError(f"account '{account}' is not signed in")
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
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, f)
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
