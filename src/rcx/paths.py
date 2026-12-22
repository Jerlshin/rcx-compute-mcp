"""Filesystem layout. Everything lives under one root (default ~/.research-compute)."""

from __future__ import annotations

import os
from pathlib import Path

from rcx.platform import host

# The real home directory of this OS user. Agents may run with a different
# $HOME (e.g. a second-account agent wrapper with HOME=~/.agent2), so never derive shared paths from $HOME.
REAL_HOME = host.real_home()


def pin_real_home() -> None:
    """Run rcx's own process with the real $HOME.

    The macOS Security framework finds the login keychain through $HOME, so with an agent's
    HOME (e.g. ~/.agent2, which has no Library/Keychains) every in-process Keychain call
    (approval HMAC key, token checks) would fail. The caller's HOME is kept in
    RCX_CALLER_HOME and given back to local jobs (jobs.run_local).

    On Windows only USERPROFILE is what programs read; $HOME is set as well for the tools that honour it."""
    home = os.environ.get("HOME")
    if home != str(REAL_HOME):
        if home and "RCX_CALLER_HOME" not in os.environ:
            os.environ["RCX_CALLER_HOME"] = home
        host.pin_home(os.environ, REAL_HOME)


# src/rcx/paths.py -> install root (~/.research-compute)
ROOT = Path(os.environ.get("RCX_HOME") or Path(__file__).resolve().parents[2]).expanduser()

CONFIG = ROOT / "config.toml"
STATE = ROOT / "state"
LEDGER = STATE / "ledger.sqlite"
PROFILES = STATE / "profiles"
GRANTS = STATE / "grants.json"
REPOS = STATE / "repos.json"
LOGS = STATE / "logs"
RUNS = Path(os.environ.get("RCX_RUNS", str(ROOT / "runs"))).expanduser()

VENV = ROOT / "venv"
COLAB_BIN = Path(os.environ.get("RCX_COLAB_BIN", str(host.venv_script(VENV, "colab"))))
RCX_BIN = host.launcher(ROOT, "rcx")          # what a person or an agent configuration starts
GUARD_BIN = host.launcher(ROOT, "colab")
RCX_CMD = host.self_command(ROOT, VENV)       # argv for rcx starting itself (never through a shell)
GUARD_CMD = host.self_command(ROOT, VENV, "colab")
REMOTE_SRC = Path(__file__).resolve().parent / "remote"
SKILLS = ROOT / "skills"
# Filesystem root on the Colab VM (overridable only for the test harness).
VM_CONTENT = os.environ.get("RCX_VM_CONTENT", "/content")
VM_DRIVE = f"{VM_CONTENT}/drive"


def ensure_dirs() -> None:
    for d in (STATE, PROFILES, LOGS, RUNS):
        d.mkdir(parents=True, exist_ok=True)
    for d in (STATE, PROFILES, RUNS):  # runs/ holds logs, outputs and consent URLs: owner only
        host.restrict(d)


def profile_dir(account: str) -> Path:
    d = PROFILES / account
    d.mkdir(parents=True, exist_ok=True)
    host.restrict(d)
    return d


def sessions_file(account: str) -> Path:
    return profile_dir(account) / "sessions.json"


def expand(p: str) -> Path:
    """Expand ~ against the REAL home, not $HOME."""
    if p == "~" or p.startswith(("~/", "~\\")):
        return REAL_HOME / p[2:]
    return Path(p)
