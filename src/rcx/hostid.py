"""Which machine is this? The ledger, sessions, locks and engines of an rcx installation belong to ONE machine.

Google Drive storage may be shared by several machines (a Mac and a Windows PC, say); the state directory never is.
A random id is written once per state directory together with a hash of the OS installation id. When the state
directory turns up on another machine (copied, or synchronised by a cloud drive), rcx refuses to stop runtimes or
start engines from it, because the machine that wrote it may still be running them.
"""

from __future__ import annotations

import hashlib
import time
import uuid

from rcx import paths, util
from rcx.platform import host


def _file():
    return paths.STATE / "host.json"


def _machine() -> str | None:
    mid = host.machine_id()
    return hashlib.sha256(f"rcx-host|{mid}".encode()).hexdigest()[:16] if mid else None


def record() -> dict:
    """This installation's identity, created on first use. `legacy`: the state is older than host ids."""
    rec = util.read_json(_file(), None)
    if not rec:
        with util.file_lock(paths.STATE / "host.lock"):
            rec = util.read_json(_file(), None)
            if not rec:
                rec = {"id": uuid.uuid4().hex, "machine": _machine(), "os": host.name, "created": time.time(),
                       "legacy": paths.LEDGER.exists()}
                util.write_json(_file(), rec)
    return rec


def host_id() -> str:
    return record()["id"]


def foreign_state() -> str | None:
    """Why this state directory must not manage runtimes here, or None when it belongs to this machine."""
    rec, mine = record(), _machine()
    if rec.get("machine") and mine and rec["machine"] != mine:
        return (f"{paths.STATE} was created on another machine. Its runtimes and engines may still be managed there, "
                "so nothing is stopped or restarted from here. Install rcx separately on each machine; if you moved "
                "the installation to this machine for good, run `rcx host claim`")
    return None


def claim() -> dict:
    """The user states that this machine is now the owner of the state directory."""
    rec = record() | {"machine": _machine(), "os": host.name, "claimed": time.time()}
    if foreign_state():
        rec["id"] = uuid.uuid4().hex
    util.write_json(_file(), rec)
    return rec
