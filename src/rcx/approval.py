"""Security & policy enforcement: human approval, signed grants, repo authorisation.

Anything that provisions a Colab runtime (and therefore burns compute units)
needs one of:
  1. a matching, unexpired, HMAC-signed grant created earlier by the human
     (`rcx approve ...`): a bounded, pre-approved batch;
  2. a human click on a native macOS dialog (preferred: an agent's shell tool
     can't answer it through stdin);
  3. a typed confirmation on a real terminal when no GUI is available and the
     process is not running under a coding agent.
Otherwise the request is denied. There is deliberately no environment variable
or flag that approves automatically.

Grants and repo authorisations are signed with a key held in the macOS login
keychain, so hand-editing state/grants.json or state/repos.json invalidates them.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from rcx import config, ledger, paths, util

KEY_SERVICE = "research-compute/approval-key"
AGENT_ENV_MARKERS = (
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "AI_AGENT", "CODEX_THREAD_ID", "CODEX_TOOL_CALL_ID",
    "CODEX_SANDBOX", "CODEX_NON_INTERACTIVE", "ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_LS_ADDRESS",
    "JETSKI_TRAJECTORY", "GEMINI_CLI", "CURSOR_AGENT", "OPENCODE",
)


class NotApproved(SystemExit):
    def __init__(self, message: str):
        super().__init__(f"rcx: NOT APPROVED - {message}")
        self.code = 77


@dataclass
class Request:
    action: str                       # run-job | raw-colab | grant | repo-authorize | override
    account: str
    summary: str
    accelerator: str = "CPU"
    est_cu: float = 0.0
    max_hours: float | None = None
    repo: str | None = None
    jobs: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------ signing ----

_KEY_CACHE: bytes | None = None


def _hmac_key() -> bytes:
    global _KEY_CACHE
    if _KEY_CACHE is None:
        from keyring.backends import macOS

        kr = macOS.Keyring()
        val = kr.get_password(KEY_SERVICE, "hmac")
        if not val:
            val = secrets.token_hex(32)
            kr.set_password(KEY_SERVICE, "hmac", val)
        _KEY_CACHE = bytes.fromhex(val)
    return _KEY_CACHE


def sign(record: dict) -> str:
    body = json.dumps({k: v for k, v in record.items() if k != "sig"}, sort_keys=True, default=str)
    return hmac.new(_hmac_key(), body.encode(), hashlib.sha256).hexdigest()


def verify_sig(record: dict) -> bool:
    return hmac.compare_digest(record.get("sig", ""), sign(record))


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


# ------------------------------------------------------------- humans ----

def agent_context() -> str | None:
    for k in AGENT_ENV_MARKERS:
        if os.environ.get(k):
            return k
    return None


def _dialog(req: Request, timeout: int) -> tuple[bool, str]:
    text = (f"research-compute approval ({req.action})\n\n{req.summary}\n\n"
            f"Requested by: {agent_context() or 'terminal'}  (pid {os.getppid()})")
    script = ("on run argv\n"
              " set r to display dialog (item 1 of argv) with title \"research-compute\" "
              "buttons {\"Deny\", \"Approve\"} default button \"Deny\" cancel button \"Deny\" "
              f"with icon caution giving up after {int(timeout)}\n"
              " if gave up of r then return \"timeout\"\n"
              " return button returned of r\nend run")
    try:
        res = subprocess.run(["/usr/bin/osascript", "-e", script, text[:1800]],
                             capture_output=True, text=True, timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        return False, "dialog timed out"
    out = (res.stdout or "").strip()
    if res.returncode == 0 and out == "Approve":
        return True, "dialog"
    return False, "denied in dialog" if out != "timeout" else "dialog timed out"


def _tty(req: Request) -> tuple[bool, str]:
    util.eprint("\n" + "=" * 72 + f"\nAPPROVAL REQUIRED ({req.action})\n" + "=" * 72)
    util.eprint(req.summary)
    util.eprint("-" * 72)
    try:
        ans = input("Type 'approve' to continue, anything else to cancel: ").strip().lower()
    except EOFError:
        return False, "no answer"
    return (ans == "approve"), ("tty" if ans == "approve" else "declined at terminal")


def auto_mode() -> bool:
    """[approval] mode = "auto": nobody is asked; the budget limits are the only gate."""
    return str(config.load()["approval"].get("mode", "auto")).lower() == "auto"


def human(req: Request) -> dict:
    """Ask a human (mode "ask"), or approve automatically (mode "auto"). Raises NotApproved when denied."""
    if auto_mode():
        ledger.event("approval", f"{req.action} APPROVED automatically ([approval] mode = auto)",
                     account=req.account, data=asdict(req))
        return {"method": "auto", "ts": time.time()}
    timeout = int(config.load()["approval"].get("dialog_timeout_s", 300))
    agent = agent_context()
    # Setting up autonomy (grants, repository authorisation) always needs the human's own click.
    if agent and req.action not in ("grant", "repo-authorize") \
            and not (config.load().get("autonomy") or {}).get("agent_dialogs", False):
        how = (f"no grant covers this request from an agent ({agent}); not asking, so the agent never waits on "
               "a dialog. Extend autonomy with `rcx approve ...` in your own terminal")
        util.notify("rcx: agent request outside its grant", req.summary.splitlines()[0][:150])
        ledger.event("approval", f"{req.action} DENIED via {how}", account=req.account, data=asdict(req),
                     level="warn")
        raise NotApproved(how)
    if util.gui_available():
        util.eprint(f"rcx: waiting up to {timeout}s for approval in a macOS dialog...")
        ok, how = _dialog(req, timeout)
    elif util.is_interactive() and not agent_context():
        ok, how = _tty(req)
    else:
        ok, how = False, ("no GUI for a dialog and this is not a human terminal; create a grant "
                          "with `rcx approve ...` in your own terminal")
    ledger.event("approval", f"{req.action} {'APPROVED' if ok else 'DENIED'} via {how}",
                 account=req.account, data=asdict(req), level="info" if ok else "warn")
    if not ok:
        raise NotApproved(how)
    return {"method": how, "ts": time.time()}


# ------------------------------------------------------------- grants ----

def _load_grants() -> list[dict]:
    return util.read_json(paths.GRANTS, default=[]) or []


def create_grant(*, accounts: list[str], accelerators: list[str], max_jobs: int, max_cu: float,
                 max_hours_per_job: float, hours_valid: float, repos: list[str] | None,
                 note: str = "") -> dict:
    grant = {
        "id": util.new_id("g-"), "created": time.time(), "expires": time.time() + hours_valid * 3600,
        "accounts": sorted(set(accounts)), "accelerators": sorted({a.upper() for a in accelerators}),
        "max_jobs": int(max_jobs), "max_cu": float(max_cu), "max_hours_per_job": float(max_hours_per_job),
        "repos": [str(Path(r).expanduser().resolve()) for r in repos] if repos else None,
        "used_jobs": 0, "used_cu": 0.0, "revoked": False, "note": note,
    }
    summary = (f"Create a PRE-APPROVED BATCH (grant {grant['id']}):\n"
               f"  accounts: {', '.join(grant['accounts'])}\n"
               f"  accelerators: {', '.join(grant['accelerators'])}\n"
               f"  up to {max_jobs} job(s), {max_cu:g} CU total (estimated), "
               f"{max_hours_per_job:g} h per job\n"
               f"  repos: {', '.join(grant['repos']) if grant['repos'] else 'any authorised repo'}\n"
               f"  valid for {hours_valid:g} h\n"
               "Agents can start matching jobs without asking again until it is used up or expires.")
    human(Request("grant", ",".join(accounts), summary, est_cu=max_cu, jobs=max_jobs))
    grant["sig"] = sign(grant)
    with _locked(paths.GRANTS):
        grants = _load_grants()
        grants.append(grant)
        util.write_json(paths.GRANTS, grants)
    ledger.event("grant", f"created {grant['id']}", data=grant)
    return grant


def list_grants() -> list[dict]:
    out = []
    for g in _load_grants():
        g = dict(g)
        g["valid_sig"] = verify_sig(g)
        lj, lc = ledger.grant_used(g["id"])
        g["used_jobs"], g["used_cu"] = max(g["used_jobs"], lj), max(g["used_cu"], lc)
        g["active"] = g["valid_sig"] and not g["revoked"] and g["expires"] > time.time() \
            and g["used_jobs"] < g["max_jobs"] and g["used_cu"] < g["max_cu"]
        out.append(g)
    return out


def revoke_grant(grant_id: str) -> bool:
    with _locked(paths.GRANTS):
        grants = _load_grants()
        hit = False
        for g in grants:
            if g["id"] == grant_id and verify_sig(g):
                g["revoked"] = True
                g["sig"] = sign(g)
                hit = True
        util.write_json(paths.GRANTS, grants)
    return hit


def _grant_matches(g: dict, req: Request) -> bool:
    if not verify_sig(g) or g["revoked"] or g["expires"] <= time.time():
        return False
    if req.account not in g["accounts"] or req.accelerator.upper() not in g["accelerators"]:
        return False
    if req.max_hours is None or req.max_hours > g["max_hours_per_job"]:
        return False
    led_jobs, led_cu = ledger.grant_used(g["id"])
    used_jobs, used_cu = max(g["used_jobs"], led_jobs), max(g["used_cu"], led_cu)
    if used_jobs + req.jobs > g["max_jobs"] or used_cu + req.est_cu > g["max_cu"] + 1e-9:
        return False
    if g["repos"]:
        if not req.repo:
            return False
        rp = str(Path(req.repo).resolve())
        if not any(rp == r or rp.startswith(r.rstrip("/") + "/") for r in g["repos"]):
            return False
    return True


def grant_accelerators(grant_id: str | None) -> set[str] | None:
    for g in _load_grants():
        if g["id"] == grant_id and verify_sig(g):
            return {a.upper() for a in g["accelerators"]}
    return None


def grant_accounts(grant_id: str | None) -> set[str] | None:
    for g in _load_grants():
        if g["id"] == grant_id and verify_sig(g):
            return set(g.get("accounts") or [])
    return None


def consume_grant(req: Request) -> dict | None:
    with _locked(paths.GRANTS):
        grants = _load_grants()
        for g in grants:
            if _grant_matches(g, req):
                led_jobs, led_cu = ledger.grant_used(g["id"])
                g["used_jobs"] = max(g["used_jobs"], led_jobs) + req.jobs
                g["used_cu"] = round(max(g["used_cu"], led_cu) + req.est_cu, 4)
                g["sig"] = sign(g)
                ledger.record_grant_use(g["id"], req.jobs, req.est_cu)
                util.write_json(paths.GRANTS, grants)
                ledger.event("approval", f"{req.action} approved by grant {g['id']}",
                             account=req.account, data=asdict(req))
                return {"method": "grant", "grant": g["id"], "ts": time.time()}
    return None


def obtain(req: Request, *, allow_grant: bool = True) -> dict:
    if allow_grant:
        got = consume_grant(req)
        if got:
            util.eprint(f"rcx: approved by pre-approved batch {got['grant']}")
            return got
    return human(req)


# ------------------------------------------------------ repo authorisation ----

def _load_repos() -> dict[str, dict]:
    return util.read_json(paths.REPOS, default={}) or {}


def _employer_path(path: str) -> bool:
    markers = config.load().get("policy", {}).get("employer_path_markers", [])
    return any(m and m.lower() in path.lower() for m in markers)


def repo_status(repo: str) -> dict | None:
    """The repository's own authorisation, or that of an authorised folder tree containing it."""
    repos = _load_repos()
    rp = Path(repo).resolve()
    for cand in (rp, *rp.parents):
        rec = repos.get(str(cand))
        if rec and verify_sig(rec) and not rec.get("revoked") and (cand == rp or rec.get("tree")):
            if cand != rp and _employer_path(str(rp)):
                return None   # employer-looking repos below a tree still need their own decision
            return rec
    return None


def authorize_repo(repo: str, classification: str, note: str = "", *, tree: bool = False) -> dict:
    rp = str(Path(repo).resolve())
    if classification not in ("personal", "research", "open-source"):
        raise SystemExit("rcx: only personal / research / open-source repos can be authorised for "
                         "cloud execution. Corporate, employer-owned or confidential code needs a "
                         "decision outside this tool.")
    warn = ""
    if _employer_path(rp):
        warn = "\nWARNING: this path looks like INDUSTRY / employer work. Approve only if you own it."
    what = ("EVERY repository in this folder tree (present and future)" if tree else "repository")
    summary = (f"Authorise {what} for cloud (Colab) execution:\n  {rp}\n"
               f"  classification: {classification}{warn}\n"
               "Source snapshots (secrets, data and caches excluded) may then be uploaded to Colab "
               "runtimes you approve or pre-approve with a grant.")
    human(Request("repo-authorize", config.primary_account(), summary, repo=rp))
    rec = {"path": rp, "classification": classification, "authorized": time.time(),
           "note": note, "revoked": False, "tree": bool(tree)}
    rec["sig"] = sign(rec)
    with _locked(paths.REPOS):
        repos = _load_repos()
        repos[rp] = rec
        util.write_json(paths.REPOS, repos)
    ledger.event("repo", f"authorised {rp} ({classification})")
    return rec


def revoke_repo(repo: str) -> bool:
    rp = str(Path(repo).resolve())
    with _locked(paths.REPOS):
        repos = _load_repos()
        if rp not in repos:
            return False
        repos[rp]["revoked"] = True
        repos[rp]["sig"] = sign(repos[rp])
        util.write_json(paths.REPOS, repos)
    return True


def list_repos() -> list[dict]:
    out = []
    for rp, rec in _load_repos().items():
        rec = dict(rec)
        rec["valid_sig"] = verify_sig(rec)
        out.append(rec)
    return out


if __name__ == "__main__":  # pragma: no cover
    print(agent_context(), file=sys.stderr)
