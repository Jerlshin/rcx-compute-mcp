"""Monitoring & runtime hygiene: idle runtimes, orphans, dead monitors, ledger reconciliation.

`rcx reap` is safe to run any time (the optional LaunchAgent runs it every 15 min):
  * samples provider-reported usage for every signed-in account;
  * stops runtimes that rcx or the guarded `colab` created once they are idle
    longer than budget.idle_stop_minutes, or whose job has finished;
  * restarts a job engine whose process died (it resumes from its recorded phase);
  * reports - never stops - "orphan" runtimes it did not create (e.g. a notebook
    you have open in the browser);
  * closes ledger entries for runtimes that no longer exist.
"""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import time
from datetime import datetime
from pathlib import Path

from rcx import accounts, colabcli, config, jobs, ledger, paths, queue_mgr, util

LABEL = "com.user.research-compute.reaper"
PLIST = paths.REAL_HOME / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _local_sessions(account: str) -> dict[str, dict]:
    """endpoint -> {name, last_execution, running, file} across all of the account's session files."""
    out: dict[str, dict] = {}
    for f in paths.profile_dir(account).glob("*.json"):
        if f.name in ("identity.json", "ccu_info.json"):
            continue
        try:
            data = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for name, s in data.items():
            if isinstance(s, dict) and s.get("endpoint"):
                out[s["endpoint"]] = {"name": name, "last_execution": s.get("last_execution"),
                                      "running": s.get("running"), "file": f}
    return out


def _last_activity(local: dict, created: float | None) -> float:
    ts = created or 0.0
    le = local.get("last_execution")
    if le and len(le) >= 3 and le[2]:
        try:
            ts = max(ts, datetime.strptime(le[2], "%Y-%m-%d %H:%M:%S").timestamp())
        except ValueError:
            pass
    return ts


def reap(*, dry_run: bool = False, quiet: bool = False) -> list[str]:
    paths.ensure_dirs()
    with util.try_file_lock(paths.STATE / "reaper.lock") as got_lock:
        if not got_lock:
            return ["another reaper is running"]
        return _reap_locked(dry_run=dry_run, quiet=quiet)


def _reap_locked(*, dry_run: bool = False, quiet: bool = False) -> list[str]:
    actions: list[str] = []
    seen_file = paths.STATE / "reaper.json"
    seen = util.read_json(seen_file, {"orphans": {}}) or {"orphans": {}}
    idle_limit = float(config.budget()["idle_stop_minutes"]) * 60

    # 0. Reclaim expired reservations and dead queue claims.
    if not dry_run:
        expired_res = queue_mgr.reclaim_stale_reservations(terminal_states=jobs.TERMINAL)
        if expired_res:
            actions.append(f"reclaimed {expired_res} stale reservation(s)")
        requeued = queue_mgr.reclaim_dead_claims(_pid_alive)
        for qid in requeued:
            actions.append(f"requeued {qid} (claimer process died)")

    # 1. Job engines that died (never bypass queue for 'queued' jobs; dispatch handles those).
    non_queued_active = tuple(s for s in jobs.ACTIVE if s != "queued")
    for job in ledger.list_jobs(states=non_queued_active, limit=200):
        if job["target"] == "colab" and not _pid_alive(job.get("pid")):
            actions.append(f"restart engine for {job['id']} (was {job['state']})")
            if not dry_run:
                jobs.spawn_engine(job["id"])

    # 2. Check every configured account (including disabled ones that still have open ledger runtimes
    #    so disabling an account can never orphan an active VM).
    for name, acct in config.accounts(include_disabled=True).items():
        open_rt = {r["session"]: r for r in ledger.open_runtimes(name)}
        if not acct.enabled and not open_rt:
            continue
        if not accounts.has_token(name):
            continue
        try:
            u = colabcli.usage(name)
            ledger.record_usage(name, u.balance, u.rate_hourly, u.assignments)
            server = colabcli.sessions(name)
        except colabcli.ColabError as e:
            msg = str(e)
            if "To authorize colab-cli" in msg:
                msg = "auth refresh failed (offline or Keychain locked)"
            actions.append(f"{name}: cannot query Colab ({msg[:180]})")
            continue
        local = _local_sessions(name)
        # A runtime rcx created stays ours even if the CLI dropped its local name record
        # (e.g. `colab stop` removed it but the server call failed): match by server endpoint.
        open_by_ep = {r["endpoint"]: r for r in open_rt.values() if r["endpoint"]}
        live_names = set()
        for a in server:
            loc = local.get(a.endpoint)
            by_ep = open_by_ep.get(a.endpoint)
            sname = loc["name"] if loc else (by_ep["session"] if by_ep else (a.name if a.name != "?" else None))
            stop_target = sname if loc else a.endpoint  # without a local record, stop by endpoint
            if sname:
                live_names.add(sname)
            rt = open_rt.get(sname) if sname else None
            if not loc and not rt:
                key = f"{name}:{a.endpoint}"
                if key not in seen["orphans"]:
                    seen["orphans"][key] = time.time()
                    util.notify("rcx: unmanaged Colab runtime",
                                f"{name} has a {a.hardware} runtime rcx did not create (browser notebook?). "
                                "Not touched.")
                actions.append(f"{name}: ORPHAN {a.hardware} runtime {a.endpoint} - reported only, not stopped")
                continue
            job = ledger.get_job(rt["job_id"]) if rt and rt["job_id"] else None
            if job and job["state"] in jobs.ACTIVE:
                continue  # its engine owns it
            if job and job["state"] in jobs.TERMINAL and not (job.get("spec") or {}).get("keep_runtime"):
                actions.append(f"{name}: stop {sname} (job {job['id']} is {job['state']})")
                if not dry_run:
                    rel = colabcli.release_verified(name, stop_target, a.endpoint)
                    if rel["verified"]:
                        ledger.runtime_stopped(name, sname)
                        queue_mgr.release_reservation(job["id"], state="released")
                    else:
                        actions.append(f"{name}: release of {sname} NOT verified ({rel.get('detail')})")
                continue
            if loc and loc.get("running"):
                continue
            since = rt["created"] if rt else None
            if job and (job.get("result") or {}).get("ended"):
                since = max(since or 0, job["result"]["ended"])  # kept runtime: idle since its job ended
            idle_for = time.time() - _last_activity(loc or {}, since)
            if idle_for > idle_limit:
                actions.append(f"{name}: stop idle runtime {sname} ({a.hardware}, idle {util.dur(idle_for)})")
                if not dry_run:
                    rel = colabcli.release_verified(name, stop_target, a.endpoint)
                    if rel["verified"]:
                        ledger.runtime_stopped(name, sname)
                        if rt and rt["job_id"]:
                            queue_mgr.release_reservation(rt["job_id"], state="released")
                        try:
                            u_after = colabcli.usage(name)
                            ledger.record_usage(name, u_after.balance, u_after.rate_hourly, u_after.assignments)
                        except colabcli.ColabError:
                            pass
                    ledger.event("reaper", f"stopped idle runtime {sname} (verified={rel['verified']})",
                                 account=name)
                    util.notify("rcx: idle runtime stopped", f"{name}/{sname} idle {util.dur(idle_for)}")
        for sname, rt in open_rt.items():
            if sname not in live_names:
                actions.append(f"{name}: ledger closes {sname} (no longer on the server)")
                if not dry_run:
                    ledger.runtime_stopped(name, sname)
                    if rt["job_id"]:
                        queue_mgr.release_reservation(rt["job_id"], state="released")

    # 3. Dispatch eligible queued jobs now that stale runtimes/reservations have been cleaned up.
    if not dry_run:
        dispatched = jobs.dispatch_queue(max_dispatches=8)
        for dj in dispatched:
            actions.append(f"dispatched queued job {dj}")

    util.write_json(seen_file, seen)
    # Keep Google Colab CLI's unbounded DEBUG log from growing forever.
    if not dry_run:
        colab_log = paths.REAL_HOME / ".config" / "colab-cli" / "colab.log"
        try:
            if colab_log.exists() and colab_log.stat().st_size > 20 * 1024 * 1024:
                os.replace(colab_log, colab_log.with_suffix(".log.1"))
        except OSError:
            pass
    if not quiet:
        for a in actions or ["nothing to do"]:
            print(a)
    else:
        for a in actions:
            util.log(a, component="reaper")
    return actions


def install_agent(interval_s: int = 900) -> Path:
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(paths.RCX_BIN), "reap", "--quiet"],
        "StartInterval": int(interval_s),
        "RunAtLoad": False,
        "StandardOutPath": str(paths.LOGS / "reaper.out.log"),
        "StandardErrorPath": str(paths.LOGS / "reaper.err.log"),
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"},
        "ProcessType": "Background",
        "LowPriorityIO": True,
    }
    with open(PLIST, "wb") as f:
        plistlib.dump(plist, f)
    uid = os.getuid()
    subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(PLIST)], capture_output=True)
    res = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(PLIST)], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"rcx: launchctl bootstrap failed: {res.stderr.strip()}")
    return PLIST


def uninstall_agent() -> bool:
    if not PLIST.exists():
        return False
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(PLIST)], capture_output=True)
    PLIST.unlink()
    return True


def agent_status() -> str:
    if not PLIST.exists():
        return "not installed"
    res = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"], capture_output=True, text=True)
    return "loaded" if res.returncode == 0 else "installed but not loaded"
