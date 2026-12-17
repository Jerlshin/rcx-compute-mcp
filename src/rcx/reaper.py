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


def _session_files(account: str) -> list[Path]:
    """Allowlisted Colab CLI session files for `account` (matches `guard.py`).

    Never glob arbitrary `*.json` files in `profile_dir`: metadata caches such as
    `identity.json`, `ccu_info.json`, or `public_runtimes.json` are NOT session stores.
    """
    pdir = paths.profile_dir(account)
    files: list[Path] = []
    primary = paths.sessions_file(account)
    if primary.exists():
        files.append(primary)
    for f in sorted(pdir.glob("agent-*.json")):
        if f != primary:
            files.append(f)
    return files


def _is_session_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    if not entry.get("endpoint"):
        return False
    if "runtime_name" in entry and not (entry.get("token") or entry.get("url")):
        return False
    return bool(entry.get("token") or entry.get("url") or entry.get("name"))


def _local_sessions(account: str) -> dict[str, dict]:
    """endpoint -> {name, last_execution, running, file} across allowlisted session files."""
    out: dict[str, dict] = {}
    for f in _session_files(account):
        data = util.read_session_json(f)
        for key, s in data.items():
            if not _is_session_entry(s):
                continue
            ep = str(s["endpoint"])
            sname = str(s.get("name") or key)
            # Prefer sessions.json (listed first) over agent-*.json if both reference the same endpoint.
            if ep not in out or f == paths.sessions_file(account):
                out[ep] = {
                    "name": sname,
                    "last_execution": s.get("last_execution"),
                    "running": s.get("running"),
                    "file": f,
                }
    return out


def _last_activity(local: dict, created: float | None) -> float:
    ts = float(created) if created and float(created) > 0 else 0.0
    le = local.get("last_execution")
    if le and len(le) >= 3 and le[2]:
        try:
            ts = max(ts, datetime.strptime(le[2], "%Y-%m-%d %H:%M:%S").timestamp())
        except ValueError:
            pass
    return ts


PENDING_OP_GRACE_S = 5 * 60          # the engine's own reconcile + ledger write happen well within this
PENDING_OP_MAX_AGE_S = 6 * 3600      # Colab gives up on a CreateRuntime LRO long before this


def reconcile_pending_public_ops(active_jobs: list[dict] | None = None, *, dry_run: bool = False) -> list[str]:
    """Resolve Public API CreateRuntime operations whose result the engine never received.

    A runtime that such an operation created is identified by the operation itself (no guessing from
    hardware or timing). It is deleted unless a ledger runtime or an active job owns its endpoint or
    runtime name. If its endpoint can't be resolved while the requesting job is still active, it is left
    for the next pass, because that job may have adopted it through session reconciliation.
    """
    pdir = colabcli.pending_public_ops_dir()
    if not pdir.is_dir():
        return []
    actions: list[str] = []
    if active_jobs is None:
        active_jobs = ledger.list_jobs(states=jobs.ACTIVE, limit=500)
    owned_eps: set[str] = {str(r["endpoint"]) for r in ledger.open_runtimes() if r["endpoint"]}
    owned_names: set[str] = set()
    active_sessions: set[str] = set()
    for aj in active_jobs:
        res = aj.get("result") or {}
        for k in ("endpoint", "adopted_endpoint"):
            if res.get(k):
                owned_eps.add(str(res[k]))
        if res.get("runtime_name"):
            owned_names.add(str(res["runtime_name"]))
        if aj.get("session"):
            active_sessions.add(str(aj["session"]))
    now = time.time()
    for f in sorted(pdir.glob("*.json")):
        rec = util.read_json(f, {}) or {}
        acct, proj, op = rec.get("account"), rec.get("project"), rec.get("operation")
        age = now - float(rec.get("created") or f.stat().st_mtime)
        if age < PENDING_OP_GRACE_S:
            continue
        if not acct or not proj or not op:
            if age > PENDING_OP_MAX_AGE_S or not acct or not proj:
                actions.append(f"dropped pending allocation record {f.name} (operation never started)")
                if not dry_run:
                    f.unlink(missing_ok=True)
            continue
        try:
            st = colabcli.public_operation(acct, quota_project=proj, name=op)
        except colabcli.ColabError as e:
            actions.append(f"{acct}: cannot check late allocation {op} ({str(e)[:120]}); retrying next pass")
            continue
        if not st.get("ok"):
            if age > PENDING_OP_MAX_AGE_S:
                actions.append(f"{acct}: gave up on late allocation {op} ({st.get('reason')})")
                if not dry_run:
                    f.unlink(missing_ok=True)
            continue
        if not st.get("done"):
            if age > PENDING_OP_MAX_AGE_S:
                actions.append(f"{acct}: late allocation {op} still pending after {age / 3600:.0f} h; no longer tracked")
                if not dry_run:
                    f.unlink(missing_ok=True)
            continue
        rname, ep = st.get("runtime_name"), st.get("endpoint")
        if st.get("gone") or st.get("failed") or not rname:
            if not dry_run:
                f.unlink(missing_ok=True)
            continue
        if (ep and ep in owned_eps) or rname in owned_names:
            if not dry_run:
                f.unlink(missing_ok=True)     # a job adopted it
            continue
        if not ep and rec.get("session") in active_sessions:
            continue                          # can't prove it unowned while its job is still running
        actions.append(f"{acct}: delete late-allocated {rec.get('accelerator') or ''} runtime {rname} "
                       f"(its allocation timed out; no job owns it)")
        if dry_run:
            continue
        try:
            d = colabcli.public_delete_runtime(acct, quota_project=proj, runtime_name=rname)
        except colabcli.ColabError as e:
            actions.append(f"{acct}: delete of {rname} failed ({str(e)[:120]}); retrying next pass")
            continue
        if d.get("ok"):
            f.unlink(missing_ok=True)
            ledger.event("reaper", f"deleted late-allocated runtime {rname}", account=acct,
                         data={"operation": op, "endpoint": ep, "session": rec.get("session")})
        else:
            actions.append(f"{acct}: delete of {rname} not confirmed ({d.get('reason') or d.get('message')})")
    return actions


def reap(*, dry_run: bool = False, quiet: bool = False) -> list[str]:
    paths.ensure_dirs()
    with util.try_file_lock(paths.STATE / "reaper.lock") as got_lock:
        if not got_lock:
            return ["another reaper is running"]
        return _reap_locked(dry_run=dry_run, quiet=quiet)


def _reap_locked(*, dry_run: bool = False, quiet: bool = False) -> list[str]:
    actions: list[str] = []
    seen_file = paths.STATE / "reaper.json"
    seen = util.read_json(seen_file, {"orphans": {}, "first_seen": {}}) or {"orphans": {}, "first_seen": {}}
    seen.setdefault("orphans", {})
    seen.setdefault("first_seen", {})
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
    #    Check BOTH PID and the authoritative `engine.lock` so a live engine's PID is never
    #    clobbered by a duplicate spawn, and allow a 30s grace period for brand-new 'approved' jobs.
    non_queued_active = tuple(s for s in jobs.ACTIVE if s != "queued")
    now_ts = time.time()
    for job in ledger.list_jobs(states=non_queued_active, limit=200):
        if job["target"] != "colab":
            continue
        if _pid_alive(job.get("pid")) or jobs.engine_lock_held(job["id"]):
            continue
        if job["state"] == "approved" and now_ts - float(job.get("created") or 0.0) < 30.0:
            continue
        actions.append(f"restart engine for {job['id']} (was {job['state']})")
        if not dry_run:
            jobs.spawn_engine(job["id"])

    # Index all active jobs by session name and endpoint so the reaper NEVER kills a runtime
    # belonging to an active job — even in the brief window between provider allocation and
    # `ledger.runtime_started()`, or if local session metadata lagged.
    active_jobs = ledger.list_jobs(states=jobs.ACTIVE, limit=500)
    active_by_session: dict[str, dict] = {}
    active_by_endpoint: dict[str, dict] = {}
    for aj in active_jobs:
        if aj.get("session"):
            active_by_session[str(aj["session"])] = aj
        ares = aj.get("result") or {}
        for ep_key in ("endpoint", "adopted_endpoint"):
            if ares.get(ep_key):
                active_by_endpoint[str(ares[ep_key])] = aj

    # 1b. CreateRuntime operations that finished after their engine stopped waiting: delete what nobody owns.
    actions += reconcile_pending_public_ops(active_jobs, dry_run=dry_run)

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
        live_names: set[str] = set()
        live_keys: set[str] = set()
        for a in server:
            key = f"{name}:{a.endpoint}"
            live_keys.add(key)
            loc = local.get(a.endpoint)
            by_ep = open_by_ep.get(a.endpoint)
            sname = (
                by_ep["session"] if by_ep
                else (loc["name"] if loc else (a.name if a.name != "?" else None))
            )
            stop_target = loc["name"] if loc else a.endpoint  # without a local record, stop directly by endpoint
            stop_file = loc["file"] if loc else None
            rt = (open_rt.get(sname) if sname else None) or by_ep
            if sname:
                live_names.add(sname)
            if rt and rt["session"]:
                live_names.add(rt["session"])
            if loc and loc.get("name"):
                live_names.add(loc["name"])

            # Resolve owning job via ledger runtime, active job session/endpoint index, or `rcx-` job id.
            job = ledger.get_job(rt["job_id"]) if rt and rt["job_id"] else None
            if job is None and a.endpoint in active_by_endpoint:
                job = active_by_endpoint[a.endpoint]
            if job is None and sname and sname in active_by_session:
                job = active_by_session[sname]
            if job is None and sname and sname.startswith("rcx-"):
                job = ledger.get_job(f"j-{sname[4:]}")

            if not loc and not rt and job is None:
                if key not in seen["orphans"]:
                    seen["orphans"][key] = time.time()
                    util.notify("rcx: unmanaged Colab runtime",
                                f"{name} has a {a.hardware} runtime rcx did not create (browser notebook?). "
                                "Not touched.")
                actions.append(f"{name}: ORPHAN {a.hardware} runtime {a.endpoint} - reported only, not stopped")
                continue

            if job and job["state"] in jobs.ACTIVE:
                seen["first_seen"].pop(key, None)
                continue  # its engine owns it — NEVER kill an active job's runtime

            if job and job["state"] in jobs.TERMINAL and not (job.get("spec") or {}).get("keep_runtime"):
                # Never race with an Engine still finishing final release/archival under engine.lock.
                if jobs.engine_lock_held(job["id"]):
                    continue
                actions.append(f"{name}: stop {sname or a.endpoint} (job {job['id']} is {job['state']})")
                if not dry_run:
                    jres = job.get("result") or {}
                    rel_kw: dict = {}
                    if jres.get("runtime_name"):
                        rel_kw["runtime_name"] = jres["runtime_name"]
                    if stop_file is not None and stop_file != paths.sessions_file(name):
                        rel_kw["session_file"] = stop_file
                    rel = colabcli.release_verified(name, stop_target, a.endpoint, **rel_kw)
                    if rel["verified"]:
                        if rt and rt["session"]:
                            ledger.runtime_stopped(name, rt["session"])
                        elif sname:
                            ledger.runtime_stopped(name, sname)
                        queue_mgr.release_reservation(job["id"], state="released")
                        seen["first_seen"].pop(key, None)
                    else:
                        actions.append(f"{name}: release of {sname or a.endpoint} NOT verified ({rel.get('detail')})")
                continue

            if loc and loc.get("running"):
                seen["first_seen"].pop(key, None)
                continue

            since = float(rt["created"]) if (rt and rt["created"]) else None
            if job:
                jres = job.get("result") or {}
                for cand_ts in (jres.get("ended"), jres.get("provisioned_at"), job.get("updated")):
                    if cand_ts and float(cand_ts) > 0:
                        since = max(since or 0.0, float(cand_ts))
            last_act = _last_activity(loc or {}, since)
            now = time.time()
            if last_act <= 0.0:
                # Hard safety invariant: NEVER compute idle time from epoch 0 (57 years).
                # Record first observation and wait a full `idle_limit` from now.
                first_seen = float(seen["first_seen"].get(key) or 0.0)
                if first_seen <= 0.0:
                    seen["first_seen"][key] = now
                    first_seen = now
                last_act = first_seen
            idle_for = max(0.0, now - last_act)
            if idle_for > idle_limit:
                actions.append(f"{name}: stop idle runtime {sname or a.endpoint} ({a.hardware}, idle {util.dur(idle_for)})")
                if not dry_run:
                    jres = (job.get("result") or {}) if job else {}
                    rel_kw = {}
                    if jres.get("runtime_name"):
                        rel_kw["runtime_name"] = jres["runtime_name"]
                    if stop_file is not None and stop_file != paths.sessions_file(name):
                        rel_kw["session_file"] = stop_file
                    rel = colabcli.release_verified(name, stop_target, a.endpoint, **rel_kw)
                    if rel["verified"]:
                        if rt and rt["session"]:
                            ledger.runtime_stopped(name, rt["session"])
                        elif sname:
                            ledger.runtime_stopped(name, sname)
                        if rt and rt["job_id"]:
                            queue_mgr.release_reservation(rt["job_id"], state="released")
                        seen["first_seen"].pop(key, None)
                        try:
                            u_after = colabcli.usage(name)
                            ledger.record_usage(name, u_after.balance, u_after.rate_hourly, u_after.assignments)
                        except colabcli.ColabError:
                            pass
                    ledger.event("reaper", f"stopped idle runtime {sname or a.endpoint} (verified={rel['verified']})",
                                 account=name)
                    util.notify("rcx: idle runtime stopped", f"{name}/{sname or a.endpoint} idle {util.dur(idle_for)}")

        # Prune stale first_seen / orphan keys for this account that are no longer on the server.
        prefix = f"{name}:"
        for k in [k for k in seen["first_seen"] if k.startswith(prefix) and k not in live_keys]:
            seen["first_seen"].pop(k, None)
        for k in [k for k in seen["orphans"] if k.startswith(prefix) and k not in live_keys]:
            seen["orphans"].pop(k, None)

        for sname, rt in open_rt.items():
            if sname not in live_names:
                job = ledger.get_job(rt["job_id"]) if rt["job_id"] else None
                actions.append(f"{name}: ledger closes {sname} (no longer on the server)")
                if not dry_run:
                    ledger.runtime_stopped(name, sname)
                    # Do not steal an active live engine's slot reservation while it is still monitoring/reconciling.
                    active_live = bool(
                        job and job["state"] in jobs.ACTIVE
                        and (_pid_alive(job.get("pid")) or jobs.engine_lock_held(job["id"]))
                    )
                    if rt["job_id"] and not active_live:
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
