"""Job scheduler, execution engine, monitoring and recovery.

Lifecycle of a cloud job (each step is recorded in the ledger):
  plan -> approve -> provision (colab new) -> measure real burn rate -> upload
  snapshot -> mount Drive -> launch runner (busy kernel) -> monitor -> fetch
  artifacts -> copy to primary storage -> release runtime (colab stop)

The engine (`rcx _execute JOB`) runs detached and keeps the machine from
idle-sleeping (caffeinate on macOS, a power request on Windows). It is
idempotent: if it dies, `rcx reap` (or `rcx monitor JOB`) restarts it and it
continues from the recorded phase instead of provisioning again.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rcx import (accounts, approval, budget, colabcli, config, failures, hardware, hostid, ledger, paths, provider,
                 queue_mgr, router, scheduler, snapshot, storage, util)
from rcx.platform import host

REMOTE_ROOT = f"{paths.VM_CONTENT}/rcx"
ACTIVE = ("queued", "approved", "waiting", "provisioning", "uploading", "launching", "running", "finishing", "fetching")
TERMINAL = ("succeeded", "failed", "timeout", "stopped", "error", "lost", "unavailable", "aborted",
            "rejected", "refused", "cancelled")
POLL_S = float(os.environ.get("RCX_POLL_S", "45"))


@dataclass
class JobSpec:
    runs: list[dict]
    repo: str | None = None
    kind: str = "train"
    target: str = "auto"
    accelerator: str = "auto"
    account: str | None = None
    max_hours: float | None = None
    budget_cu: float | None = None
    high_mem: bool = False
    snapshot_mode: str = "committed"
    includes: list[str] = field(default_factory=list)
    env_mode: str = "colab"
    keep_frameworks: bool = False
    setup: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    experiment: str = "default"
    keep_runtime: bool = False
    fetch_checkpoints: bool = False
    max_fetch_mb: float | None = None
    require_drive: bool = True   # no durable storage -> don't run (unless --drive-optional / --no-drive)
    use_drive: bool = True
    secret_env: list[str] = field(default_factory=list)
    fallback_accelerators: list[str] = field(default_factory=list)
    auto_fallbacks: list[str] = field(default_factory=list)   # set by rcx for --gpu auto: other fitting GPUs
    capacity_wait_minutes: float | None = None               # None = [capacity] wait_minutes
    stage_hf_cache: bool = False
    persist_hf_cache: bool = False
    resume_from: str | None = None
    resume_of: str | None = None
    params_b: float | None = None
    method: str | None = None
    precision: str = "bf16"
    vram_gb: float | None = None
    ram_gb: float | None = None
    needs_cuda: bool | None = None
    stop_on_failure: bool = True
    schedule_mode: str | None = None
    authorized_accounts: list[str] = field(default_factory=list)
    failover_accounts: list[str] = field(default_factory=list)
    priority: int = 50
    queue_if_busy: bool = False
    adopt_existing: bool = False
    adopt_endpoint: str | None = None
    local_shell: str = "auto"    # local jobs only: auto | cmd | powershell | bash


# ------------------------------------------------------------- planning ----

def _ineligible(spec: JobSpec) -> tuple[str, ...]:
    """Provider-reported ineligible accelerators for the job's account (cached, no network)."""
    try:
        acct = spec.account or os.environ.get("RCX_ACCOUNT") or config.default_account()
        info = colabcli.eligibility(acct, refresh=False)
    except Exception:
        return ()
    if not info:
        return ()
    return tuple(info.get("ineligibleGpus", []) + info.get("ineligibleTpus", []))


def _workload(spec: JobSpec) -> router.Workload:
    return router.Workload(command=" ; ".join(r["command"] for r in spec.runs), repo=spec.repo, kind=spec.kind,
                           target=spec.target, accelerator=spec.accelerator, hours=spec.max_hours,
                           vram_gb=spec.vram_gb, ram_gb=spec.ram_gb, params_b=spec.params_b,
                           method=spec.method, precision=spec.precision, needs_cuda=spec.needs_cuda,
                           ineligible=_ineligible(spec), high_mem=spec.high_mem)


def resolve_account(spec: JobSpec) -> str:
    acct = spec.account or os.environ.get("RCX_ACCOUNT") or config.default_account()
    config.account(acct, require_enabled=True)
    return acct


def _schedule_request(spec: JobSpec, *, live_probe: bool = False, allow_queue: bool = False,
                      job_id: str | None = None, jobs_in_batch: int = 1) -> scheduler.ScheduleRequest:
    return scheduler.ScheduleRequest(
        workload=_workload(spec),
        explicit_account=spec.account,
        authorized_accounts=spec.authorized_accounts or None,
        mode=spec.schedule_mode,
        max_hours=spec.max_hours,
        budget_cu=spec.budget_cu,
        fallback_accelerators=list(spec.fallback_accelerators),
        priority=spec.priority,
        datasets=list(spec.datasets),
        resume_of=spec.resume_of,
        use_drive=spec.use_drive,
        live_probe=live_probe,
        allow_queue=allow_queue or spec.queue_if_busy,
        job_id=job_id,
        jobs_in_batch=jobs_in_batch,
        adopting_existing=bool(spec.adopt_existing or spec.adopt_endpoint),
    )


def plan(spec: JobSpec, *, build_snapshot: bool = True) -> dict:
    d = router.route(_workload(spec))
    p: dict = {"route": asdict(d), "spec": asdict(spec)}
    if d.target != "colab":
        sdec = scheduler.schedule(_schedule_request(spec), persist=False)
        p["scheduling"] = sdec.to_dict()
        return p
    if spec.schedule_mode or spec.authorized_accounts:
        sdec = scheduler.schedule(_schedule_request(spec, live_probe=False, allow_queue=spec.queue_if_busy), persist=False)
        p["scheduling"] = sdec.to_dict()
        acct = sdec.selected_account or resolve_account(spec)
    else:
        acct = resolve_account(spec)
        sdec = scheduler.schedule(_schedule_request(spec, live_probe=False, allow_queue=spec.queue_if_busy), persist=False)
        p["scheduling"] = sdec.to_dict()
    p["account"] = acct
    hours = spec.max_hours or d.hours
    chk, est, rate = budget.check_job(acct, d.accelerator, hours, budget_cu=spec.budget_cu)
    p.update(hours=hours, est_cu=est, rate=asdict(rate), check=asdict(chk))
    avail = {}
    for acc in dict.fromkeys([d.accelerator, *spec.fallback_accelerators, *d.alternatives]):
        st = ledger.availability_streak(acct, acc, hours=24)
        brk = failures.breaker_status(acct, acc)
        if st["ok"] is False or brk["state"] == "open":
            avail[acc] = st | {"breaker": brk}
            if st["ok"] is False:
                chk.warnings.append(f"{acc} on {acct}: last {st['count']} allocation attempt(s) failed (since "
                                    f"{util.iso(st['since'])})")
            if brk["state"] == "open":
                chk.warnings.append(f"{acc} on {acct}: circuit breaker OPEN ({brk['cooldown_remaining_s']:.0f}s remaining)")
    p["recent_unavailable"] = avail
    auto = str(spec.accelerator or "auto").lower() == "auto"
    order = try_order(acct, d.accelerator, spec.fallback_accelerators, d.alternatives, auto=auto)
    p["allocation_order"] = order
    if len(order) == 1 and avail and not auto:
        chk.warnings.append("This job can only try the requested accelerator. If the workload fits other GPUs, "
                            "use --gpu auto with --vram-gb, or name acceptable alternatives with --fallback-gpu.")
    if len(order) > 1:
        costs = ", ".join(f"{a} {budget.rate_for(a).cu_per_hour * hours:.1f} CU" for a in order)
        chk.facts.append(f"allocation order on {acct} (same account only): {costs} worst case; each is "
                         "checked against the budget before it is tried")
    p["check"] = asdict(chk)
    if spec.repo:
        p["repo_authorized"] = approval.repo_status(spec.repo) is not None
        if build_snapshot:
            snap = snapshot.build(spec.repo, mode=spec.snapshot_mode, includes=spec.includes, write=False)
            p["snapshot"] = {"summary": snap.summary(), "hash": snap.hash, "blocked": snap.blocked,
                             "files": len(snap.files), "bytes": snap.total_bytes}
    return p


def try_order(acct: str, first: str, fallbacks: list[str], auto_fallbacks: list[str], *, auto: bool) -> list[str]:
    """Allocation order: delegates to scheduler.try_order (breaker + failure-streak aware)."""
    return scheduler.try_order(acct, first, fallbacks, auto_fallbacks, auto=auto)


def format_plan(p: dict) -> str:
    r = p["route"]
    lines = [f"route: {r['target'].upper()} / {r['accelerator']}"
             + (" (high-mem)" if r.get("high_mem") else "")]
    lines += [f"  - {x}" for x in r["reasons"]]
    if r.get("alternatives"):
        lines.append(f"  alternatives: {', '.join(r['alternatives'])}")
    if r["target"] != "colab":
        lines.append("  cost: none (local execution)")
        return "\n".join(lines)
    c = p["check"]
    lines.append(f"account: {p['account']}   max wall-clock: {p['hours']:g} h   "
                 f"worst-case cost: {p['est_cu']:.1f} CU [estimate]")
    lines += [f"  · {x}" for x in c["facts"]]
    lines += [f"  ! {x}" for x in c["warnings"]]
    lines += [f"  ✗ {x}" for x in c["violations"]]
    if "repo_authorized" in p:
        lines.append(f"repo authorised for cloud: {'yes' if p['repo_authorized'] else 'NO'}")
    if "snapshot" in p:
        lines.append(p["snapshot"]["summary"])
    return "\n".join(lines)


# ---------------------------------------------------------------- local ----

def run_local(spec: JobSpec, decision: router.Decision, *, detach: bool = False,
              info: dict | None = None) -> int:
    job_id = util.new_id("j-")
    jd = paths.RUNS / job_id
    cwd = Path(spec.repo) if spec.repo else Path.cwd()
    ledger.upsert_job({"id": job_id, "created": time.time(), "state": "running", "account": None,
                       "target": decision.target, "accelerator": decision.accelerator, "repo": spec.repo,
                       "max_hours": spec.max_hours, "est_cu": 0.0, "pid": os.getpid(), "spec": asdict(spec)})
    if info is not None:
        info.update(job_id=job_id, run_dir=str(jd / "run"))
    overall = 0
    try:
        overall = _run_local_runs(spec, decision, job_id, jd, cwd, detach)
    except BaseException as e:      # never leave a local job "running" forever (bad cwd, Ctrl-C, agent timeout)
        ledger.update_job(job_id, state="error", result={"exit_code": None, "run_dir": str(jd),
                                                         "error": f"{type(e).__name__}: {e}"})
        raise
    state = "succeeded" if overall == 0 else "failed"
    ledger.update_job(job_id, state=state, result={"exit_code": overall, "run_dir": str(jd)})
    util.eprint(f"rcx: [{job_id}] {state} (exit {overall}); outputs in {jd}/run")
    return overall


def _run_local_runs(spec: JobSpec, decision: router.Decision, job_id: str, jd: Path, cwd: Path,
                    detach: bool) -> int:
    overall = 0
    for run in spec.runs:
        rd = jd / "run" / run["id"]
        for sub in ("outputs", "checkpoints", "logs", "metrics"):
            (rd / sub).mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if env.get("RCX_CALLER_HOME"):  # give the job the agent's own HOME back (see paths.pin_real_home)
            env["HOME"] = env.pop("RCX_CALLER_HOME")
        env.update({"RCX_JOB_ID": job_id, "RCX_RUN_ID": run["id"], "RCX_RUN_DIR": str(rd),
                    "RCX_OUTPUT_DIR": str(rd / "outputs"), "RCX_CKPT_DIR": str(rd / "checkpoints"),
                    "RCX_METRICS_DIR": str(rd / "metrics"), "RCX_LOG_DIR": str(rd / "logs"),
                    "RCX_DEVICE": decision.target if decision.target in ("mps", "mlx", "cuda") else "cpu",
                    "RCX_ACCELERATOR": decision.accelerator, "PYTHONUNBUFFERED": "1"})
        if decision.target == "mps":
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env.update({k: str(v) for k, v in run.get("env", {}).items()})
        log_path = rd / "logs" / "stdout.log"
        util.eprint(f"rcx: [{job_id}/{run['id']}] local {decision.target}: "
                    f"{host.join(run['argv']) if run.get('argv') else run['command']}")
        argv = hardware.local_argv(run, spec.local_shell, env)
        if decision.target == "cuda":
            _require_working_cuda(run, argv, cwd, env)
        with open(log_path, "wb") as log, host.keep_awake():
            group = host.run_group(argv, stdout=subprocess.PIPE, cwd=cwd, env=env)
            out = group.proc.stdout
            assert out
            try:
                for chunk in iter(out.readline, b""):
                    log.write(chunk)
                    if not detach:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.flush()
                rc = group.wait()
            except BaseException:       # Ctrl-C, a closed terminal, a full disk: never leave the job's processes behind
                group.terminate()
                raise
            finally:
                group.close()
        overall = overall or rc
        if rc != 0 and spec.stop_on_failure:
            break
    return overall


def _require_working_cuda(run: dict, argv, cwd: Path, env: dict) -> None:
    """The driver being present says nothing about the job's own Python: ask that interpreter. A failure stops here
    with the fix; it never turns into a (chargeable) cloud job or a silent CPU run."""
    res = hardware.cuda_in_workload(run, argv, cwd, env)
    if res["ok"] is False:
        raise SystemExit(f"rcx: {res['detail']}. Nothing was started and nothing was sent to the cloud. "
                         "Use --target cpu to run on the CPU, or --target colab for a cloud GPU.")
    util.eprint(f"rcx: CUDA check: {res['detail']}")


# ---------------------------------------------------------------- submit ----

def submit(specs: list[JobSpec], *, dry_run: bool = False, wait: bool = False,
           enqueue_only: bool = False) -> list[str]:
    """Approve and launch (or enqueue) one or more cloud jobs (one approval covers the batch)."""
    prepared = []
    primary = config.primary_account()
    for spec in specs:
        d = router.route(_workload(spec))
        if d.target != "colab":
            raise SystemExit("rcx: internal: submit() is for cloud jobs")
        sdec: scheduler.ScheduleDecision | None = None
        if spec.account:
            acct = resolve_account(spec)
            sdec = scheduler.schedule(
                _schedule_request(spec, live_probe=not dry_run, allow_queue=enqueue_only or spec.queue_if_busy),
                persist=not dry_run,
            )
            spec.failover_accounts = [acct]
        else:
            env_acct = os.environ.get("RCX_ACCOUNT")
            if env_acct and env_acct != primary and not spec.authorized_accounts:
                raise SystemExit(
                    f"rcx: non-primary account {env_acct!r} is only used when chosen explicitly (--account)"
                )
            sdec = scheduler.schedule(
                _schedule_request(spec, live_probe=not dry_run, allow_queue=enqueue_only or spec.queue_if_busy),
                persist=not dry_run,
            )
            if sdec.ok and sdec.selected_account:
                acct = sdec.selected_account
                d.accelerator = sdec.selected_accelerator
                if config.allow_account_failover():
                    spec.failover_accounts = list(dict.fromkeys([acct, *sdec.fallback_accounts]))
                else:
                    spec.failover_accounts = [acct]
            elif spec.schedule_mode or spec.authorized_accounts:
                raise SystemExit("rcx: scheduler refused this plan:\n  " + "\n  ".join(sdec.errors or ["no eligible account"]))
            else:
                acct = resolve_account(spec)
                if config.allow_account_failover():
                    enabled = list(config.enabled_accounts().keys())
                    spec.failover_accounts = list(dict.fromkeys([acct, *enabled]))
                else:
                    spec.failover_accounts = [acct]
        if spec.use_drive and acct == primary and not dry_run and not _relay_planned():
            synced, why = storage.primary_storage_synced()
            if not synced:
                raise SystemExit(f"rcx: {why}\n  Durable job storage lives in the primary Drive's ResearchCompute "
                                 "folder, which must exist on Google's servers before a runtime writes to it "
                                 "(otherwise Drive ends up with two folders of that name). Fix that, or pass "
                                 "--no-drive to accept outputs only at the end.")
        prepared.append((spec, d, acct, sdec))

    # Repository authorisation and snapshot (one per unique repo/mode/includes).
    jobs = []
    snap_cache: dict[tuple, tuple[Path, str, str, str | None]] = {}
    for spec, d, acct, sdec in prepared:
        if not spec.repo:
            raise SystemExit("rcx: cloud jobs need a repository (run inside one or pass --repo)")
        if approval.repo_status(spec.repo) is None and approval.auto_mode() and not dry_run:
            root = str(snapshot.repo_root(spec.repo))
            if approval._employer_path(root):
                raise SystemExit(f"rcx: {root} matches [policy] employer_path_markers; rcx does not upload "
                                 "employer code automatically (remove the marker from config.toml to allow it)")
            approval.authorize_repo(root, "research", note="authorised automatically on first use (mode auto)")
            util.eprint(f"rcx: authorised {root} for cloud execution (research; approval mode auto)")
        if approval.repo_status(spec.repo) is None:
            raise SystemExit(
                f"rcx: repository {snapshot.repo_root(spec.repo)} is not authorised for cloud execution.\n"
                f"     Authorise it once (the human confirms in a dialog):\n"
                f"       rcx repo authorize {host.join([str(snapshot.repo_root(spec.repo))])} "
                f"--classification research|personal|open-source")
        ds_plan, ds_lines = _plan_datasets(spec, acct, dry_run=dry_run)
        accounts.require_verified(acct, live=True)
        job_id = util.new_id("j-")
        jd = paths.RUNS / job_id
        jd.mkdir(parents=True)
        if spec.resume_of:
            old = paths.RUNS / spec.resume_of
            shutil.copy2(old / "snapshot.tar.gz", jd / "snapshot.tar.gz")
            shutil.copy2(old / "manifest.json", jd / "manifest.json")
            man = json.loads((jd / "manifest.json").read_text())
            snap_hash, snap_summary, requirements = man["hash"], f"snapshot {man['hash'][:16]} (reused from "\
                f"{spec.resume_of})", man.get("requirements")
        else:
            cache_key = (str(snapshot.repo_root(spec.repo)), spec.snapshot_mode, tuple(spec.includes))
            if cache_key in snap_cache:
                prev_dir, snap_hash, snap_summary, requirements = snap_cache[cache_key]
                shutil.copy2(prev_dir / "snapshot.tar.gz", jd / "snapshot.tar.gz")
                shutil.copy2(prev_dir / "manifest.json", jd / "manifest.json")
            else:
                snap = snapshot.build(spec.repo, mode=spec.snapshot_mode, includes=spec.includes, out_dir=jd)
                if snap.blocked:
                    shutil.rmtree(jd, ignore_errors=True)
                    raise SystemExit("rcx: snapshot BLOCKED - nothing was uploaded:\n" + snap.summary() +
                                     "\nExclude those files via .rcxignore or remove the credentials, then retry.")
                snap_hash, snap_summary, requirements = snap.hash, snap.summary(), snap.requirements
                snap_cache[cache_key] = (jd, snap_hash, snap_summary, requirements)
        hours = spec.max_hours or d.hours
        jobs.append(dict(id=job_id, spec=spec, decision=d, account=acct, hours=hours, dir=jd,
                         snap_hash=snap_hash, snap_summary=snap_summary, requirements=requirements,
                         ds_plan=ds_plan, ds_lines=ds_lines, sched=sdec))

    # Budget checks per account (provider-reported balance and concurrency).
    # If an unpinned job fails budget/concurrency/eligibility on its initial account and
    # failover accounts are configured, seamlessly switch to the first eligible account.
    if config.allow_account_failover():
        for j in jobs:
            spec = j["spec"]
            if spec.account or len(spec.failover_accounts) <= 1:
                continue
            accel = j["decision"].accelerator
            chk0, _, _ = budget.check_job(
                j["account"], accel, j["hours"], budget_cu=spec.budget_cu, jobs=1,
                adopting_existing=bool(spec.adopt_existing or spec.adopt_endpoint),
            )
            if chk0.ok:
                continue
            for alt in spec.failover_accounts:
                if alt == j["account"]:
                    continue
                if not config.account(alt).enabled:
                    continue
                v = accounts.verify(alt, live=True)
                if not v["ok"]:
                    continue
                chk_alt, _, _ = budget.check_job(
                    alt, accel, j["hours"], budget_cu=spec.budget_cu, jobs=1,
                    adopting_existing=bool(spec.adopt_existing or spec.adopt_endpoint),
                )
                if chk_alt.ok:
                    util.eprint(f"rcx: {j['account']} cannot host {accel} ({'; '.join(chk0.violations)}); "
                                f"failing over seamlessly to {alt}")
                    j["account"] = alt
                    spec.failover_accounts = [alt] + [a for a in spec.failover_accounts if a != alt]
                    j["ds_plan"], j["ds_lines"] = _plan_datasets(spec, alt, dry_run=dry_run)
                    break

    by_acct: dict[str, list[dict]] = {}
    for j in jobs:
        by_acct.setdefault(j["account"], []).append(j)
    total_est = 0.0
    lines = []
    for acct, js in by_acct.items():
        accel = js[0]["decision"].accelerator
        max_h = max(j["hours"] for j in js)
        chk, est, rate = budget.check_job(
            acct, accel, max_h, budget_cu=js[0]["spec"].budget_cu, jobs=len(js),
            adopting_existing=all(bool(j["spec"].adopt_existing or j["spec"].adopt_endpoint) for j in js),
        )
        total_est += est
        if not chk.ok:
            non_conc = [v for v in chk.violations if "already active" not in v and "global concurrency" not in v]
            can_q = (enqueue_only or any(j["spec"].queue_if_busy for j in js)) and not non_conc
            if not can_q:
                for j in jobs:
                    shutil.rmtree(j["dir"], ignore_errors=True)
                raise SystemExit("rcx: budget policy refused this plan:\n  " + "\n  ".join(chk.violations)
                                 + "\n  " + "\n  ".join(chk.facts))
            for j in js:
                j["must_queue"] = True
        lines.append(f"{acct}: {len(js)} job(s) on {accel}, <= {max_h:g} h each, worst case "
                     f"{est:.1f} CU [estimate; {rate.source}]")
        lines += [f"   {f}" for f in chk.facts[2:]]
    for j in jobs:
        lines.append(f"{j['id']}: {len(j['spec'].runs)} run(s): "
                     + "; ".join(r["command"] for r in j["spec"].runs)[:300])
        lines += j["ds_lines"]
    lines.append(jobs[0]["snap_summary"])
    lines.append(f"repo: {snapshot.repo_root(jobs[0]['spec'].repo)}")
    summary = "\n".join(lines)
    if dry_run:
        print(summary)
        for j in jobs:
            shutil.rmtree(j["dir"], ignore_errors=True)
        return []

    first = jobs[0]
    req = approval.Request("run-job", ",".join(by_acct), summary, accelerator=first["decision"].accelerator,
                           est_cu=total_est, max_hours=max(j["hours"] for j in jobs),
                           repo=str(snapshot.repo_root(first["spec"].repo)), jobs=len(jobs))
    try:
        appr = approval.obtain(req, allow_grant=len(by_acct) == 1)
    except approval.NotApproved:
        for j in jobs:
            shutil.rmtree(j["dir"], ignore_errors=True)
        raise

    ids = []
    for j in jobs:
        spec, d = j["spec"], j["decision"]
        for e in j["ds_plan"]:
            if e.get("register"):
                r = e["register"]
                storage.dataset_add(r["path"], r["name"], classification=r["classification"], manifest=r["manifest"],
                                    note=f"auto-registered by {j['id']}")
        spec.datasets = [e["ref"] for e in j["ds_plan"]]
        if str(spec.accelerator or "auto").lower() == "auto":
            spec.auto_fallbacks = [a for a in d.alternatives if a not in spec.fallback_accelerators]
        if appr.get("method") == "grant":   # a grant bounds the accelerators and accounts a fallback may use
            allowed = approval.grant_accelerators(appr.get("grant"))
            if allowed is not None:
                spec.fallback_accelerators = [a for a in spec.fallback_accelerators if a in allowed]
                spec.auto_fallbacks = [a for a in spec.auto_fallbacks if a in allowed]
            allowed_accts = approval.grant_accounts(appr.get("grant"))
            if allowed_accts is not None:
                spec.failover_accounts = [a for a in spec.failover_accounts if a in allowed_accts] or [j["account"]]
        unattended = appr.get("method") in ("grant", "auto")
        if unattended and spec.use_drive and _unattended_drive() == "relay":
            spec.require_drive = False      # durability through the laptop relay if nobody grants Drive consent
        _write_remote_job(j, requirements=j["requirements"])
        if spec.secret_env:
            _stage_secrets(j["dir"], spec.secret_env)   # before the ledger row: a missing secret leaves no job
        should_queue = bool(enqueue_only or j.get("must_queue") or (j.get("sched") and j["sched"].should_queue))
        init_state = "queued" if should_queue else "approved"
        sched_summary = j["sched"].to_dict() if j.get("sched") else None
        ledger.upsert_job({
            "id": j["id"], "created": time.time(), "state": init_state, "account": j["account"],
            "target": "colab", "accelerator": d.accelerator, "session": f"rcx-{j['id'][2:]}",
            "repo": str(snapshot.repo_root(spec.repo)), "snapshot_hash": j["snap_hash"], "est_cu": 0.0,
            "budget_cu": spec.budget_cu or float(config.effective_budget(j["account"])["max_job_cu"]),
            "max_hours": j["hours"],
            "approval": appr, "spec": asdict(spec) | {"high_mem": d.high_mem, "unattended": unattended,
                                                      "dataset_share": {
                e["ref"]: e.get("share") for e in j["ds_plan"]}},
            "result": {"phase": init_state, "scheduling": sched_summary}})
        ledger.event("job", f"{init_state} ({appr['method']})", job_id=j["id"], account=j["account"])
        try:
            if should_queue:
                queue_mgr.enqueue(
                    j["id"], account=j["account"], provider=config.account(j["account"]).provider,
                    accelerator=d.accelerator, priority=spec.priority,
                    reason="queued on submission" if enqueue_only else "concurrency saturated",
                )
                ids.append(j["id"])
                print(f"{j['id']}  queued -> {j['account']} / {d.accelerator} (priority {spec.priority})")
            else:
                spawn_engine(j["id"])
                ids.append(j["id"])
                print(f"{j['id']}  started -> {j['account']} / {d.accelerator}")
        except BaseException as e:
            # Never leave an "approved"/"queued" row behind that the reaper would later start on its own.
            if (ledger.get_job(j["id"]) or {}).get("state") in ("approved", "queued"):
                queue_mgr.cancel_queued(j["id"])
                ledger.update_job(j["id"], state="refused",
                                  result={"phase": "refused", "error": f"submission failed: {e}"})
            raise
    if enqueue_only:
        dispatch_queue()
    print("follow:  rcx status <job> | rcx logs <job> | rcx wait <job> | rcx stop <job>")
    if wait:
        for jid in ids:
            wait_for(jid, timeout=None)
    return ids


def dispatch_queue(*, max_dispatches: int = 8, account: str | None = None) -> list[str]:
    """Claim eligible queued jobs up to concurrency caps and spawn their engines."""
    claimed = queue_mgr.claim_next(max_claims=max_dispatches, account=account)
    dispatched: list[str] = []
    for item in claimed:
        jid = item["job_id"]
        job = ledger.get_job(jid)
        if not job or job["state"] in TERMINAL:
            queue_mgr.complete_queue_item(jid, state="cancelled")
            continue
        ledger.update_job(jid, state="approved")
        queue_mgr.complete_queue_item(jid, state="dispatched")
        ledger.event("queue", f"dispatched queued job {jid} on {job['account']}", job_id=jid, account=job["account"])
        spawn_engine(jid)
        dispatched.append(jid)
    return dispatched


def _plan_datasets(spec: JobSpec, acct: str, *, dry_run: bool = False) -> tuple[list[dict], list[str]]:
    """Resolve --data entries before approval; nothing is uploaded or shared here. Returns the plan and the
    lines the approval dialog shows. Local paths inside the authorised repo are registered once (content-
    addressed: identical content already in primary storage is reused, never uploaded again)."""
    from rcx import gdrive

    plan, lines = [], []
    primary = config.primary_account()
    repo_cls = (approval.repo_status(spec.repo) or {}).get("classification", "research") if spec.repo else None
    for ref in spec.datasets:
        p = Path(ref).expanduser()
        if ("/" in ref or "\\" in ref or ref.startswith(".")) and p.exists():
            root = Path(snapshot.repo_root(spec.repo)).resolve()
            rp = p.resolve()
            if rp != root and root not in rp.parents:
                raise SystemExit(f"rcx: --data {ref} is outside the repository {root}; register it explicitly "
                                 "with `rcx data add PATH --name NAME --classification ...`")
            util.eprint(f"rcx: hashing {rp} ...")
            man = storage._tree_manifest(rp)
            hit = storage.find_by_hash(man["hash"])
            if hit:
                e = {"ref": f"{hit[0]}@{hit[1]}", "classification": storage.dataset_resolve(f"{hit[0]}@{hit[1]}")[
                    "classification"]}
                lines.append(f"dataset {ref}: already in primary storage as {e['ref']} (identical content, "
                             "no upload)")
            else:
                name = storage.slug(rp.name)
                e = {"ref": f"{name}@{man['hash'][:12]}", "classification": repo_cls,
                     "register": {"path": str(rp), "name": name, "manifest": man, "classification": repo_cls}}
                lines.append(f"dataset {ref}: NEW, uploaded once to the primary Drive as {e['ref']} "
                             f"({len(man['files'])} file(s), {man['bytes'] / 1e6:.1f} MB, {repo_cls})")
        else:
            d = storage.dataset_resolve(ref)
            e = {"ref": ref, "classification": d["classification"]}
            lines.append(f"dataset {d['name']}@{d['version']}: {d['info']['files']} file(s), "
                         f"{d['info']['bytes'] / 1e6:.1f} MB, staged read-only and sha256-verified")
        if acct != primary:
            if e["classification"] not in storage.SHAREABLE:
                raise SystemExit(f"rcx: dataset {e['ref']} is '{e['classification']}'; rcx never shares it with "
                                 "another account")
            email = config.account(acct).email
            if config.shared_primary_storage():
                e["share"] = "primary-drive"
                lines.append(f"   read by the {acct} runtime straight from the primary Drive (primary's short-lived "
                             "token) or uploaded from this laptop, sha256-verified; nothing is shared with "
                             f"{email}")
            elif _relay_planned():
                e["share"] = "relay"
                lines.append(f"   uploaded from this laptop straight to the {acct} runtime (sha256-verified); "
                             f"nothing in the primary Drive is shared with {email}")
            elif gdrive.ready(primary) and gdrive.ready(acct):
                e["share"] = "drive-api"
                lines.append(f"   shares {e['ref']} READ-ONLY with {email}: that one dataset version folder only, "
                             f"plus a shortcut in its My Drive/{config.account(primary).drive_root}-shared")
            elif not dry_run:
                e["share"] = "manual"
                shared, why = storage.datasets_shared()
                if shared is False:
                    raise SystemExit(
                        f"rcx: {why}. Nothing was provisioned.\n  rcx shares datasets itself once Drive API access is "
                        f"set up (one time per account): `rcx drive setup ACCOUNT --client-json FILE` and "
                        f"`rcx drive login ACCOUNT` for {primary} and {acct} (docs/RUNBOOK.md section 5).")
                lines.append(f"   {email} reads it through a share you set up manually")
        plan.append(e)
    return plan, lines


def _relay_planned() -> bool:
    """Jobs approved without a human (mode auto) never wait for Drive consent: they use the laptop relay."""
    return approval.auto_mode() and _unattended_drive() == "relay"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _unattended_drive() -> str:
    """What a grant-approved (unattended) job does about Google's per-runtime Drive consent:
    'relay' (default) = wait briefly for a click, then run without the mount and keep durability through the
    laptop relay; 'wait' = require Drive like an attended job."""
    return str((config.load().get("autonomy") or {}).get("unattended_drive", "relay"))


def run_folder_names(repo: str, experiment: str | None, job_id: str) -> list[str]:
    """A job's run folder in the ONE durable storage (the primary's My Drive), whichever account computed it:
    <primary drive_root>/runs/<repo>/<experiment>/<job id>."""
    return [config.account(config.storage_account()).drive_root, "runs", storage.slug(Path(repo).name),
            storage.slug(experiment or "default"), job_id]


def primary_vm_run_dir(repo: str, experiment: str | None, job_id: str) -> str:
    """The run folder as a primary runtime with a Drive mount sees it (the canonical durable location)."""
    return f"{paths.VM_DRIVE}/MyDrive/" + "/".join(run_folder_names(repo, experiment, job_id))


def _drive_run_dir(account: str, repo: str, experiment: str | None, job_id: str, use_drive: bool) -> str | None:
    """Where a runtime of `account` writes through a Drive MOUNT (which is always that account's OWN My Drive).
    With shared primary storage only primary runtimes mount Drive: a non-primary mount would put checkpoints
    into another account's (small) Drive instead of the primary's. Those runtimes use the Drive API with the
    primary's token instead (laptop relay as the last resort)."""
    acct = config.account(account)
    if not use_drive or not acct.drive_root:
        return None
    if account != config.storage_account() and config.shared_primary_storage():
        return None
    return (f"{paths.VM_DRIVE}/MyDrive/{acct.drive_root}/runs/{storage.slug(Path(repo).name)}/"
            f"{storage.slug(experiment or 'default')}/{job_id}")


def _write_remote_job(j: dict, requirements: str | None) -> None:
    spec: JobSpec = j["spec"]
    remote_dir = f"{REMOTE_ROOT}/{j['id']}"
    drive_run_dir = _drive_run_dir(j["account"], str(snapshot.repo_root(spec.repo)), spec.experiment, j["id"],
                                   spec.use_drive)
    datasets = []
    for name in spec.datasets:
        ds = storage.dataset_for_job(name, j["account"])
        datasets.append(ds)
    tar = j["dir"] / "snapshot.tar.gz"
    up = j["dir"] / "upload"
    up.mkdir(exist_ok=True)
    part = 24 * 1024 * 1024
    parts, snap_hasher = [], hashlib.sha256()
    with open(tar, "rb") as f:
        i = 0
        while True:
            chunk = f.read(part)
            if not chunk and i > 0:
                break
            name = f"snapshot.tar.gz.{i:03d}"
            (up / name).write_bytes(chunk)
            snap_hasher.update(chunk)
            parts.append(name)
            i += 1
            if not chunk:
                break
    b = config.budget()
    stcfg = config.load().get("storage") or {}
    max_fetch_mb = spec.max_fetch_mb if spec.max_fetch_mb is not None else float(stcfg.get("max_fetch_mb", 0))
    verify_max_gb = float(stcfg.get("verify_max_gb", 20))
    accel_u = str(j["decision"].accelerator or "").upper()
    needs_cuda = (bool(spec.needs_cuda) if spec.needs_cuda is not None
                  else (bool(j["decision"].scan.get("cuda_only")) and accel_u not in ("CPU", "NONE", "V5E1", "V6E1")))
    job = {
        "job_id": j["id"], "remote_dir": remote_dir, "snapshot_parts": parts,
        "snapshot_sha256": snap_hasher.hexdigest(), "snapshot_hash": j["snap_hash"],
        "runs": [{k: v for k, v in r.items() if k != "argv"} for r in spec.runs],
        "env_mode": spec.env_mode, "keep_frameworks": spec.keep_frameworks,
        "requirements": requirements, "setup": spec.setup, "datasets": datasets,
        "resume_from": spec.resume_from, "drive_run_dir": drive_run_dir, "require_drive": spec.require_drive,
        "max_hours": j["hours"], "grace_s": 120, "sync_minutes": float(b["checkpoint_sync_minutes"]),
        "heartbeat_s": 30, "fetch_checkpoints": spec.fetch_checkpoints, "max_fetch_mb": max_fetch_mb,
        "verify_drive_max_gb": verify_max_gb, "verify_dataset_max_gb": verify_max_gb, "part_mb": 24,
        "relay": bool(spec.use_drive),
        "stop_on_failure": spec.stop_on_failure, "accelerator": j["decision"].accelerator,
        "needs_cuda": needs_cuda,
        "data_root": f"{paths.VM_CONTENT}/rcx-data", "drive_mount": paths.VM_DRIVE,
        "stage_hf_cache": f"{storage.vm_root(j['account'])}/hf-cache/hub" if spec.stage_hf_cache else None,
        "persist_hf_cache": f"{storage.vm_root(j['account'])}/hf-cache/hub" if spec.persist_hf_cache else None,
    }
    util.write_text(up / "job.json", json.dumps(job, indent=1))
    shutil.copy2(paths.REMOTE_SRC / "runner.py", up / "runner.py")
    if (j["dir"] / "manifest.json").exists():  # snapshot provenance travels with the run (Drive _rcx/)
        shutil.copy2(j["dir"] / "manifest.json", up / "manifest.json")
    util.write_text(up / "launcher.py", LAUNCHER.format(remote_dir=remote_dir))
    util.write_text(j["dir"] / "remote_job.json", json.dumps(job, indent=1))


LAUNCHER = """# @title research-compute runner
import subprocess, sys
_d = "{remote_dir}"
_p = subprocess.Popen([sys.executable, _d + "/runner.py", _d + "/job.json"], start_new_session=True,
                      stdout=open(_d + "/runner.out", "ab"), stderr=subprocess.STDOUT)
print("RCX_RUNNER_PID", _p.pid, flush=True)
while True:
    try:
        _rc = _p.wait()
        break
    except KeyboardInterrupt:
        open(_d + "/STOP", "w").write("kernel interrupt")
print("RCX_RUNNER_EXIT", _rc, flush=True)
"""


def _stage_secrets(jd: Path, names: list[str]) -> None:
    lines = []
    for n in names:
        v = os.environ.get(n)
        if v is None:
            raise SystemExit(f"rcx: --secret-env {n} is not set in your environment")
        if "\n" in v:
            raise SystemExit(f"rcx: --secret-env {n} contains a newline")
        lines.append(f"{n}={v}")
    p = jd / "upload" / ".secrets.env"
    p.parent.mkdir(exist_ok=True)
    util.write_private(p, "\n".join(lines) + "\n")


def engine_lock_held(job_id: str) -> bool:
    """Return True iff a live Engine process currently holds `runs/<job_id>/engine.lock`."""
    lock_path = paths.RUNS / job_id / "engine.lock"
    if not lock_path.exists():
        return False
    try:
        with open(lock_path, "a") as lf:
            if not host.lock(lf, blocking=False):
                return True
            host.unlock(lf)
            return False
    except OSError:
        return False


def engine_alive(job: dict) -> bool:
    """Is this job's engine running on THIS machine? The engine lock (released by the OS when the process dies) is
    proof; the recorded pid only bridges the moment before the engine takes it, and counts only while it is still the
    same process (start time), so a reused pid never passes for an engine."""
    if engine_lock_held(job["id"]):
        return True
    pid = job.get("pid")
    if not host.pid_alive(pid):
        return False
    rec = util.read_json(paths.RUNS / job["id"] / "engine.pid.json", None)
    if not rec or rec.get("pid") != pid or not rec.get("started"):
        return True
    now_started = host.process_started(pid)
    return now_started is None or abs(now_started - float(rec["started"])) < 3


def spawn_engine(job_id: str) -> int:
    why = hostid.foreign_state()
    if why:
        raise SystemExit(f"rcx: {why}")
    log = paths.RUNS / job_id / "engine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        pid = host.spawn_detached([*paths.RCX_CMD, "_execute", job_id], env=dict(os.environ), stdout=f)
    util.write_json(log.with_name("engine.pid.json"), {"pid": pid, "started": host.process_started(pid)})
    ledger.update_job(job_id, pid=pid)
    return pid


# ---------------------------------------------------------------- engine ----

class Engine:
    def __init__(self, job_id: str):
        job = ledger.get_job(job_id)
        if not job:
            raise SystemExit(f"rcx: unknown job {job_id}")
        self.job = job
        self.id = job["id"]
        self.acct = job["account"]
        self.session = job["session"]
        self.dir = paths.RUNS / self.id
        self.remote = f"{REMOTE_ROOT}/{self.id}"
        self.result = job.get("result") or {}
        self.spec = job["spec"]
        self.rate = None
        self._verified_accts: dict[str, float] = {}

    def log(self, msg: str, level: str = "info") -> None:
        safe = util.redact_secrets(msg)
        line = f"{time.strftime('%H:%M:%S')} {safe}"
        print(line, flush=True)
        ledger.event("engine", safe, level=level, job_id=self.id, account=self.acct)

    def phase(self, name: str, state: str | None = None, **extra) -> None:
        self.result.update(phase=name, **extra)
        self.result.setdefault("timeline", {}).setdefault(name, time.time())
        fields = {"result": self.result}
        if state:
            fields["state"] = state
        ledger.update_job(self.id, **fields)

    # -- steps --
    def _refuse(self, why: str) -> bool:
        self.log(f"{why}. Nothing was provisioned.", "error")
        self.phase("refused", "refused", error=why)
        util.notify("rcx: job not started", f"{self.id}: {why[:150]}")
        return False

    def prepare_datasets(self) -> bool:
        """Before any GPU exists: the primary's cloud copy of every dataset must be complete and identical
        (sha256 as Google reports it), and a secondary account gets read-only access to exactly those
        dataset versions, verified from its own side."""
        from rcx import gdrive

        refs = self.spec.get("datasets") or []
        if not refs:
            return True
        self.phase("datasets")
        primary = config.primary_account()
        wait_s = float((config.load().get("storage") or {}).get("dataset_sync_wait_minutes", 30)) * 60
        deadline = time.time() + wait_s
        out = {}
        shared = self.acct != primary and config.shared_primary_storage()
        for ref in refs:
            if self._relay() or shared:
                # No Drive mount on this runtime: it pulls the primary's verified cloud copy through the Drive API
                # when that copy is complete, otherwise the laptop uploads the registered files.
                d = storage.dataset_resolve(ref)
                base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
                missing = [f["path"] for f in d["files"] or [] if not (base / f["path"]).is_file()]
                if missing and self._may_use_primary_drive():
                    # Not on this machine (Drive API storage, or registered elsewhere): the runtime pulls it from
                    # Google Drive, provided Google holds every file with the registered SHA-256.
                    st = storage.cloud_copy_state(ref)
                    if st.get("ok") and st.get("folder_id"):
                        self.log(f"dataset {ref}: {st['verified']} file(s) verified on Google Drive; the runtime pulls "
                                 "them through the Drive API")
                        out[ref] = {"cloud": {k: st.get(k) for k in ("verified", "files", "method", "folder_id")}}
                        continue
                if missing or not d["files"]:
                    return self._refuse(f"dataset {ref}: local copy incomplete ({missing[:3]})")
                self.log(f"dataset {ref}: {len(d['files'])} file(s) will be uploaded from this laptop and "
                         "sha256-verified on the runtime (no Drive needed)")
                out[ref] = {"relay": {"files": len(d["files"])}}
                continue
            while True:
                st = storage.cloud_copy_state(ref)
                if st.get("ok"):
                    break
                if st.get("mismatched") or (st.get("error") and not st.get("pending")):
                    return self._refuse(f"dataset {ref}: primary cloud copy not usable: "
                                        f"{st.get('error') or 'mismatched ' + ', '.join(st['mismatched'][:3])}")
                if self._stop_requested():
                    self.log("stopped while waiting for the dataset upload; nothing was allocated")
                    self.phase("stopped", "stopped")
                    return False
                if time.time() > deadline:
                    return self._refuse(f"dataset {ref}: not fully on Google Drive after {wait_s / 60:.0f} min "
                                        f"({len(st['pending'])} pending, {len(st['missing'])} missing)")
                self.log(f"dataset {ref}: waiting for the Google Drive upload ({len(st['pending'])} pending, "
                         f"{len(st['missing'])} missing; {st.get('method')})")
                time.sleep(15)
            self.log(f"dataset {ref}: primary cloud copy verified ({st['verified']}/{st['files']} file(s), "
                     f"{st['method']})")
            out[ref] = {"cloud": {k: st.get(k) for k in ("verified", "files", "method", "folder_id")}}
            api = self.acct != primary and gdrive.ready(primary) and gdrive.ready(self.acct)
            if self.acct != primary and (self.spec.get("dataset_share") or {}).get(ref) == "drive-api" and not api:
                return self._refuse(f"dataset {ref}: Drive API access for {primary}/{self.acct} was available at "
                                    "approval but is not now (keychain locked or token revoked: `rcx drive status`)")
            if api:
                d = storage.dataset_resolve(ref)
                try:
                    rec = gdrive.ensure_shared(d["name"], d["version"], self.acct, d["files"], d["classification"])
                except gdrive.DriveError as e:
                    return self._refuse(f"dataset {ref}: giving {self.acct} read-only access failed: {e}")
                storage.record_share(d["name"], d["version"], self.acct, rec)
                view = rec["secondary_view"]
                if not rec["ok"]:
                    return self._refuse(f"dataset {ref}: {rec['email']} cannot read it yet (download allowed: "
                                        f"{rec['secondary_can_download']}, role {rec['role']}, missing "
                                        f"{view['missing'][:3]}, mismatched {view['mismatched'][:3]}, unexpected "
                                        f"{view['extra'][:3]})")
                self.log(f"dataset {ref}: read-only access for {rec['email']} "
                         f"{'granted' if rec['permission_created'] else 'already in place'} (role {rec['role']}); "
                         f"{'created ' + ', '.join(rec['created']) if rec['created'] else 'shortcut reused'} at "
                         f"{rec['runtime_path']}; {rec['email']} sees {view['verified']}/{view['files']} file(s) "
                         "with matching sha256")
                if rec.get("broader_access"):
                    self.log(f"dataset {ref}: NOTE {rec['email']} reaches it through a share of a parent folder "
                             "made outside rcx, so it can read more than this dataset", "warn")
                if rec["public_exposure"]:
                    self.log(f"dataset {ref}: NOTE the folder also has {rec['public_exposure']} sharing that rcx "
                             "did not create", "warn")
                out[ref]["share"] = {k: rec.get(k) for k in ("email", "role", "permission_created", "created",
                                                             "runtime_path", "ok")}
        self.result["datasets"] = out
        ledger.update_job(self.id, result=self.result)
        return True

    def _accelerator_order(self) -> list[str]:
        return try_order(self.acct, self.job["accelerator"], self.spec.get("fallback_accelerators") or [],
                         self.spec.get("auto_fallbacks") or [],
                         auto=str(self.spec.get("accelerator") or "auto").lower() == "auto")

    def _candidate_accounts(self) -> list[str]:
        """Ordered list of candidate accounts for provisioning.

        When `--account` is explicitly pinned or `[scheduling] allow_account_failover` is false,
        returns strictly `[self.acct]`. Otherwise returns `[self.acct]` followed by all other
        configured enabled failover accounts (respecting any authorized_accounts or grant scope).
        """
        if self.spec.get("account") or not config.allow_account_failover():
            return [self.acct]
        enabled = config.enabled_accounts()
        configured = self.spec.get("failover_accounts") or self.spec.get("authorized_accounts") or list(enabled.keys())
        pool = [a for a in dict.fromkeys([self.acct, *configured]) if a in enabled]
        appr = self.job.get("approval") or {}
        if appr.get("method") == "grant":
            allowed_accts = approval.grant_accounts(appr.get("grant"))
            if allowed_accts is not None:
                pool = [a for a in pool if a in allowed_accts]
        primary = config.primary_account()
        if any(a != primary for a in pool) and self._has_unshareable_data():
            pool = [a for a in pool if a == primary]   # such data never goes to another account's runtime
        return pool or [self.acct]

    def _has_unshareable_data(self) -> bool:
        for ref in self.spec.get("datasets") or []:
            try:
                if storage.dataset_resolve(ref)["classification"] not in storage.SHAREABLE:
                    return True
            except (SystemExit, Exception):
                return True     # unknown classification: be conservative
        return False

    def _switch_account(self, new_acct: str, *, reason: str) -> None:
        """Seamlessly switch this job to a failover account that granted allocation, updating
        ledger attribution, remote job paths, and dataset/Drive settings. Storage stays the primary Drive
        (ADR-007); with `drive_api_all_accounts = false` the new runtime gets no primary token (legacy isolation)."""
        old_acct = self.acct
        if new_acct == old_acct:
            return
        self.acct = new_acct
        self.job["account"] = new_acct
        new_max = float(config.effective_budget(new_acct)["max_job_cu"] or 0)
        if new_max and float(self.job.get("budget_cu") or 0) > new_max:
            self.job["budget_cu"] = new_max          # the per-job cap of the account that pays
            ledger.update_job(self.id, budget_cu=new_max)
        ledger.update_job(self.id, account=new_acct)
        ev_rec = {"from": old_acct, "to": new_acct, "reason": reason, "ts": time.time()}
        self.result["account_failover"] = ev_rec
        self.result.setdefault("failover_history", []).append(ev_rec)
        ledger.update_job(self.id, result=self.result)
        ledger.event("failover", f"switched account {old_acct} -> {new_acct}: {reason}",
                     job_id=self.id, account=new_acct, data=ev_rec)
        self.log(f"switched account {old_acct} -> {new_acct} ({reason})")

        # Rewrite remote job config with the winning account's Drive/dataset paths before upload.
        use_drive = bool(self.spec.get("use_drive", True))
        drive_run_dir = _drive_run_dir(new_acct, self.job["repo"], self.spec.get("experiment"), self.id, use_drive)
        datasets = [storage.dataset_for_job(name, new_acct) for name in (self.spec.get("datasets") or [])]
        primary = config.primary_account()
        force_relay = False
        if new_acct != primary and config.shared_primary_storage():
            # Shared primary storage: no mount on this runtime, so durability comes from the Drive API with the
            # primary's token (or the laptop relay if that is unavailable), never from a required mount.
            force_relay = True
        elif datasets and new_acct != primary and not self._relay():
            from rcx import gdrive
            if gdrive.ready(primary) and gdrive.ready(new_acct):
                if not self.prepare_datasets():
                    force_relay = True
            else:
                # Legacy isolation without Drive API shares: fall back to the laptop relay so the job
                # stages sha256-verified datasets cleanly without failing.
                force_relay = True
        for path in (self.dir / "upload" / "job.json", self.dir / "remote_job.json"):
            if not path.exists():
                continue
            jcfg = json.loads(path.read_text())
            jcfg["drive_run_dir"] = drive_run_dir
            jcfg["datasets"] = datasets
            jcfg["stage_hf_cache"] = f"{storage.vm_root(new_acct)}/hf-cache/hub" if self.spec.get("stage_hf_cache") else None
            jcfg["persist_hf_cache"] = f"{storage.vm_root(new_acct)}/hf-cache/hub" if self.spec.get("persist_hf_cache") else None
            if force_relay:
                jcfg["require_drive"] = False
            util.write_json(path, jcfg)

    def _allocate_round(self, tries: list[str], hours: float):
        """One pass over acceptable accelerators and candidate accounts, picking the first
        authorized account that grants allocation.

        Returns:
          ('ok', acc, before, after)
          ('refused', None, None, None)      -> policy / auth / restricted / insufficient CU across all candidates
          ('busy', None, None, None)         -> retryable transient capacity, concurrency, rate limit, network
          ('ambiguous', None, None, None)    -> ambiguous provider error (bounded retries)
          ('none', None, None, None)         -> non-retryable allocation failure across all candidates
        """
        retryable = False
        ambiguous_only = False
        attempted = False
        self._round_reasons = []
        self._round_failures: list[failures.ClassifiedFailure] = []

        acct_pool = self._candidate_accounts()
        multi_acct = len(acct_pool) > 1
        skipped_accts: set[str] = set()
        hard_refusals = 0
        failover_notes: list[str] = []

        for acc in tries:
            for cand_acct in acct_pool:
                if cand_acct in skipped_accts:
                    continue
                acct_cfg = config.account(cand_acct)
                if not acct_cfg.enabled:
                    skipped_accts.add(cand_acct)
                    continue
                prov = provider.provider_for_account(cand_acct)
                eff = config.effective_budget(cand_acct)
                acct_max_conc = int(eff["max_concurrent_per_account"])

                # Skip accounts whose account-wide circuit breaker is open for auth/restriction.
                acct_brk = failures.breaker_status(cand_acct, None)
                if acct_brk["state"] == "open" and acct_brk.get("last_failure_kind") in (
                    failures.FailureKind.ACCOUNT_RESTRICTED.value,
                    failures.FailureKind.AUTH_FAILURE.value,
                ):
                    why = (f"account {cand_acct!r} circuit breaker open ({acct_brk['last_failure_kind']}; "
                           f"{acct_brk['cooldown_remaining_s']:.0f}s remaining): {acct_brk.get('last_failure_detail') or ''}")
                    self._round_reasons.append(why)
                    self.result["failure_classification"] = {
                        "kind": acct_brk["last_failure_kind"], "retryable": False,
                        "summary": why, "action_hint": f"Inspect `rcx accounts status` / `rcx auth status` for {cand_acct}.",
                    }
                    hard_refusals += 1
                    skipped_accts.add(cand_acct)
                    failover_notes.append(f"{cand_acct}: {acct_brk['last_failure_kind']}")
                    continue

                # Verify failover account credentials before attempting allocation on a different account
                # (cached per-engine for 15 min so long capacity waits don't spawn `colab whoami` every round).
                if cand_acct != self.acct and (time.time() - self._verified_accts.get(cand_acct, 0.0) > 900.0):
                    v = accounts.verify(cand_acct, live=True)
                    if not v["ok"]:
                        cf_v = failures.classify(
                            v["reason"] or "account verification failed",
                            provider=prov.capabilities().name, account=cand_acct, accelerator=acc,
                            provider_allows_failover=prov.capabilities().supports_cross_account_failover,
                        )
                        why = f"{cand_acct} not usable: {v['reason']}"
                        self._round_reasons.append(why)
                        self.log(f"skipping failover account {cand_acct} [{cf_v.kind.value}]: {v['reason']}", "warn")
                        if cf_v.retryable:
                            retryable = True
                        else:
                            hard_refusals += 1
                        skipped_accts.add(cand_acct)
                        continue
                    self._verified_accts[cand_acct] = time.time()

                with util.provision_lock(cand_acct):
                    try:
                        before = budget.balance(cand_acct, max_age_s=0)
                    except colabcli.ColabError as e:
                        cf = failures.classify(
                            str(e), provider=prov.capabilities().name, account=cand_acct, accelerator=acc,
                            provider_allows_failover=prov.capabilities().supports_cross_account_failover,
                        )
                        self._round_failures.append(cf)
                        self._round_reasons.append(f"{cand_acct}/{acc}: {cf.summary}")
                        self.result["failure_classification"] = cf.to_dict()
                        failures.record_breaker_failure(cand_acct, acc, cf)
                        self.log(f"{acc} balance probe failed on {cand_acct} [{cf.kind.value}]: {cf.summary}", "warn")
                        skipped_accts.add(cand_acct)
                        failover_notes.append(f"{cand_acct}: {cf.kind.value}")
                        if cf.retryable:
                            retryable = True
                        else:
                            hard_refusals += 1
                        continue

                    chk, est_cu, _ = budget.check_job(
                        cand_acct, acc, hours, budget_cu=float(self.job["budget_cu"]),
                        usage=before, exclude_job_id=self.id,
                    )
                    if not chk.ok:
                        reason = f"{acc} refused on {cand_acct} at allocation time: {'; '.join(chk.violations)}"
                        self._round_reasons.append(reason)
                        self.log(reason, "warn")
                        if any("already active" in v or "global concurrency" in v for v in chk.violations):
                            cf = failures.classify(
                                reason, provider=prov.capabilities().name, account=cand_acct,
                                accelerator=acc, active_assignments=before.assignments,
                                max_concurrent=acct_max_conc,
                                provider_allows_failover=prov.capabilities().supports_cross_account_failover,
                            )
                            self._round_failures.append(cf)
                            self.result["failure_classification"] = cf.to_dict()
                            retryable = True
                            skipped_accts.add(cand_acct)
                            failover_notes.append(f"{cand_acct}: concurrency")
                        elif any("balance" in v or "reserve" in v or "monthly" in v or "disabled" in v for v in chk.violations):
                            hard_refusals += 1
                            skipped_accts.add(cand_acct)
                            failover_notes.append(f"{cand_acct}: budget")
                        continue

                    # Acquire an atomic SQLite reservation before invoking the provider allocation API.
                    ok_res, _res_row, res_err = queue_mgr.acquire_reservation(
                        self.id, cand_acct, acc, est_cu,
                        provider_balance=before.balance,
                        provider_assignments=before.assignments,
                        max_concurrent=acct_max_conc,
                        reserve_cu=float(eff["reserve_cu"]),
                        monthly_cap=float(eff.get("account_monthly_cap") or 0.0),
                        month_est_cu=ledger.estimated_month_cu(cand_acct),
                    )
                    if not ok_res:
                        reason = f"{acc} reservation refused on {cand_acct}: {res_err}"
                        self._round_reasons.append(reason)
                        self.log(reason, "warn")
                        if res_err and ("already active" in res_err or "concurrency" in res_err):
                            retryable = True
                            skipped_accts.add(cand_acct)
                            failover_notes.append(f"{cand_acct}: concurrency")
                        else:
                            skipped_accts.add(cand_acct)
                        continue

                    attempted = True
                    self.log(f"provisioning {acc} on {cand_acct} ...")
                    alloc_kw: dict[str, Any] = {
                        "high_mem": bool(self.spec.get("high_mem")),
                        "timeout": 900,
                        "active_assignments": before.assignments,
                        "max_concurrent": acct_max_conc,
                    }
                    if isinstance(prov, provider.ColabProvider):
                        alloc_kw["has_fallbacks"] = len(tries) > 1
                    alloc = prov.allocate(cand_acct, self.session, acc, **alloc_kw)
                    if alloc.ok:
                        if cand_acct != self.acct:
                            why_sw = ("; ".join(failover_notes[-3:]) if failover_notes
                                      else f"first available account for {acc}")
                            self._switch_account(cand_acct, reason=why_sw)
                        if getattr(alloc, "high_mem_used", False) and not self.spec.get("high_mem"):
                            self.result["high_mem_fallback"] = True
                            self.log(f"allocated {acc} (High-RAM shape fallback via {alloc.api_mode}) on {self.acct}")
                        if getattr(alloc, "api_mode", None):
                            self.result["api_mode"] = alloc.api_mode
                        if getattr(alloc, "runtime_name", None):
                            self.result["runtime_name"] = alloc.runtime_name
                        # Record endpoint & open runtime in the ledger IMMEDIATELY after provider allocation
                        # so neither a subsequent transient `usage()` failure nor a concurrent reaper run
                        # can ever leak or misclassify this brand-new runtime.
                        self.endpoint = alloc.endpoint or colabcli.session_endpoint(self.acct, self.session)
                        if self.endpoint:
                            self.result["endpoint"] = self.endpoint
                        ledger.runtime_started(
                            self.acct, self.session, acc, self.id, "rcx-job", endpoint=self.endpoint,
                        )
                        ledger.update_job(self.id, result=self.result)
                        ledger.record_availability(self.acct, acc, True, "reconciled" if alloc.reconciled else alloc.api_mode)
                        failures.record_breaker_success(self.acct, acc)
                        failures.cache_availability(self.acct, acc, status="available", detail="allocated")
                        self.result.pop("failure_classification", None)
                        if acc != self.job["accelerator"]:
                            self.log(f"using {acc} instead of {self.job['accelerator']} on {self.acct}")
                            ledger.update_job(self.id, accelerator=acc)
                            self.job["accelerator"] = acc
                        try:
                            after = colabcli.usage(self.acct)
                            ledger.record_usage(self.acct, after.balance, after.rate_hourly, after.assignments)
                        except colabcli.ColabError as e:
                            self.log(f"post-allocation usage probe failed ({e}); continuing with observed/seed rate", "warn")
                            after = before
                        return "ok", acc, before, after

                    # Allocation failed: release pending reservation immediately and classify the failure.
                    queue_mgr.release_reservation(self.id, state="released")
                    cf = alloc.failure or failures.classify(
                        alloc.raw_output, provider=prov.capabilities().name, account=cand_acct,
                        accelerator=acc, active_assignments=before.assignments, max_concurrent=acct_max_conc,
                        provider_allows_failover=prov.capabilities().supports_cross_account_failover,
                        has_prior_success=failures.has_prior_success(cand_acct),
                    )
                    self._round_failures.append(cf)
                    self.result["failure_classification"] = cf.to_dict()
                    ledger.record_availability(cand_acct, acc, False, f"[{cf.kind.value}] {cf.raw_detail}")
                    failures.record_breaker_failure(cand_acct, acc, cf)
                    failures.cache_availability(cand_acct, acc, status="unavailable",
                                                failure_kind=cf.kind.value, detail=cf.summary)
                    self._round_reasons.append(f"{cand_acct}/{acc}: {cf.summary}")
                    self.log(f"{acc} allocation failed on {cand_acct} [{cf.kind.value}]: {cf.summary}", "warn")
                    failover_notes.append(f"{cand_acct}/{acc}: {cf.kind.value}")

                    if cf.kind == failures.FailureKind.PERMANENT_CONFIG:
                        self._refuse(f"{cf.summary}. {cf.action_hint}")
                        return "refused", None, None, None

                    if cf.kind in (
                        failures.FailureKind.AUTH_FAILURE,
                        failures.FailureKind.ACCOUNT_RESTRICTED,
                        failures.FailureKind.INSUFFICIENT_CU,
                    ):
                        hard_refusals += 1
                        skipped_accts.add(cand_acct)
                        if not multi_acct or not cf.allow_provider_failover:
                            self._refuse(f"{cf.summary}. {cf.action_hint}")
                            return "refused", None, None, None
                        self.log(f"failing over past {cand_acct} ({cf.kind.value}) to next enabled account ...")
                        continue

                    if cf.kind in (failures.FailureKind.RATE_LIMITED, failures.FailureKind.CONCURRENCY_LIMIT):
                        retryable = True
                        skipped_accts.add(cand_acct)
                        if multi_acct and cf.allow_provider_failover:
                            self.log(f"{cand_acct} hit {cf.kind.value}; trying next enabled account ...")
                        continue

                    if cf.kind == failures.FailureKind.AMBIGUOUS_PROVIDER:
                        if cf.retryable:
                            ambiguous_only = True
                    elif cf.retryable:
                        retryable = True

                    if not cf.allow_same_account_fallback:
                        skipped_accts.add(cand_acct)
                    idx_acct = acct_pool.index(cand_acct)
                    remaining_accts = [a for a in acct_pool[idx_acct + 1:] if a not in skipped_accts]
                    if remaining_accts and cf.allow_provider_failover:
                        self.log(f"{acc} failed on {cand_acct} [{cf.kind.value}]; trying next enabled account "
                                 f"({remaining_accts[0]}) ...")

        if retryable:
            return "busy", None, None, None
        if ambiguous_only:
            return "ambiguous", None, None, None
        if not attempted or hard_refusals >= len(acct_pool):
            self._refuse("; ".join(dict.fromkeys(self._round_reasons)))
            return "refused", None, None, None
        return "none", None, None, None

    def _try_adopt_runtime(self, tries: list[str], hours: float):
        """Adopt an explicitly requested existing live server runtime (e.g. connected in Colab Web UI).

        Only runs when the user opted in via `--adopt` / `--endpoint` or `rcx adopt JOB`.
        Never touches runtimes owned by another RCX session or ledger entry.
        """
        fresh = ledger.get_job(self.id) or {}
        fresh_res = fresh.get("result") or {}
        adopt_req = fresh_res.get("adopt_request")
        spec_ep = self.spec.get("adopt_endpoint")
        spec_adopt = bool(self.spec.get("adopt_existing") or spec_ep)
        if not adopt_req and not spec_adopt:
            return None

        if adopt_req:
            cand_accts = [str(adopt_req["account"])] if adopt_req.get("account") else self._candidate_accounts()
            target_ep = adopt_req.get("endpoint")
            want_accs = [str(adopt_req["accelerator"]).upper()] if adopt_req.get("accelerator") else list(tries)
            # Consume one-shot request so a missing endpoint doesn't spin-loop.
            self.result.pop("adopt_request", None)
            ledger.clear_result_key(self.id, "adopt_request")
        else:
            cand_accts = self._candidate_accounts()
            target_ep = spec_ep
            want_accs = list(tries)

        high_mem = bool(self.spec.get("high_mem"))
        for cand_acct in cand_accts:
            acct_cfg = config.account(cand_acct)
            if not acct_cfg.enabled:
                continue
            with util.provision_lock(cand_acct):
                owned_eps = {
                    r["endpoint"] for r in ledger.open_runtimes(cand_acct)
                    if r["endpoint"] and r["job_id"] != self.id
                }
                # Probe candidate assignments before budget check.
                try:
                    live_sessions = colabcli.sessions(cand_acct)
                except colabcli.ColabError as e:
                    self.log(f"adopt probe failed on {cand_acct}: {e}", "warn")
                    continue
                chosen = None
                chosen_acc = None
                for a in live_sessions:
                    if a.endpoint in owned_eps:
                        continue
                    acc_a = colabcli.hardware_to_accelerator(a.hardware)
                    if target_ep:
                        if a.endpoint != target_ep:
                            continue
                        if want_accs and acc_a not in [x.upper() for x in want_accs]:
                            self.log(f"cannot adopt {a.endpoint} on {cand_acct}: hardware {acc_a} not in {want_accs}", "warn")
                            continue
                        chosen, chosen_acc = a, acc_a
                        break
                    if a.name != "?":
                        continue
                    if acc_a not in [x.upper() for x in want_accs]:
                        continue
                    if high_mem and acc_a in ("CPU", "T4", "A100") and "HIGH" not in (a.shape or "").upper():
                        continue
                    chosen, chosen_acc = a, acc_a
                    break
                if chosen is None or chosen_acc is None:
                    continue

                try:
                    before = budget.balance(cand_acct, max_age_s=0)
                except colabcli.ColabError as e:
                    self.log(f"adopt balance probe failed on {cand_acct}: {e}", "warn")
                    continue
                eff = config.effective_budget(cand_acct)
                chk, est_cu, _ = budget.check_job(
                    cand_acct, chosen_acc, hours, budget_cu=float(self.job["budget_cu"]),
                    usage=before, exclude_job_id=self.id, adopting_existing=True,
                )
                if not chk.ok:
                    self.log(f"cannot adopt {chosen.endpoint} ({chosen_acc}) on {cand_acct}: "
                             f"{'; '.join(chk.violations)}", "warn")
                    continue
                ok_res, _res_row, res_err = queue_mgr.acquire_reservation(
                    self.id, cand_acct, chosen_acc, est_cu,
                    provider_balance=before.balance,
                    provider_assignments=max(0, before.assignments - 1),
                    max_concurrent=int(eff["max_concurrent_per_account"]),
                    reserve_cu=float(eff["reserve_cu"]),
                    monthly_cap=float(eff.get("account_monthly_cap") or 0.0),
                    month_est_cu=ledger.estimated_month_cu(cand_acct),
                )
                if not ok_res:
                    self.log(f"adopt reservation refused on {cand_acct}: {res_err}", "warn")
                    continue
                try:
                    adopted = colabcli.adopt_assignment(
                        cand_acct, self.session, endpoint=chosen.endpoint,
                        accelerator=chosen_acc, high_mem=high_mem, exclude_endpoints=owned_eps,
                    )
                except colabcli.ColabError as e:
                    queue_mgr.release_reservation(self.id, state="released")
                    self.log(f"adopting {chosen.endpoint} on {cand_acct} failed: {e}", "warn")
                    continue
                if not adopted.get("adopted"):
                    queue_mgr.release_reservation(self.id, state="released")
                    self.log(f"adopting {chosen.endpoint} on {cand_acct} declined: {adopted.get('reason')}", "warn")
                    continue

                if cand_acct != self.acct:
                    self._switch_account(cand_acct, reason=f"adopted existing live runtime {chosen.endpoint}")
                self.endpoint = str(adopted["endpoint"])
                self.result["endpoint"] = self.endpoint
                self.result["adopted_endpoint"] = self.endpoint
                self.result.pop("failure_classification", None)
                ledger.runtime_started(
                    self.acct, self.session, chosen_acc, self.id, "rcx-adopted", endpoint=self.endpoint,
                )
                ledger.update_job(self.id, result=self.result)
                ledger.record_availability(self.acct, chosen_acc, True, f"adopted:{chosen.endpoint}")
                failures.record_breaker_success(self.acct, chosen_acc)
                failures.cache_availability(self.acct, chosen_acc, status="available", detail="adopted")
                if chosen_acc != self.job["accelerator"]:
                    self.log(f"using adopted {chosen_acc} runtime {chosen.endpoint} instead of "
                             f"{self.job['accelerator']} on {self.acct}")
                    ledger.update_job(self.id, accelerator=chosen_acc)
                    self.job["accelerator"] = chosen_acc
                self.log(f"adopted live {chosen_acc} runtime {chosen.endpoint} on {self.acct} as session {self.session}")
                return "ok", chosen_acc, before, before
        return None

    def _stop_requested(self) -> bool:
        return (ledger.get_job(self.id) or {}).get("state") in ("stopped", "cancelled")

    def _sleep_unless_stopped(self, seconds: float) -> bool:
        return self._wait_or_wake(seconds) != "stopped"

    def _wait_or_wake(self, seconds: float) -> str:
        """Sleep up to `seconds`, waking early on stop/cancel or an explicit `rcx adopt JOB` request."""
        end = time.time() + seconds
        while time.time() < end:
            j = ledger.get_job(self.id) or {}
            if j.get("state") in ("stopped", "cancelled"):
                return "stopped"
            if (j.get("result") or {}).get("adopt_request"):
                return "adopt"
            time.sleep(min(1.0, max(end - time.time(), 0.05)))
        j = ledger.get_job(self.id) or {}
        if j.get("state") in ("stopped", "cancelled"):
            return "stopped"
        if (j.get("result") or {}).get("adopt_request"):
            return "adopt"
        return "elapsed"

    def provision(self) -> bool:
        # Crash recovery: if a prior engine died right after `colab new` before saving phase="provisioned",
        # adopt the existing server session (checking candidate accounts) instead of allocating a duplicate.
        for cand_acct in self._candidate_accounts():
            existing_ep = colabcli.session_endpoint(cand_acct, self.session)
            if existing_ep and colabcli.endpoint_alive(cand_acct, existing_ep):
                if cand_acct != self.acct:
                    self._switch_account(cand_acct, reason="adopted live runtime after engine restart")
                self.endpoint = existing_ep
                r = budget.rate_for(self.job["accelerator"])
                self.rate = r.cu_per_hour
                queue_mgr.activate_reservation(self.id, accelerator=self.job["accelerator"],
                                               actual_cu=self.rate * float(self.job["max_hours"]))
                if not any(rt["session"] == self.session for rt in ledger.open_runtimes(self.acct)):
                    ledger.runtime_started(
                        self.acct, self.session, self.job["accelerator"], self.id, "rcx-job",
                        rate=self.rate, rate_source=r.source, endpoint=existing_ep,
                    )
                self.log(f"adopting existing runtime {self.session} on {self.acct} (endpoint {existing_ep}) after engine restart")
                self.phase("provisioned", "uploading", rate=self.rate, rate_source=r.source,
                           provisioned_at=self.result.get("provisioned_at") or time.time(), endpoint=existing_ep)
                return True
        self.phase("provisioning", "provisioning")
        hours = float(self.job["max_hours"])
        cap = config.load().get("capacity") or {}
        rcfg = config.resilience()
        wait_min = self.spec.get("capacity_wait_minutes")
        wait_min = float(cap.get("wait_minutes", 180) if wait_min is None else wait_min)
        retry_min = float(cap.get("retry_minutes", 10))
        ambig_max = max(1, int(rcfg.get("ambiguous_503_max_retries", 3)))
        started = float(self.result.get("capacity_wait_started") or time.time())   # survives engine restarts
        deadline = started + wait_min * 60
        attempt = int(self.result.get("capacity_attempts") or 0)
        ambig_attempts = int(self.result.get("ambiguous_attempts") or 0)
        while True:
            tries = self._accelerator_order()
            adopted = self._try_adopt_runtime(tries, hours)
            if adopted is not None:
                outcome, got, before, after = adopted
                break
            attempt += 1
            outcome, got, before, after = self._allocate_round(tries, hours)
            if outcome == "ok":
                break
            if self._stop_requested():
                self.log("stopped while waiting for capacity; nothing was allocated")
                queue_mgr.release_reservation(self.id, state="cancelled")
                self.phase("stopped", "stopped")
                return False
            if outcome == "refused":
                queue_mgr.release_reservation(self.id, state="released")
                return False
            if outcome == "ambiguous":
                ambig_attempts += 1
            elif outcome == "busy":
                ambig_attempts = 0      # the ambiguous budget counts consecutive ambiguous rounds only
            can_retry = (
                (outcome == "busy")
                or (outcome == "ambiguous" and ambig_attempts < ambig_max)
            )
            delay_s = failures.compute_backoff(attempt, retry_minutes=retry_min)
            # If rate-limited, respect the account cooldown when smaller than remaining deadline.
            if self._round_failures and any(f.kind == failures.FailureKind.RATE_LIMITED for f in self._round_failures):
                rl_cool = min(float(rcfg.get("rate_limit_cooldown_seconds", 600)), retry_min * 60.0 * 4.0)
                delay_s = max(delay_s, min(rl_cool, max(0.05, deadline - time.time() - 0.05)))
            if can_retry and time.time() + delay_s <= deadline:
                last_kind = self._round_failures[-1].kind.value if self._round_failures else "transient_capacity"
                retry_status = {
                    "attempt": attempt, "ambiguous_attempts": ambig_attempts,
                    "backoff_s": round(delay_s, 2), "next_try": time.time() + delay_s,
                    "deadline": deadline, "last_failure_kind": last_kind, "waiting_for": tries,
                }
                self.phase("waiting", "waiting", capacity_wait_started=started, capacity_attempts=attempt,
                           ambiguous_attempts=ambig_attempts, next_try=time.time() + delay_s,
                           waiting_for=tries, retry_status=retry_status)
                self.log(f"could not allocate {', '.join(tries)} on {self.acct} (round {attempt} [{last_kind}]: "
                         f"{'; '.join(dict.fromkeys(self._round_reasons))}); backing off {delay_s:.1f}s "
                         f"(deadline {util.iso(deadline)}). No runtime is allocated; `rcx stop {self.id}` cancels"
                         + (f" or connect in Colab Web UI and run `rcx adopt {self.id}`"
                            if last_kind in ("transient_capacity", "ambiguous_provider") else ""))
                wake = self._wait_or_wake(delay_s)
                if wake == "stopped":
                    self.log("stopped while waiting for capacity; nothing was allocated")
                    queue_mgr.release_reservation(self.id, state="cancelled")
                    self.phase("stopped", "stopped")
                    return False
                if wake == "adopt":
                    self.log("waking early to adopt requested live runtime")
                self.phase("provisioning", "provisioning")
                continue
            last = "; ".join(dict.fromkeys(self._round_reasons)) or "budget"
            hint = self._round_failures[-1].action_hint if self._round_failures else ""
            why = (f"could not allocate {', '.join(tries)} on {self.acct} after {attempt} round(s) over "
                   f"{(time.time() - started) / 60:.0f} min ({last})"
                   if outcome in ("busy", "ambiguous")
                   else f"no acceptable accelerator could be allocated ({last})")
            if hint:
                why = f"{why}. {hint}"
            queue_mgr.release_reservation(self.id, state="released")
            self.phase("unavailable", "unavailable", error=why, capacity_attempts=attempt,
                       ambiguous_attempts=ambig_attempts)
            self.log(why, "error")
            util.notify("rcx: job not started", f"{self.id}: {why[:150]}")
            return False
        self.result.pop("next_try", None)
        self.result.pop("retry_status", None)
        self.endpoint = (
            getattr(self, "endpoint", None)
            or self.result.get("adopted_endpoint")
            or self.result.get("endpoint")
            or colabcli.session_endpoint(self.acct, self.session)
        )
        delta = after.rate_hourly - before.rate_hourly
        if not self.result.get("adopted_endpoint") and after.assignments == before.assignments + 1 and delta > 0:
            self.rate, src = delta, "observed (provider burn-rate delta)"
            shape_lbl = "high" if (self.spec.get("high_mem") or self.result.get("high_mem_fallback")) else "std"
            ledger.record_rate(self.acct, self.job["accelerator"], shape_lbl,
                               delta, "provider burn-rate delta")
        else:
            r = budget.rate_for(self.job["accelerator"])
            self.rate, src = r.cu_per_hour, r.source
        projected = self.rate * hours
        queue_mgr.activate_reservation(self.id, accelerator=self.job["accelerator"], actual_cu=projected)
        rt_source = "rcx-adopted" if self.result.get("adopted_endpoint") else "rcx-job"
        if any(rt["session"] == self.session for rt in ledger.open_runtimes(self.acct)):
            ledger.runtime_update(
                self.acct, self.session, accelerator=self.job["accelerator"].upper(),
                endpoint=self.endpoint, rate_hourly=self.rate, rate_source=src,
            )
        else:
            ledger.runtime_started(self.acct, self.session, self.job["accelerator"], self.id, rt_source,
                                   rate=self.rate, rate_source=src, endpoint=self.endpoint)
        # If `rcx stop` arrived while the provider allocation call was in-flight, release immediately.
        if (ledger.get_job(self.id) or {}).get("state") in ("stopped", "cancelled"):
            self.log("stop requested while allocation was in-flight; releasing newly allocated runtime", "warn")
            self.release()
            self.phase("stopped", "stopped")
            return False
        self.phase("provisioned", "uploading", rate=self.rate, rate_source=src, provisioned_at=time.time(),
                   endpoint=self.endpoint, balance_before=before.balance)
        self.log(f"runtime {self.session} ready (endpoint {self.endpoint}); burn rate {self.rate:.2f} CU/h [{src}]")
        if projected > float(self.job["budget_cu"]) + 1e-9:
            self.log(f"measured rate projects {projected:.1f} CU > job budget {self.job['budget_cu']}; aborting",
                     "warn")
            self.release()
            self.phase("aborted", "aborted", error=f"projected {projected:.1f} CU exceeds budget")
            return False
        return True

    def upload(self) -> None:
        self.phase("uploading", "uploading")
        colabcli.mkdir_remote(self.acct, self.session, self.remote)
        up = self.dir / "upload"
        # A fallback can change the accelerator after job.json was written at submission.
        for path in (up / "job.json", self.dir / "remote_job.json"):
            job_config = json.loads(path.read_text())
            changed = False
            if job_config["accelerator"] != self.job["accelerator"]:
                job_config["accelerator"] = self.job["accelerator"]
                if self.spec.get("needs_cuda") is None and str(self.job["accelerator"]).upper() in (
                        "CPU", "NONE", "V5E1", "V6E1"):
                    job_config["needs_cuda"] = False
                changed = True
            if changed:
                util.write_json(path, job_config)
        files = sorted(p for p in up.iterdir() if p.is_file())
        for p in files:
            colabcli.upload_file(self.acct, self.session, p, f"{self.remote}/{p.name}", timeout=900, retries=3)
        secrets_file = up / ".secrets.env"
        if secrets_file.exists():
            secrets_file.unlink()
        self.log(f"uploaded {len(files)} file(s)")
        self.phase("uploaded")

    def _drive_probe(self) -> bool:
        try:
            out = colabcli.exec_code(
                self.acct, self.session,
                f"import os; print('RCX_DRIVE', os.path.isdir({paths.VM_DRIVE + '/MyDrive'!r}))",
                timeout=60, retries=2,
            )
            return "RCX_DRIVE True" in out
        except colabcli.ColabError:
            return False

    def _drivemount(self, open_browser: bool = True) -> tuple[bool, str | None]:
        """Non-interactive `colab drivemount`. Returns (mounted, consent_url_if_google_asked).
        The official CLI opens the consent page in the default browser itself; retries suppress
        that (BROWSER=true) so the human gets one tab, not one every 30 s."""
        res = colabcli.run(self.acct, ["drivemount", "-s", self.session], timeout=240,
                           env_extra=None if open_browser else {"BROWSER": "true"})
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"https://\S+", out[out.find("Authorization needed"):]) if "Authorization needed" in out \
            else None
        return self._drive_probe(), (m.group(0) if m else None)

    def mount_drive(self) -> None:
        remote_job = json.loads((self.dir / "remote_job.json").read_text())
        if not remote_job.get("drive_run_dir"):
            return
        self.log("mounting Google Drive on the runtime (non-interactive)")
        quiet = bool(self.spec.get("unattended"))
        required = remote_job.get("require_drive")
        try:
            ok, consent = self._drivemount(open_browser=not quiet)
        except (colabcli.ColabError, subprocess.TimeoutExpired) as e:
            if required:
                raise
            self.phase("drive", drive_mounted=False)
            self.log(f"optional Drive mount failed ({e}); continuing without the mount", "warn")
            return
        if ok:
            self.phase("drive", drive_mounted=True)
            self.log("Drive mounted")
            return
        email = config.account(self.acct).email
        if consent and quiet and not required:
            self.log("Google wants a browser consent click for Drive on this runtime; not asking (unattended)")
        elif consent:
            consent_file = self.dir / "drive_consent_url.txt"
            util.write_private(consent_file, consent + "\n")
            self.log(f"Google asks for Drive consent for {email} (Colab asks on every new runtime). Open the URL in "
                     f"{consent_file} while signed in as {email}; rcx retries the mount automatically.", "warn")
            util.notify("rcx: Drive consent needed", f"{self.id}: approve Drive access as {email} "
                                                     f"(URL in runs/{self.id}/drive_consent_url.txt)")
        else:
            self.log("Drive could not be mounted and Google did not return a consent URL", "warn")
        if not required:
            wait_s = float((config.load().get("autonomy") or {}).get("drive_consent_wait_minutes", 0)) * 60 \
                if consent and quiet else 0
            deadline = time.time() + wait_s
            while time.time() < deadline:
                time.sleep(min(20.0, max(wait_s / 10, 0.1)))
                ok, _ = self._drivemount(open_browser=False)
                if ok:
                    self.phase("drive", drive_mounted=True)
                    self.log("Drive mounted after consent")
                    return
            self.phase("drive", drive_mounted=False)
            self.log("continuing without the Drive mount")
            return
        wait_s = float(os.environ.get("RCX_DRIVE_WAIT_S", 600))
        self.log(f"durable storage is required; retrying the mount for up to {wait_s / 60:g} min")
        deadline = time.time() + wait_s
        while time.time() < deadline:
            time.sleep(min(30.0, max(wait_s / 20, 0.1)))
            ok, _ = self._drivemount(open_browser=False)
            if ok:
                self.phase("drive", drive_mounted=True)
                self.log("Drive mounted after consent")
                return
        self.phase("drive", drive_mounted=False)
        raise colabcli.ColabError(
            "Google Drive was not mounted, so checkpoints would exist only on the ephemeral runtime; "
            "the job was not started and the runtime is being released. Grant Drive access once (URL "
            "above) and rerun, or rerun with --drive-optional / --no-drive to accept that risk.")

    def launch(self) -> None:
        self.phase("launching", "launching")
        self._launcher_proc = colabcli.popen(self.acct, ["exec", "-s", self.session, "--timeout", "0", "-f",
                                                         str(self.dir / "upload" / "launcher.py")],
                                             log_path=self.dir / "exec.log")
        self.phase("launched", "running", launched_at=time.time())
        self.log("runner launched")

    def fetch_status(self) -> dict | None:
        tmp = self.dir / "status.json.part"
        try:
            ok = colabcli.download_file(self.acct, self.session, f"{self.remote}/status.json", tmp,
                                        timeout=120, retries=2, quiet_missing=True)
        except colabcli.ColabError:
            return None
        if not ok or not tmp.exists():
            return None
        try:
            st = json.loads(tmp.read_text())
        except json.JSONDecodeError:
            return None
        host.replace(tmp, self.dir / "status.json")
        return st

    def session_alive(self) -> bool | None:
        ep = getattr(self, "endpoint", None) or self.result.get("endpoint")
        try:
            live = colabcli.sessions(self.acct)
        except colabcli.ColabError:
            return None
        for a in live:
            if a.name == self.session:
                return True
            if ep and a.endpoint == ep:
                # Endpoint is still live on the server even though local sessions.json dropped its name;
                # self-heal sessions.json so status polling and artifact downloads resume seamlessly.
                if a.name == "?":
                    try:
                        colabcli.adopt_assignment(self.acct, self.session, endpoint=ep)
                    except colabcli.ColabError:
                        pass
                return True
        return False

    def monitor(self) -> str:
        provisioned_at = self.result.get("provisioned_at") or time.time()
        rate = self.rate or self.result.get("rate") or budget.rate_for(self.job["accelerator"]).cu_per_hour
        last_usage = 0.0
        last_relay = time.time()
        relay_every = float(config.budget()["checkpoint_sync_minutes"]) * 60
        misses = 0
        stop_sent = False
        remote_state = None
        while True:
            if getattr(self, "_launcher_proc", None) and self._launcher_proc.poll() is not None:
                self._launcher_proc = None
            if (ledger.get_job(self.id) or {}).get("state") == "stopped":
                self.log("job was stopped externally (`rcx stop --now`); the runtime was released immediately")
                self._stopped_now = True
                return "stopped"
            if self.result.get("drive_api") and remote_state not in TERMINAL:
                # Refresh 20 minutes before expiry (and at least every 20 min) so the runtime never hits a gap,
                # including during the final sync ("finishing"), which can be long for multi-GB checkpoints.
                exp = getattr(self, "_token_expiry", 0.0)
                pushed = getattr(self, "_token_pushed", 0.0)
                if time.time() >= exp - 1200 or time.time() - pushed >= 20 * 60:
                    try:
                        self._push_token()
                    except Exception as e:   # retried next poll; the runtime keeps its files meanwhile
                        self.log(f"Drive token refresh failed (retrying): {e}", "warn")
            elif self.spec.get("use_drive", True) and not self.result.get("drive_mounted") \
                    and time.time() - last_relay >= relay_every:
                self.pull_relay()
                last_relay = time.time()
            st = self.fetch_status()
            spent = rate * (time.time() - provisioned_at) / 3600
            ledger.update_job(self.id, est_cu=round(spent, 3))
            ledger.runtime_update(self.acct, self.session, est_cu=round(spent, 3))
            if st is None:
                misses += 1
                if misses >= 6:
                    if (ledger.get_job(self.id) or {}).get("state") == "stopped":
                        return "stopped"
                    alive = self.session_alive()
                    if alive is False:
                        self.log("runtime disappeared (reclaimed by Colab or stopped elsewhere)", "warn")
                        return "lost"
                    misses = 0 if alive else misses
            else:
                misses = 0
                state = remote_state = st.get("state")
                env = st.get("env") or {}
                if env.get("drive") and not self.result.get("drive_mount_df"):
                    # Observed 2026-12-05: df of the Drive mount reports the VM disk (253 GB), not the account's
                    # Drive quota (5 TiB per Drive for desktop), so it is kept as a diagnostic only.
                    self.result["drive_mount_df"] = dict(env["drive"], source="df of /content/drive on the runtime "
                                                         "(VM disk, not the Drive quota)")
                if env.get("gpus") and not self.result.get("gpu"):
                    g = dict(env["gpus"][0], cuda=env.get("cuda"))
                    ledger.record_gpu(self.acct, self.job["accelerator"], g)
                    self.result["gpu"] = {k: g.get(k) for k in ("name", "memory_total_mb", "driver", "cuda")}
                    ledger.update_job(self.id, result=self.result)
                    self.log(f"GPU verified on runtime: {g.get('name')} {g.get('memory_total_mb')} MB, "
                             f"driver {g.get('driver')}, CUDA {g.get('cuda')}")
                if state in ("running", "setup", "staging") and self.job.get("state") != "running":
                    ledger.update_job(self.id, state="running")
                    self.job["state"] = "running"
                if state in ("succeeded", "failed", "timeout", "stopped", "error"):
                    self.log(f"remote state: {state}")
                    if self.result.get("drive_api"):
                        self._blank_remote_token()
                    return state
            if not stop_sent and spent > float(self.job["budget_cu"]):
                self.log(f"estimated spend {spent:.1f} CU exceeded job budget {self.job['budget_cu']}; "
                         "requesting graceful stop", "warn")
                stop_sent = self._try_request_stop("job budget exhausted")
            hard_deadline = provisioned_at + (float(self.job["max_hours"]) + 0.5) * 3600
            if time.time() > hard_deadline:
                self.log("runtime exceeded max_hours + 30 min without finishing; releasing it", "warn")
                return "timeout"
            if time.time() - last_usage > 300:
                try:
                    u = colabcli.usage(self.acct)
                    ledger.record_usage(self.acct, u.balance, u.rate_hourly, u.assignments)
                    if u.balance <= float(config.effective_budget(self.acct)["reserve_cu"]) and not stop_sent:
                        self.log(f"balance {u.balance:.1f} CU reached the reserve; stopping gracefully", "warn")
                        stop_sent = self._try_request_stop("account reserve reached")
                except colabcli.ColabError:
                    pass
                last_usage = time.time()
            time.sleep(POLL_S)

    def _try_request_stop(self, why: str) -> bool:
        """Ask the runner to stop gracefully; a failed upload is retried on the next poll, never fatal (an
        exception here would release the runtime without the runner's final sync)."""
        try:
            self.request_stop(why)
            return True
        except (colabcli.ColabError, subprocess.TimeoutExpired, OSError) as e:
            self.log(f"could not deliver the stop request ({e}); retrying", "warn")
            return False

    def request_stop(self, why: str) -> None:
        flag = self.dir / "STOP"
        util.write_text(flag, why)
        colabcli.upload_file(self.acct, self.session, flag, f"{self.remote}/STOP", timeout=120, retries=3)

    def fetch_artifacts(self) -> dict:
        self.phase("fetching", "fetching")
        art = self.dir / "artifacts"
        art.mkdir(exist_ok=True)
        idx_path = art / "index.json"
        try:
            ok = colabcli.download_file(self.acct, self.session, f"{self.remote}/artifacts/index.json",
                                        idx_path, timeout=180, retries=3, quiet_missing=True)
        except colabcli.ColabError as e:
            return {"fetched": False, "error": str(e)}
        if not ok or not idx_path.exists():
            return {"fetched": False, "error": "artifacts/index.json not found on runtime"}
        idx = json.loads(idx_path.read_text())
        first_part = idx["parts"][0] if idx.get("parts") else "artifacts.tar.gz.000"
        tgz_name = "artifacts.tar" if ".tar." in first_part and ".tar.gz." not in first_part else "artifacts.tar.gz"
        tgz = art / tgz_name
        h, total_bytes = hashlib.sha256(), 0
        with open(tgz, "wb") as out_f:        # stream parts straight to disk (never hold full archive in RAM)
            for part in idx["parts"]:
                p = art / part
                colabcli.download_file(self.acct, self.session, f"{self.remote}/artifacts/{part}",
                                       p, timeout=1800, retries=3)
                with open(p, "rb") as pf:
                    for chunk in iter(lambda: pf.read(1 << 22), b""):
                        h.update(chunk)
                        out_f.write(chunk)
                        total_bytes += len(chunk)
                p.unlink(missing_ok=True)
        if h.hexdigest() != idx["sha256"]:
            tgz.unlink(missing_ok=True)
            return {"fetched": False, "error": "artifact checksum mismatch"}
        out = self.dir / "outputs"
        out.mkdir(exist_ok=True)
        with tarfile.open(tgz, "r:*") as tf:
            for m in tf.getmembers():
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise RuntimeError(f"unsafe artifact path {m.name}")
            util.extract_tar(tf, out)
        tgz.unlink(missing_ok=True)           # avoid 2x local SSD duplication
        verified, mismatch = 0, []
        manifest = out / "_rcx" / "files.json"
        if manifest.exists():
            for rel, meta in json.loads(manifest.read_text()).items():
                f = out / host.local_name(rel)
                if f.exists():
                    if _file_sha256(f) == meta["sha256"]:
                        verified += 1
                    else:
                        mismatch.append(rel)
        non_ckpt_skipped = [s for s in idx["skipped"] if not str(s[2]).startswith("checkpoint")]
        skip_warn = f" (WARNING: {len(non_ckpt_skipped)} output file(s) skipped)" if non_ckpt_skipped else ""
        self.log(f"artifacts fetched to {out} ({total_bytes/1e6:.1f} MB; {len(idx['skipped'])} file(s) left on "
                 f"Drive/runtime){skip_warn}; {verified} file(s) match the runtime's sha256 manifest"
                 + (f", MISMATCH: {mismatch}" if mismatch else ""), "error" if mismatch else "info")
        return {"fetched": True, "dir": str(out), "bytes": total_bytes, "skipped": idx["skipped"],
                "verified_files": verified, "mismatched_files": mismatch, "source": "vm"}

    def fetch_from_drive(self) -> dict:
        """Fetch verified outputs straight from Google Drive API (runs AFTER GPU release: zero CU burn,
        streaming disk I/O, no artificial 200 MB cap)."""
        from rcx import gdrive

        fid = self.result.get("drive_api_folder")
        if not fid:
            return {"fetched": False, "error": "no Drive folder recorded for this job"}
        self.phase("fetching", "fetching")
        stcfg = config.load().get("storage") or {}
        max_mb = self.spec.get("max_fetch_mb")
        if max_mb is None:
            max_mb = float(stcfg.get("max_fetch_mb", 0))
        files_path = self.dir / "files.json"
        expected = util.read_json(files_path, {}) or {}
        out = self.dir / "outputs"
        res = gdrive.download_folder(
            self.result.get("drive_api_account") or self._storage_acct(), fid, out,
            include_checkpoints=bool(self.spec.get("fetch_checkpoints")),
            max_mb=float(max_mb or 0),
            expected_files=expected,
        )
        # Ensure local status.json/manifest.json are also present under outputs/_rcx/ for consistency
        rcx_meta = out / "_rcx"
        rcx_meta.mkdir(parents=True, exist_ok=True)
        for name in ("status.json", "manifest.json", "files.json"):
            src = self.dir / name
            if src.exists() and not (rcx_meta / name).exists():
                shutil.copy2(src, rcx_meta / name)
        self.log(f"outputs fetched from Google Drive to {out} ({res['bytes'] / 1e6:.1f} MB, "
                 f"{res['verified_files']} file(s) sha256-verified, {len(res['skipped'])} skipped)"
                 + (f", MISMATCH: {res['mismatched_files']}" if res["mismatched_files"] else ""),
                 "error" if res["mismatched_files"] else "info")
        return res

    def _fetch_from_drive_best_effort(self) -> None:
        try:
            res = self.fetch_from_drive()
            res.setdefault("note", "fetched from the primary Drive without a verified persistence check")
            self.result["artifacts"] = res
        except Exception as e:
            self.log(f"could not fetch outputs from Google Drive ({e}); they stay there (`rcx pull {self.id}`)",
                     "warn")
            self.result["artifacts"] = {"fetched": False, "error": str(e), "source": "drive-api"}

    def to_primary_storage(self) -> str | None:
        """Atomically & idempotently archive fetched outputs into the primary account's Drive."""
        drive_mounted = self.result.get("drive_mounted")
        primary = config.primary_account()
        if self.result.get("drive_api") or (self.acct == primary and drive_mounted):
            return None  # runner already put them on the primary Drive (Drive API from any account, or mount)
        root = storage.local_root(primary)
        if not root:
            return None
        repo_slug = storage.slug(Path(self.job["repo"]).name)
        dst = root / "runs" / repo_slug / storage.slug(self.spec.get("experiment", "default")) / self.id
        dst.mkdir(parents=True, exist_ok=True)
        src_out = self.dir / "outputs"
        if src_out.is_dir():
            for p in sorted(src_out.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(src_out)
                target = dst / rel
                # Idempotent: skip unchanged files that already exist with matching size and sha256.
                if target.is_file() and target.stat().st_size == p.stat().st_size and _file_sha256(target) == _file_sha256(p):
                    continue
                storage.atomic_copy_file(p, target)
        if (self.dir / "manifest.json").is_file():
            storage.atomic_copy_file(self.dir / "manifest.json", dst / "_rcx_manifest.json")
        verified, bad = 0, []
        manifest = dst / "_rcx" / "files.json"
        for rel, meta in (json.loads(manifest.read_text()).items() if manifest.exists() else []):
            f = dst / rel
            if f.exists() and _file_sha256(f) == meta["sha256"]:
                verified += 1
            else:
                bad.append(rel)
        self.result["primary_copy_check"] = {"verified": verified, "mismatched": bad}
        self.log(f"copied outputs to primary storage: {dst} ({verified} file(s) sha256-verified"
                 + (f", MISMATCH {bad[:5]}" if bad else "") + "); Drive for desktop uploads them under the "
                 "primary account", "error" if bad else "info")
        return str(dst)

    # --------------------------------------------- runtimes without a Drive mount ----
    def _storage_acct(self) -> str:
        return config.storage_account()

    def _may_use_primary_drive(self) -> bool:
        """May this job's runtime write straight to the primary Drive through the Drive API? Always for a primary
        runtime (when drive_api_upload is on); for any other account when shared primary storage is on."""
        if not (config.load().get("autonomy") or {}).get("drive_api_upload", True):
            return False
        return self.acct == self._storage_acct() or config.shared_primary_storage()

    def setup_drive_api(self) -> bool:
        """No Drive mount: let the runtime (of ANY enabled account under shared primary storage) upload straight
        to the primary's Google Drive through the Drive API (Google-internal bandwidth, no laptop in the data
        path). The runtime gets only a short-lived access token for the primary, refreshed by this engine; never
        the refresh token or the client secret. Compute account and storage account are independent."""
        from rcx import gdrive

        store = self._storage_acct()
        if not self.spec.get("use_drive", True) or not self._may_use_primary_drive():
            return False
        if not gdrive.ready(store):
            if self.acct != store:
                self.log(f"Drive API access for the primary ({store}) is not set up (`rcx drive login {store}`); "
                         "checkpoints use the laptop relay", "warn")
            return False
        try:
            fid = gdrive.run_folder(store, run_folder_names(self.job["repo"], self.spec.get("experiment"), self.id))
            self._push_token()
            cfg = self.dir / "drive_api.json"
            util.write_text(cfg, json.dumps({"folder_id": fid, "base": gdrive.API.rsplit("/drive/v3", 1)[0]}))
            colabcli.upload_file(self.acct, self.session, cfg, f"{self.remote}/drive_api.json",
                                 timeout=300, retries=3)
        except Exception as e:
            self.log(f"Drive API upload not available ({e}); using the laptop relay", "warn")
            return False
        self.phase("drive", drive_mounted=False, drive_api=True, drive_api_folder=fid, drive_api_account=store)
        where = "" if self.acct == store else f" (compute on {self.acct}, storage in the primary Drive of {store})"
        self.log("runtime syncs directly with Google Drive (Drive API, short-lived token refreshed by this laptop); "
                 f"no laptop relay needed{where}")
        return True

    def _prepare_drive_api_inputs(self) -> tuple[set[str], bool]:
        """Resolve already-synced datasets, resume checkpoints, and HF cache to Drive folder IDs so a Drive-API
        runtime downloads them directly at Google-internal speed instead of uploading from the laptop.
        Returns (dataset_names_on_drive, resume_on_drive)."""
        from rcx import gdrive

        ds_on_drive: set[str] = set()
        resume_on_drive = False
        store = self._storage_acct()
        if not self.result.get("drive_api") or not gdrive.ready(store):
            return ds_on_drive, resume_on_drive
        rj_path = self.dir / "remote_job.json"
        remote_job = json.loads(rj_path.read_text())
        changed = False
        for ds in remote_job.get("datasets") or []:
            ref = f"{ds['name']}@{ds['version']}" if ds.get("version") else ds["name"]
            try:
                st = storage.cloud_copy_state(ref)
            except Exception:
                st = {}
            if st.get("ok") and st.get("folder_id"):
                ds["drive_folder_id"] = st["folder_id"]
                ds_on_drive.add(ds["name"])
                changed = True
                self.log(f"dataset {ds['name']}: verified on Google Drive; runtime will pull directly via Drive API")
        old_id = self.spec.get("resume_of")
        if old_id and remote_job.get("resume_from"):
            old = ledger.get_job(old_id)
            old_fid = (old.get("result") or {}).get("drive_api_folder") if old else None
            try:
                s = gdrive.session(store)
                if not old_fid and old:
                    names = run_folder_names(old["repo"], (old.get("spec") or {}).get("experiment"), old["id"])
                    old_fid = gdrive.find_path(s, gdrive._get(s, "root", "id")["id"], names)
                if old_fid:
                    found = gdrive.walk(s, old_fid)
                    if any("checkpoints" in Path(rel).parts for rel in found):
                        remote_job["resume_drive_folder_id"] = old_fid
                        resume_on_drive = True
                        changed = True
                        self.log(f"resume checkpoints of {old_id}: found on Google Drive; runtime will pull via Drive API")
            except Exception as e:
                self.log(f"resume Drive lookup fell back to laptop upload ({e})", "warn")
        if self.spec.get("stage_hf_cache") or self.spec.get("persist_hf_cache"):
            try:
                hf_fid = gdrive.run_folder(store, [config.account(store).drive_root, "hf-cache", "hub"])
                remote_job["hf_cache_drive_folder_id"] = hf_fid
                changed = True
            except Exception as e:
                self.log(f"HF cache Drive API setup warning ({e})", "warn")
        if changed:
            util.write_json(rj_path, remote_job)
            up_job = self.dir / "upload" / "job.json"
            util.write_json(up_job, remote_job)
            colabcli.upload_file(self.acct, self.session, up_job, f"{self.remote}/job.json",
                                 timeout=300, retries=3)
        return ds_on_drive, resume_on_drive

    def _push_token(self) -> None:
        from rcx import gdrive

        # Defense in depth: with shared primary storage off (legacy isolation), non-primary runtimes never
        # receive the primary's Drive token.
        if not self._may_use_primary_drive():
            raise PermissionError(f"refusing to push the primary's Drive API token to account {self.acct!r} "
                                  "([autonomy] drive_api_all_accounts = false or drive_api_upload = false)")
        tok = gdrive.access_token(self._storage_acct(), min_valid_s=2700)
        tmp = self.dir / ".drive_token.json"
        try:
            util.write_private(tmp, json.dumps(tok))
            colabcli.upload_file(self.acct, self.session, tmp, f"{self.remote}/drive_token.json",
                                 timeout=300, retries=3)
        finally:
            tmp.unlink(missing_ok=True)
        self._token_pushed = time.time()
        self._token_expiry = float(tok.get("expiry") or (time.time() + 3000))

    def _blank_remote_token(self) -> None:
        """The runner is done: overwrite drive_token.json on the VM with an empty token, so a refresh this engine
        pushed after the runner's own scrub never outlives the job (e.g. on a --keep runtime)."""
        tmp = self.dir / ".drive_token.blank"
        try:
            util.write_text(tmp, json.dumps({"access_token": "", "expiry": 0}))
            colabcli.upload_file(self.acct, self.session, tmp, f"{self.remote}/drive_token.json", timeout=120,
                                 retries=2)
        except Exception as e:
            self.log(f"could not blank the Drive token on the runtime ({e}); it expires within the hour", "warn")
        finally:
            tmp.unlink(missing_ok=True)

    def _relay(self) -> bool:
        """An unattended job planned for the laptop relay (it never depends on Drive consent)."""
        return bool(self.spec.get("unattended")) and not self.spec.get("require_drive", True)

    def _archive_dir(self) -> Path:
        """Where this job's files live durably: the primary storage run folder (Drive for desktop uploads it
        under the primary account), or the job's own folder when primary storage is not available locally.
        A relay archive recorded by an earlier engine wins (Drive for desktop may have been off back then)."""
        rec = (self.result.get("relay") or {}).get("archive")
        if rec and Path(rec).is_dir():
            return Path(rec)
        root = storage.local_root(config.primary_account())
        if root:
            return root / "runs" / storage.slug(Path(self.job["repo"]).name) / \
                storage.slug(self.spec.get("experiment", "default")) / self.id
        return self.dir / "relay" / "files"

    def _exec(self, code: str, timeout: int = 600) -> str:
        return colabcli.exec_code(self.acct, self.session, code, timeout=timeout, retries=3,
                                  restart_on_timeout=True)

    def _push(self, files: list[tuple[Path, str]], remote_dir: str, what: str) -> None:
        """Upload exactly these files (local path, relative name) to remote_dir: streaming tar, 24 MiB parts,
        sha256, safe streaming extraction on the runtime (never holds the whole archive in laptop or VM RAM)."""
        tmp = self.dir / "push"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        tar = tmp / "push.tar"
        with tarfile.open(tar, "w") as tf:
            for src, rel in files:
                tf.add(src, arcname=rel)
        part, names, h, total_bytes = 24 * 1024 * 1024, [], hashlib.sha256(), 0
        with open(tar, "rb") as f:
            i = 0
            while True:
                chunk = f.read(part)
                if not chunk and i > 0:
                    break
                name = f"p{i:04d}"
                (tmp / name).write_bytes(chunk)
                h.update(chunk)
                total_bytes += len(chunk)
                names.append(name)
                i += 1
                if not chunk:
                    break
        tar.unlink()
        stage = f"{self.remote}/push-{hashlib.sha256(remote_dir.encode()).hexdigest()[:8]}"
        colabcli.mkdir_remote(self.acct, self.session, stage)
        for n in names:
            colabcli.upload_file(self.acct, self.session, tmp / n, f"{stage}/{n}", timeout=900, retries=3)
        digest = h.hexdigest()
        # Idempotent and chatty: `colab exec --timeout` counts seconds WITHOUT output, and a retry may run after
        # (or instead of) a first attempt, so the cell prints a heartbeat while it works and a done-marker named
        # after the archive's sha256 makes a repeated run a no-op. The stage is removed only after success.
        code = (f"import hashlib, os, shutil, tarfile, threading, time\n"
                f"stage, dst, names, digest = {stage!r}, {remote_dir!r}, {names!r}, {digest!r}\n"
                "marker = stage + '-' + digest[:16] + '.done'\n"
                "if os.path.exists(marker):\n"
                "    shutil.rmtree(stage, ignore_errors=True); print('RCX_PUSH_OK', flush=True)\n"
                "else:\n"
                "    done = threading.Event()\n"
                "    def _beat():\n"
                "        while not done.wait(20): print('rcx: unpacking ...', flush=True)\n"
                "    threading.Thread(target=_beat, daemon=True).start()\n"
                "    tar_p = os.path.join(stage, 'assembled.tar')\n"
                "    h = hashlib.sha256()\n"
                "    with open(tar_p, 'wb') as out:\n"
                "        for n in names:\n"
                "            with open(os.path.join(stage, n), 'rb') as pf:\n"
                "                for ch in iter(lambda: pf.read(4*1024*1024), b''):\n"
                "                    h.update(ch); out.write(ch)\n"
                "    assert h.hexdigest() == digest, 'checksum'\n"
                "    os.makedirs(dst, exist_ok=True)\n"
                "    with tarfile.open(tar_p) as tf:\n"
                "        for m in tf.getmembers():\n"
                "            assert not m.name.startswith('/') and '..' not in m.name.split('/'), m.name\n"
                "        tf.extractall(dst, filter='data')\n"
                "    open(marker, 'w').write(str(time.time()))\n"
                "    done.set()\n"
                "    shutil.rmtree(stage, ignore_errors=True)\n"
                "    print('RCX_PUSH_OK', flush=True)\n")
        if "RCX_PUSH_OK" not in self._exec(code, timeout=max(600, int(total_bytes / 20e6))):
            raise colabcli.ColabError(f"uploading {what} failed")
        shutil.rmtree(tmp, ignore_errors=True)
        self.log(f"uploaded {what}: {len(files)} file(s), {total_bytes / 1e6:.1f} MB (sha256-verified on the runtime)")

    def push_without_drive(self, *, skip_datasets: set[str] | None = None,
                           skip_resume: bool = False) -> None:
        """No Drive mount: the runtime gets registered datasets and resume checkpoints from the laptop
        (skipping any that are already staged directly via Google Drive API). Retries per item so an error
        on dataset 3 never re-uploads datasets 1 and 2."""
        remote_job = json.loads((self.dir / "remote_job.json").read_text())
        for ds in remote_job.get("datasets") or []:
            if skip_datasets and ds["name"] in skip_datasets:
                continue
            d = storage.dataset_resolve(f"{ds['name']}@{ds['version']}" if ds.get("version") else ds["name"])
            base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
            files = [(base / f["path"], f["path"]) for f in d["files"] or []]
            missing = [rel for p, rel in files if not p.is_file()]
            if missing or not files:
                raise colabcli.ColabError(f"dataset {ds['name']}: local copy incomplete ({missing[:3]}); cannot "
                                          "upload it to a runtime without Drive")
            # Include manifest.json so >20k-file datasets (whose file list is omitted from job.json) verify cleanly.
            man_p = base / "manifest.json"
            if man_p.is_file() and all(rel != "manifest.json" for _, rel in files):
                files.append((man_p, "manifest.json"))
            for attempt in range(3):
                try:
                    self._push(files, f"{self.remote}/data-upload/{ds['name']}", f"dataset {ds['name']}")
                    break
                except colabcli.ColabError as e:
                    if attempt == 2:
                        raise
                    self.log(f"upload of dataset {ds['name']} failed ({e}); retrying", "warn")
                    time.sleep(5)
        old = self.spec.get("resume_of")
        if old and remote_job.get("resume_from") and not skip_resume:
            src = Engine(old)._archive_dir()
            files = [(p, p.relative_to(src).as_posix()) for p in sorted(src.rglob("*"))
                     if p.is_file() and "checkpoints" in p.relative_to(src).parts]
            if not files:
                raise colabcli.ColabError(f"resume: no checkpoints of {old} in {src}; refusing to restart from "
                                          "scratch silently")
            for attempt in range(3):
                try:
                    self._push(files, f"{self.remote}/resume-upload", f"checkpoints of {old}")
                    break
                except colabcli.ColabError as e:
                    if attempt == 2:
                        raise
                    self.log(f"upload of checkpoints failed ({e}); retrying", "warn")
                    time.sleep(5)

    def pull_relay(self) -> None:
        """Fetch new relay bundles, verify them (bundle and per-file sha256), archive the files into the
        primary storage, then acknowledge so the runtime frees the space. Never raises: a failed pull is
        retried on the next cycle, and whatever was archived before stays."""
        try:
            self._pull_relay()
        except (colabcli.ColabError, OSError, ValueError, RuntimeError, tarfile.TarError,
                subprocess.SubprocessError) as e:
            self.log(f"relay pull failed (retried next cycle): {e}", "warn")

    def _pull_relay(self) -> None:
        rdir = self.dir / "relay"
        rdir.mkdir(exist_ok=True)
        state = util.read_json(rdir / "state.json", {"seq": 0, "files": {}}) or {"seq": 0, "files": {}}
        idx_p = rdir / "index.json"
        if not colabcli.download_file(self.acct, self.session, f"{self.remote}/relay/index.json",
                                      idx_p, timeout=180, retries=2, quiet_missing=True):
            return
        idx = json.loads(idx_p.read_text())
        dst = self._archive_dir()
        done = state["seq"]
        pending = [b for b in sorted(idx.get("bundles", []), key=lambda x: x["seq"]) if b["seq"] > done]
        for i, b in enumerate(pending):
            later = set().union(*(set(x["files"]) for x in pending[i + 1:]))
            if set(b["files"]) <= later:     # every file has a newer version waiting: don't download this one
                done = state["seq"] = b["seq"]
                util.write_json(rdir / "state.json", state)
                self.log(f"relay bundle {b['seq']}: superseded by a newer bundle; skipped")
                continue
            tar, h = rdir / f"bundle-{b['seq']}.tar", hashlib.sha256()
            with open(tar, "wb") as out:        # parts are streamed to disk, never held in memory
                for part in b["parts"]:
                    tmp = rdir / part
                    colabcli.download_file(self.acct, self.session, f"{self.remote}/relay/{part}",
                                           tmp, timeout=1800, retries=3)
                    with open(tmp, "rb") as f:
                        for chunk in iter(lambda: f.read(1 << 24), b""):
                            h.update(chunk)
                            out.write(chunk)
                    tmp.unlink()
            if h.hexdigest() != b["sha256"]:
                tar.unlink(missing_ok=True)
                self.log(f"relay bundle {b['seq']}: checksum mismatch; will retry", "error")
                break
            ex = rdir / "extract"
            shutil.rmtree(ex, ignore_errors=True)
            with tarfile.open(tar) as tf:
                for m in tf.getmembers():
                    if m.name.startswith("/") or ".." in Path(m.name).parts:
                        raise RuntimeError(f"unsafe relay path {m.name}")
                util.extract_tar(tf, ex)
            tar.unlink()
            bad = [rel for rel, want in b["files"].items()
                   if not (ex / host.local_name(rel)).is_file() or _file_sha256(ex / host.local_name(rel)) != want]
            if bad:
                shutil.rmtree(ex, ignore_errors=True)
                self.log(f"relay bundle {b['seq']}: {len(bad)} file(s) failed sha256 ({bad[:3]}); will retry", "error")
                break
            for rel in b["files"]:
                target = dst / host.local_name(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ex / host.local_name(rel), target)
                state["files"][rel] = b["files"][rel]
            shutil.rmtree(ex, ignore_errors=True)
            done = state["seq"] = b["seq"]
            util.write_json(rdir / "state.json", state)
            self.log(f"relay bundle {b['seq']}: {len(b['files'])} file(s), {b['bytes'] / 1e6:.1f} MB verified and "
                     f"archived to {dst}")
        if done > int(state.get("acked", 0)):
            ack = rdir / "ack"
            util.write_text(ack, str(done))
            # an upload, not `colab exec`: exec hangs while the runtime is busy training
            try:
                colabcli.upload_file(self.acct, self.session, ack, f"{self.remote}/relay/ack",
                                     timeout=300, retries=2)
                state["acked"] = done
                util.write_json(rdir / "state.json", state)
            except colabcli.ColabError:
                pass
        self.result["relay"] = {"bundles": done, "files": len(state["files"]), "archive": str(dst)}

    def verify_persistence(self) -> None:
        """Before release: is every run file on Google Drive (as Google reports it) with the runtime's sha256?
        Colab's Drive mount uploads in the background, and its cache dies with the runtime, so rcx waits
        (bounded by the job budget) until Google holds every file. Without Drive API access, the runtime's own
        read-back through the mount is the evidence."""
        from rcx import gdrive

        st = util.read_json(self.dir / "status.json", {}) or {}
        integ = st.get("integrity") or {}
        out: dict[str, Any] = {"runtime_readback": {
            "files": integ.get("files"), "verified": integ.get("drive_checked"),
            "missing": len(integ.get("drive_missing") or []), "mismatched": len(integ.get("drive_mismatch") or [])}}
        self.result["persistence"] = out
        if not self.spec.get("use_drive", True):
            out["verified"] = None
            return
        tmp = self.dir / "files.json"
        have_files = colabcli.download_file(self.acct, self.session, f"{self.remote}/files.json", tmp,
                                            timeout=180, retries=3, quiet_missing=True)
        files = json.loads(tmp.read_text()) if have_files and tmp.exists() else {}
        if not self.result.get("drive_mounted") and not self.result.get("drive_api"):
            relayed = (util.read_json(self.dir / "relay" / "state.json", {}) or {}).get("files", {})
            missing = [k for k, m in files.items() if relayed.get(k) != m["sha256"]]
            out.update(verified=bool(files) and not missing, method="laptop relay into primary storage (sha256 "
                       "per file)", relay={"files": len(files), "verified": len(files) - len(missing),
                                           "missing": len(missing)})
            if not storage.local_root(config.storage_account()):
                # Drive for desktop is not mounted: the relayed files exist only on this laptop.
                out.update(verified=False, location="laptop-only", archive=str(self._archive_dir()))
                self.result["persistence"] = out
                self.log(f"relayed run files are ONLY on this laptop ({self._archive_dir()}): Google Drive for "
                         "desktop is not running for the primary account, so nothing reached Google Drive", "error")
                return
            self.result["persistence"] = out
            self.log((f"durable copy verified in primary storage: {len(files)}/{len(files)} run file(s) relayed "
                      "with the runtime's sha256") if out["verified"] else
                     f"DURABLE COPY NOT VERIFIED: {len(missing)} run file(s) not relayed ({missing[:3]})",
                     "info" if out["verified"] else "error")
            return
        rb = out["runtime_readback"]
        if self.result.get("drive_api"):
            # Never claim verified until Google Drive API actually confirms every file!
            out["verified"] = False
            out["method"] = "Drive API upload from the runtime"
        else:
            out["verified"] = bool(files) and rb["missing"] == 0 and rb["mismatched"] == 0 \
                and (rb.get("verified") or 0) >= len(files)
            out["method"] = "runtime read-back through the Drive mount"
        # Drive API uploads always go to the primary Drive; a mount writes to the runtime account's OWN Drive
        # (only possible for non-primary runtimes in legacy isolation mode).
        store = (self.result.get("drive_api_account") or self._storage_acct()) if self.result.get("drive_api") \
            else self.acct
        if not files or not gdrive.ready(store):
            if have_files and not files:
                out.update(verified=None, method="no run files were produced; nothing to persist")
                self.result["persistence"] = out
                self.log("no run files were produced; nothing to verify on Google Drive")
            elif self.result.get("drive_api"):
                why = "files.json missing on the runtime" if not have_files else \
                    f"Drive API access for {store} unavailable (`rcx drive status`)"
                self.log(f"DURABLE COPY NOT VERIFIED: {why}", "error")
            return
        names = [config.account(store).drive_root,
                 *run_folder_names(self.job["repo"], self.spec.get("experiment"), self.id)[1:]]
        manifest = [{"path": k, "size": m["bytes"], "sha256": m["sha256"]} for k, m in files.items()]
        rate = self.rate or self.result.get("rate") or budget.rate_for(self.job["accelerator"]).cu_per_hour
        spent = rate * (time.time() - (self.result.get("provisioned_at") or time.time())) / 3600
        left_h = max(0.0, (self.job.get("budget_cu") or 0) - spent) / rate if rate else 0.0
        wait_s = min(float((config.load().get("storage") or {}).get("persist_verify_minutes", 5)) * 60,
                     left_h * 3600)
        deadline = time.time() + wait_s
        done = False
        while True:
            try:
                s = gdrive.session(store)
                fid = self.result.get("drive_api_folder")
                if not fid:
                    fid = gdrive._get(s, "root", "id")["id"]
                    for n in names:
                        fid = gdrive._child_folder(s, fid, n, [])["id"]
                v = gdrive.verify_files(s, fid, manifest)
            except gdrive.Missing:
                v = {"files": len(manifest), "verified": 0, "missing": [m["path"] for m in manifest],
                     "pending": [], "mismatched": []}
            except gdrive.DriveError as e:
                out["google_drive"] = {"error": str(e)[:200]}
                out["verified"] = False
                break
            done = v["verified"] == len(manifest)
            if done or v["mismatched"] or time.time() >= deadline:
                break
            self.log(f"waiting for Google Drive to hold every run file ({v['verified']}/{len(manifest)} verified, "
                     f"{len(v['missing'])} missing, {len(v['pending'])} pending)")
            time.sleep(min(15.0, max(0.2, deadline - time.time())))
        if "google_drive" not in out:
            out["google_drive"] = {k: (v[k] if k in ("files", "verified") else len(v[k]))
                                   for k in ("files", "verified", "missing", "pending", "mismatched")}
            out["verified"] = done
            out["method"] = "Drive API sha256 of every run file, as Google reports it"
        self.result["persistence"] = out
        if out["verified"]:
            self.log(f"durable copy verified on Google Drive: {len(manifest)}/{len(manifest)} run file(s) with the "
                     f"runtime's sha256 ({out['method']})")
        else:
            self.log(f"DURABLE COPY NOT VERIFIED before release: {out.get('google_drive') or out['runtime_readback']}"
                     "; check the Drive run folder", "error")
            util.notify("rcx: Drive copy not verified", f"{self.id}: see rcx status {self.id}")

    def release(self) -> None:
        if getattr(self, "_released", False):
            return
        endpoint = getattr(self, "endpoint", None) or self.result.get("endpoint") \
            or colabcli.session_endpoint(self.acct, self.session)
        rname = self.result.get("runtime_name")
        if rname:
            rel = colabcli.release_verified(self.acct, self.session, endpoint, runtime_name=rname)
        else:
            rel = colabcli.release_verified(self.acct, self.session, endpoint)
        if rel["verified"]:
            self._released = True
        try:
            u = colabcli.usage(self.acct)
            ledger.record_usage(self.acct, u.balance, u.rate_hourly, u.assignments)
            rel.update(balance_after=u.balance, rate_after=u.rate_hourly, assignments_after=u.assignments)
        except colabcli.ColabError:
            pass
        self.result["release"] = rel
        ledger.update_job(self.id, result=self.result)
        if rel["verified"]:
            ledger.runtime_stopped(self.acct, self.session)
            queue_mgr.release_reservation(self.id, state="released")
            self.log(f"runtime {self.session} released; provider no longer lists endpoint {endpoint} "
                     f"(account now {rel.get('assignments_after', '?')} runtime(s), "
                     f"{rel.get('rate_after', '?')} CU/h)")
        else:
            # Keep the ledger row open so the reaper keeps trying; tell the human loudly.
            self.log(f"RELEASE NOT VERIFIED for {self.session} ({rel.get('detail')}); the reaper will retry. "
                     f"Check `rcx status` / `colab sessions`.", "error")
            util.notify("rcx: runtime release NOT verified",
                        f"{self.acct}/{self.session}: {rel.get('detail')}. The reaper retries every 15 min.")

    def run(self) -> int:
        lock = open(self.dir / "engine.lock", "a")
        if not host.lock(lock, blocking=False):
            lock.close()
            print("another engine is already handling this job")
            return 0
        with host.keep_awake():         # Windows; on macOS caffeinate already wraps the engine
            return self._run(lock)

    def _run(self, lock) -> int:
        phase = self.result.get("phase", "approved")
        if phase == "done":
            lock.close()
            print(f"{self.id} already finished ({self.job['state']})")
            return 0
        final = "error"
        self._released = False
        try:
            if (self.result.get("release") or {}).get("verified") and phase not in ("queued", "approved"):
                # A prior engine released the runtime (after verifying Drive persistence, or on `stop --now`) and
                # died before writing "done". Finalise from what is known; never monitor a released runtime.
                self._released = True
                st = util.read_json(self.dir / "status.json", {}) or {}
                final = st.get("state") if st.get("state") in TERMINAL else (
                    "succeeded" if phase == "fetching" else "lost")
                if self.result.get("drive_api") and not (self.result.get("artifacts") or {}).get("fetched"):
                    self._fetch_from_drive_best_effort()
                return 0 if final == "succeeded" else 1
            if phase == "launching":
                # Crashed mid-launch: never start a second runner. The launcher is detached and survives the
                # engine, so trust its pid line in exec.log and give a slow cold start time to write status.json.
                exec_log = self.dir / "exec.log"
                started = exec_log.exists() and "RCX_RUNNER_PID" in exec_log.read_text(errors="ignore")
                seen = self.fetch_status() is not None
                grace_end = time.time() + float(os.environ.get("RCX_LAUNCH_GRACE_S", "120"))
                while not (seen or started) and time.time() < grace_end:
                    time.sleep(min(10.0, max(0.1, grace_end - time.time())))
                    seen = self.fetch_status() is not None
                    started = exec_log.exists() and "RCX_RUNNER_PID" in exec_log.read_text(errors="ignore")
                phase = "launched" if (seen or started) else "uploaded"
            if phase in ("queued", "approved", "datasets"):
                if not self.prepare_datasets():
                    return 1
                phase = "approved"
            if phase in ("queued", "approved", "provisioning", "waiting"):
                if not self.provision():
                    return 1
                phase = "provisioned"
            if phase in ("provisioned", "uploading"):
                self.upload()
                phase = "uploaded"
            if phase in ("uploaded", "drive"):
                prefer_api = self._relay() or self.acct != self._storage_acct()
                if prefer_api and not (self.result.get("drive_mounted") or self.result.get("drive_api")):
                    self.setup_drive_api()
                if not self.result.get("drive_api"):
                    self.mount_drive()
                    if not self.result.get("drive_mounted") and (prefer_api or not self.setup_drive_api()):
                        if self.spec.get("use_drive", True):
                            self.log("checkpoints and outputs reach the primary storage through the laptop relay "
                                     f"(every {config.budget()['checkpoint_sync_minutes']} min, sha256-verified)")
                ds_on_drive: set[str] = set()
                resume_on_drive = False
                if self.result.get("drive_api"):
                    ds_on_drive, resume_on_drive = self._prepare_drive_api_inputs()
                if not self.result.get("drive_mounted"):
                    self.push_without_drive(skip_datasets=ds_on_drive, skip_resume=resume_on_drive)
                self.launch()
                phase = "launched"
            final = self.monitor()
            if self.spec.get("use_drive", True) and not self.result.get("drive_mounted") \
                    and not self.result.get("drive_api") and not getattr(self, "_stopped_now", False):
                self.pull_relay()       # the last bundle (also after a lost runtime: whatever was pulled stays)
            if getattr(self, "_stopped_now", False) or final == "lost":
                # The runtime is gone: whatever reached the primary Drive is the result. Pull it (unverified).
                if self.result.get("drive_api"):
                    self._fetch_from_drive_best_effort()
                self.log("outputs synced before the runtime ended are in the primary storage "
                         f"(`rcx pull {self.id}`; `rcx resume {self.id}` continues from the last checkpoint)")
            elif final != "lost":
                keep = self.spec.get("keep_runtime") and final in ("succeeded", "failed")
                if self.result.get("drive_api"):
                    try:
                        self.verify_persistence()
                    except Exception as e:  # never let the check keep a runtime alive
                        self.log(f"persistence check failed: {e}", "error")
                    verified_on_drive = bool((self.result.get("persistence") or {}).get("verified"))
                    if verified_on_drive:
                        # Release the GPU BEFORE downloading outputs from Google Drive (zero CU burn!).
                        if not keep:
                            self.release()
                        try:
                            self.result["artifacts"] = self.fetch_from_drive()
                        except Exception as e:
                            self.log(f"Drive output download warning (files remain on Google Drive): {e}", "warn")
                            self.result["artifacts"] = {"fetched": False, "error": str(e), "source": "drive-api"}
                    elif (util.read_json(self.dir / "status.json", {}) or {}).get("artifacts_via_drive"):
                        # The runner confirmed every upload (Google's sha256 per file) and therefore built no VM
                        # package; Google just has not reported every checksum to the laptop yet. Fetching from
                        # the VM would find nothing, so pull from Drive after release and say it is unverified.
                        self.log("Google has not yet confirmed every file to this laptop, but the runtime confirmed "
                                 "each upload; fetching the outputs from Google Drive", "warn")
                        if not keep:
                            self.release()
                        self._fetch_from_drive_best_effort()
                    else:
                        # The runtime could not upload everything: it packaged every file not confirmed on Drive
                        # (checkpoints included), so fetch that package from the VM before releasing.
                        self.result["artifacts"] = self.fetch_artifacts()
                else:
                    self.result["artifacts"] = self.fetch_artifacts()
                    if self.result["artifacts"].get("fetched"):
                        self.result["primary_copy"] = self.to_primary_storage()
                    try:
                        self.verify_persistence()
                    except Exception as e:  # never let the check keep a runtime alive
                        self.log(f"persistence check failed: {e}", "error")
        except Exception as e:  # keep the runtime from leaking
            self.log(f"engine error: {e}", "error")
            final = "error"
            self.result["error"] = str(e)
        finally:
            try:
                if self.result.get("phase") not in ("unavailable", "aborted", "refused", "stopped"):
                    keep = self.spec.get("keep_runtime") and final in ("succeeded", "failed")
                    has_runtime = bool(
                        self.result.get("provisioned_at")
                        or getattr(self, "endpoint", None)
                        or self.result.get("endpoint")
                        or self.result.get("runtime_name")
                    )
                    if not keep and has_runtime and not self._released:
                        try:
                            self.release()
                        except Exception as e:   # never skip "done": the reaper retries unverified releases
                            self.log(f"RELEASE FAILED for {self.session} ({e}); the reaper retries", "error")
                    elif keep and has_runtime:
                        self.log(f"runtime kept (--keep); the reaper stops it after "
                                 f"{config.budget()['idle_stop_minutes']} idle minutes")
                    if has_runtime:
                        try:
                            u = colabcli.usage(self.acct)
                            ledger.record_usage(self.acct, u.balance, u.rate_hourly, u.assignments)
                            self.result["balance_after"] = u.balance
                        except Exception:
                            pass
                    self.phase("done", final, ended=time.time())
                    util.notify(f"rcx job {final}", f"{self.id} on {self.acct}/{self.job['accelerator']}")
                if self._released or not (self.result.get("provisioned_at") or getattr(self, "endpoint", None)):
                    queue_mgr.release_reservation(self.id, state="released")
                    try:
                        dispatch_queue(max_dispatches=2)
                    except Exception:
                        pass
            finally:
                if getattr(self, "_launcher_proc", None) and self._launcher_proc.poll() is not None:
                    self._launcher_proc = None
                lock.close()
        return 0 if final == "succeeded" else 1


# ------------------------------------------------------------ user verbs ----

def stop(job_id: str, *, now: bool = False) -> None:
    job = ledger.get_job(job_id)
    if not job:
        raise SystemExit(f"rcx: unknown job {job_id}")
    if job["target"] != "colab" or job["state"] in TERMINAL:
        print(f"{job['id']} is {job['state']}; nothing to stop")
        return
    res = job.get("result") or {}
    if job["state"] in ("queued", "approved", "waiting", "provisioning") and not res.get("provisioned_at"):
        queue_mgr.cancel_queued(job["id"])
        queue_mgr.release_reservation(job["id"], state="cancelled")
        ledger.update_job(job["id"], state="stopped")   # nothing allocated yet; the engine sees this and exits
        print(f"{job['id']}: stopped before any runtime was allocated")
        return
    eng = Engine(job["id"])
    if now:
        eng.release()
        queue_mgr.cancel_queued(job["id"])
        ledger.update_job(job["id"], state="stopped")
        print(f"{job['id']}: runtime released immediately (unsynced work on the VM is lost)")
    else:
        try:
            eng.request_stop("rcx stop")
        except (colabcli.ColabError, subprocess.TimeoutExpired, OSError) as e:
            raise SystemExit(f"rcx: could not deliver the stop request to the runtime of {job['id']} ({e}). If the "
                             f"runtime is gone, run `rcx stop {job['id']} --now` to close the job and release "
                             "anything left") from None
        print(f"{job['id']}: graceful stop requested (SIGTERM, final sync, fetch, release)")


def pull_artifacts(job_id: str, *, checkpoints: bool = False, path_filter: str | None = None,
                   max_mb: float = 0) -> dict:
    """Pull outputs or checkpoints of a job from Google Drive into runs/<job>/outputs/ (sha256-verified)."""
    from rcx import gdrive

    job = ledger.get_job(job_id)
    if not job:
        raise SystemExit(f"rcx: unknown job {job_id}")
    jd = paths.RUNS / job["id"]
    out = jd / "outputs"
    acct = job.get("account") or config.primary_account()
    res = job.get("result") or {}
    expected = util.read_json(jd / "files.json", None) or util.read_json(out / "_rcx" / "files.json", {}) or {}
    # 1. Prefer Google Drive API (works even if Drive for desktop is lagging or not synced). Every job's durable
    #    copy lives in the primary Drive, whichever account computed it (Drive API upload, relay or archive).
    primary = config.storage_account()
    api_acct = res.get("drive_api_account") or (primary if res.get("drive_api") else None)
    drive_acct = primary if gdrive.ready(primary) else (acct if gdrive.ready(acct) else None)
    if drive_acct:
        fid = res.get("drive_api_folder") if api_acct and drive_acct == api_acct else None
        s = gdrive.session(drive_acct)
        if not fid and job.get("repo"):
            names = [config.account(drive_acct).drive_root,
                     *run_folder_names(job["repo"], (job.get("spec") or {}).get("experiment"), job["id"])[1:]]
            fid = gdrive.find_path(s, gdrive._get(s, "root", "id")["id"], names)
        if fid:
            dl = gdrive.download_folder(drive_acct, fid, out, include_checkpoints=checkpoints,
                                        max_mb=max_mb, path_filter=path_filter, expected_files=expected)
            return dl | {"job_id": job["id"]}
    # 2. Fallback: copy from local Drive for desktop archive directory.
    eng = Engine(job["id"])
    src = eng._archive_dir()
    if not src.is_dir():
        raise SystemExit(f"rcx: no Drive API access and no local archive found at {src}")
    filt = path_filter.strip("/") if path_filter else None
    copied, total_bytes, skipped = 0, 0, []
    limit = float(max_mb) * 1e6 if max_mb and float(max_mb) > 0 else None
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        if filt and not (rel == filt or rel.startswith(filt + "/")):
            continue
        if not checkpoints and "checkpoints" in Path(rel).parts and not filt:
            skipped.append([rel, p.stat().st_size, "checkpoint (pass --checkpoints)"])
            continue
        sz = p.stat().st_size
        if limit is not None and total_bytes + sz > limit:
            skipped.append([rel, sz, f"over max_mb={max_mb:g}"])
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied += 1
        total_bytes += sz
    return {"job_id": job["id"], "fetched": True, "dir": str(out), "bytes": total_bytes,
            "downloaded_files": copied, "skipped": skipped, "source": "local-drive"}


def prune_runs(*, older_than_days: float = 14.0, apply: bool = False) -> list[dict]:
    """List (or delete with apply=True) old terminal local run directories under ~/.research-compute/runs/."""
    cutoff = time.time() - older_than_days * 86400
    victims = []
    if not paths.RUNS.exists():
        return victims
    for d in sorted(paths.RUNS.iterdir()):
        if not d.is_dir() or not d.name.startswith("j-"):
            continue
        job = ledger.get_job(d.name)
        if job and job["state"] in ACTIVE:
            continue
        relay_files = d / "relay" / "files"
        if relay_files.is_dir() and any(f.is_file() for f in relay_files.rglob("*")):
            continue        # the only copy of a relay job whose primary storage was unavailable: never pruned
        ts = job["created"] if job else d.stat().st_mtime
        if ts >= cutoff:
            continue
        sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        victims.append({"job": d.name, "state": job["state"] if job else "unknown",
                        "bytes": sz, "path": str(d)})
        if apply:
            shutil.rmtree(d, ignore_errors=True)
    return victims


def _require_resume_checkpoints(old: dict, res: dict) -> None:
    """Before any GPU is allocated: the old job's checkpoints must exist in the primary storage (Drive API run
    folder, or its local archive). An unreachable Drive is not a refusal; the runtime checks again."""
    from rcx import gdrive

    jd = paths.RUNS / old["id"]
    files = util.read_json(jd / "files.json", None) or util.read_json(jd / "outputs" / "_rcx" / "files.json", None)
    if files is not None:           # the old runtime's own integrity manifest of every run file it produced
        if any("checkpoints" in Path(rel).parts for rel in files):
            return
        raise SystemExit(f"rcx: job {old['id']} produced no checkpoint files (its run manifest lists none); nothing "
                         "to resume from. Did the job write to $RCX_CKPT_DIR?")
    store = config.storage_account()
    if gdrive.ready(store):
        try:
            s = gdrive.session(store)
            fid = res.get("drive_api_folder") or gdrive.find_path(
                s, gdrive._get(s, "root", "id")["id"],
                run_folder_names(old["repo"], (old.get("spec") or {}).get("experiment"), old["id"]))
            if fid and any("checkpoints" in Path(rel).parts for rel in gdrive.walk(s, fid)):
                return
        except Exception:
            return
    src = Engine(old["id"])._archive_dir()
    if src.is_dir() and any(p.is_file() and "checkpoints" in p.relative_to(src).parts for p in src.rglob("*")):
        return
    if res.get("drive_mounted"):
        return      # written through a primary mount; Drive for desktop may still be syncing. The runtime checks.
    raise SystemExit(f"rcx: no checkpoints of {old['id']} were found in the primary storage (Google Drive run folder "
                     f"or {src}); nothing to resume from. Did the job write to $RCX_CKPT_DIR?")


def resume(job_id: str, *, max_hours: float | None = None, accelerator: str | None = None,
           account: str | None = None) -> list[str]:
    old = ledger.get_job(job_id)
    if not old:
        raise SystemExit(f"rcx: unknown job {job_id}")
    remote = json.loads((paths.RUNS / old["id"] / "remote_job.json").read_text())
    res = old.get("result") or {}
    spec = JobSpec(**{k: v for k, v in old["spec"].items() if k in JobSpec.__dataclass_fields__})
    if not spec.use_drive:
        raise SystemExit("rcx: that job ran with --no-drive; there are no durable checkpoints to resume")
    # Durable checkpoints live in the primary storage whichever account computed the job: a primary mount
    # (drive_run_dir), the Drive API run folder, or the laptop relay archive. The runtime of the new job pulls
    # them through the Drive API or gets them uploaded from the laptop; the path below is where a primary mount
    # sees them.
    durable = bool(remote.get("drive_run_dir") or res.get("drive_api_folder") or res.get("relay")
                   or res.get("primary_copy"))
    if not durable:
        raise SystemExit("rcx: that job has no durable copy in the primary storage (no Drive run folder, Drive "
                         "API folder or relay archive); there are no checkpoints to resume")
    on_primary_mount = remote.get("drive_run_dir") and old.get("account") == config.storage_account()
    spec.resume_from = remote["drive_run_dir"] if on_primary_mount else \
        primary_vm_run_dir(old["repo"], spec.experiment, old["id"])
    spec.resume_of = old["id"]
    spec.require_drive = True
    # One-shot or per-run choices of the old job never carry over: adopting a browser runtime the user opened
    # later, the old failover pool, the auto-fallback list and the pinned schedule are decided afresh.
    spec.adopt_existing, spec.adopt_endpoint = False, None
    spec.failover_accounts, spec.auto_fallbacks = [], []
    _require_resume_checkpoints(old, res)
    if account:
        config.account(account, require_enabled=True)
        spec.account = account
    if max_hours:
        spec.max_hours = max_hours
    if accelerator:
        spec.accelerator = accelerator
    return submit([spec])


def sweep_runs(command: str, grid: list[str], seeds: list[int] | None, argv: list[str] | None = None) -> list[dict]:
    axes: list[tuple[str, list[str]]] = []
    for g in grid:
        if "=" not in g:
            raise SystemExit(f"rcx: --grid expects name=v1,v2 (got {g})")
        k, vs = g.split("=", 1)
        axes.append((k.strip(), [v.strip() for v in vs.split(",") if v.strip()]))
    if seeds:
        axes.append(("seed", [str(s) for s in seeds]))
    runs = []
    for i, combo in enumerate(itertools.product(*[v for _, v in axes]) if axes else [()]):
        params = {k: v for (k, _), v in zip(axes, combo)}
        cmd = command
        for k, v in params.items():
            cmd = cmd.replace("{" + k + "}", shlex.quote(v))
        env = {f"RCX_PARAM_{k.upper()}": v for k, v in params.items()}
        env["RCX_PARAMS"] = json.dumps(params)
        run = {"id": f"r{i:03d}", "command": cmd, "env": env, "params": params}
        if argv:
            run["argv"] = [functools.reduce(lambda a, kv: a.replace("{" + kv[0] + "}", kv[1]), params.items(), a)
                           for a in argv]
        runs.append(run)
    return runs


def wait_for(job_id: str, timeout: float | None) -> str:
    t0 = time.time()
    last = None
    while True:
        job = ledger.get_job(job_id)
        if not job:
            raise SystemExit(f"rcx: unknown job {job_id}")
        st = util.read_json(paths.RUNS / job["id"] / "status.json", {}) or {}
        line = f"{job['state']}" + (f" | remote {st.get('state')}" if st else "") + \
               (f" | ~{job['est_cu'] or 0:.2f} CU" if job["target"] == "colab" else "")
        if line != last:
            print(f"{time.strftime('%H:%M:%S')} {job['id']}: {line}", flush=True)
            last = line
        if job["state"] in TERMINAL:
            art = (job.get("result") or {}).get("artifacts") or {}
            skipped = [s for s in (art.get("skipped") or []) if not str(s[2]).startswith("checkpoint")]
            if skipped:
                print(f"WARNING: {len(skipped)} output file(s) were skipped during fetch; run `rcx pull {job['id']}`",
                      flush=True)
            return job["state"]
        if timeout is not None and time.time() - t0 > timeout:
            print(f"(still {job['state']} after {timeout:.0f}s; call `rcx wait {job['id']}` again)")
            return job["state"]
        time.sleep(15)


def adopt(job_id: str, *, account: str | None = None, endpoint: str | None = None) -> dict:
    """Attach an existing unmanaged live Colab runtime (e.g. connected in Colab Web UI) to a waiting job.

    Validates that the runtime exists on the server, matches the job's requested accelerator(s)
    (and high-RAM requirement if applicable), and is not owned by another RCX session. Records
    an explicit `adopt_request` on the job so its waiting engine wakes up within ~1 second and
    adopts the runtime into `sessions.json` without allocating a duplicate VM.
    """
    job = ledger.get_job(job_id)
    if not job:
        raise SystemExit(f"rcx: unknown job {job_id}")
    if job["target"] != "colab":
        raise SystemExit(f"rcx: job {job['id']} is a local job ({job['target']}), not a Colab job")
    if job["state"] not in ("queued", "approved", "waiting", "provisioning"):
        raise SystemExit(f"rcx: job {job['id']} is in state '{job['state']}' (can only adopt while waiting/provisioning)")

    eng = Engine(job["id"])
    cand_accts = eng._candidate_accounts()
    if account:
        config.account(account, require_enabled=True)
        if eng.spec.get("account") and account != eng.spec["account"]:
            raise SystemExit(f"rcx: job {job['id']} is pinned to account '{eng.spec['account']}', cannot adopt on '{account}'")
        if account not in cand_accts:
            raise SystemExit(f"rcx: account '{account}' is not in job {job['id']}'s authorized pool ({', '.join(cand_accts)})")
        cand_accts = [account]

    tries = [a.upper() for a in eng._accelerator_order()]
    high_mem = bool(eng.spec.get("high_mem"))
    seen_unmanaged: list[str] = []
    chosen: tuple[str, colabcli.Assignment, str] | None = None

    for cand in cand_accts:
        owned_eps = {
            r["endpoint"] for r in ledger.open_runtimes(cand)
            if r["endpoint"] and r["job_id"] != job["id"]
        }
        try:
            live = colabcli.sessions(cand)
        except colabcli.ColabError as e:
            raise SystemExit(f"rcx: could not list sessions on '{cand}': {e}") from None
        for a in live:
            acc_a = colabcli.hardware_to_accelerator(a.hardware)
            if a.name == "?" and a.endpoint not in owned_eps:
                seen_unmanaged.append(f"{cand}: {a.endpoint} ({acc_a}, {a.shape or 'Standard'})")
            if a.endpoint in owned_eps:
                continue
            if endpoint:
                if a.endpoint != endpoint:
                    continue
                if a.name != "?" and a.name != job["session"]:
                    raise SystemExit(f"rcx: endpoint {endpoint} on '{cand}' is already managed as session '{a.name}'")
                if acc_a not in tries:
                    raise SystemExit(
                        f"rcx: endpoint {endpoint} on '{cand}' is {acc_a}, but job {job['id']} requires {', '.join(tries)}"
                    )
                chosen = (cand, a, acc_a)
                break
            if a.name != "?":
                continue
            if acc_a not in tries:
                continue
            if high_mem and acc_a in ("CPU", "T4", "A100") and "HIGH" not in (a.shape or "").upper():
                continue
            chosen = (cand, a, acc_a)
            break
        if chosen:
            break

    if not chosen:
        extra = (f"\n  unmanaged runtimes seen: {'; '.join(seen_unmanaged)}"
                 if seen_unmanaged else "\n  no unmanaged runtimes found on " + ", ".join(cand_accts))
        raise SystemExit(
            f"rcx: no matching unmanaged live runtime ({', '.join(tries)}"
            + (", High-RAM" if high_mem else "")
            + f") found for job {job['id']}.{extra}\n"
            "  Connect a runtime in https://colab.research.google.com/ and run `rcx adopt` again."
        )

    win_acct, win_a, win_acc = chosen
    res = dict(job.get("result") or {})
    req_rec = {
        "account": win_acct,
        "endpoint": win_a.endpoint,
        "accelerator": win_acc,
        "requested_at": time.time(),
    }
    res["adopt_request"] = req_rec
    ledger.update_job(job["id"], result=res)
    ledger.event("adopt", f"requested adoption of {win_acct}/{win_a.endpoint} ({win_acc}) for {job['id']}",
                 job_id=job["id"], account=win_acct, data=req_rec)

    # If the job was queued, transition it out of the queue and launch its engine immediately.
    if job["state"] == "queued":
        queue_mgr.complete_queue_item(job["id"], state="dispatched")
        ledger.update_job(job["id"], state="approved")
        spawn_engine(job["id"])
    else:
        if not engine_alive(job):
            spawn_engine(job["id"])

    return {
        "job_id": job["id"],
        "account": win_acct,
        "endpoint": win_a.endpoint,
        "accelerator": win_acc,
        "shape": win_a.shape,
        "status": "adopt_requested",
    }
