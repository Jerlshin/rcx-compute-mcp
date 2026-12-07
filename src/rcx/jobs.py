"""Job scheduler, execution engine, monitoring and recovery.

Lifecycle of a cloud job (each step is recorded in the ledger):
  plan -> approve -> provision (colab new) -> measure real burn rate -> upload
  snapshot -> mount Drive -> launch runner (busy kernel) -> monitor -> fetch
  artifacts -> copy to primary storage -> release runtime (colab stop)

The engine (`rcx _execute JOB`) runs detached under `caffeinate -i`. It is
idempotent: if it dies, `rcx reap` (or `rcx monitor JOB`) restarts it and it
continues from the recorded phase instead of provisioning again.
"""

from __future__ import annotations

import fcntl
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

from rcx import (accounts, approval, budget, colabcli, config, ledger, paths, router, snapshot,
                 storage, util)

REMOTE_ROOT = f"{paths.VM_CONTENT}/rcx"
ACTIVE = ("approved", "waiting", "provisioning", "uploading", "launching", "running", "finishing", "fetching")
TERMINAL = ("succeeded", "failed", "timeout", "stopped", "error", "lost", "unavailable", "aborted",
            "rejected", "refused")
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
    config.account(acct)
    return acct


def plan(spec: JobSpec, *, build_snapshot: bool = True) -> dict:
    d = router.route(_workload(spec))
    p: dict = {"route": asdict(d), "spec": asdict(spec)}
    if d.target != "colab":
        return p
    acct = resolve_account(spec)
    p["account"] = acct
    hours = spec.max_hours or d.hours
    chk, est, rate = budget.check_job(acct, d.accelerator, hours, budget_cu=spec.budget_cu)
    p.update(hours=hours, est_cu=est, rate=asdict(rate), check=asdict(chk))
    avail = {}
    for acc in dict.fromkeys([d.accelerator, *spec.fallback_accelerators, *d.alternatives]):
        st = ledger.availability_streak(acct, acc, hours=24)
        if st["ok"] is False:
            avail[acc] = st
            chk.warnings.append(f"{acc} on {acct}: last {st['count']} allocation attempt(s) failed (since "
                                f"{util.iso(st['since'])})")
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
    """Allocation order: the job's accelerator, its --fallback-gpu list, then (for --gpu auto) the other
    accelerators that fit, cheapest first. For --gpu auto, accelerators that just failed several times in a row
    go last; an explicitly requested accelerator always stays first."""
    order = list(dict.fromkeys([first, *fallbacks, *(auto_fallbacks if auto else [])]))
    if auto:
        limit = int((config.load().get("capacity") or {}).get("deprioritise_after_failures", 2))

        def cold(a: str) -> bool:
            st = ledger.availability_streak(acct, a, hours=6)
            return st["ok"] is False and st["count"] >= limit
        rank = {a: i for i, a in enumerate(order)}
        order.sort(key=lambda a: (cold(a), rank[a]))
    return order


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

def run_local(spec: JobSpec, decision: router.Decision, *, detach: bool = False) -> int:
    job_id = util.new_id("j-")
    jd = paths.RUNS / job_id
    cwd = Path(spec.repo) if spec.repo else Path.cwd()
    ledger.upsert_job({"id": job_id, "created": time.time(), "state": "running", "account": None,
                       "target": decision.target, "accelerator": decision.accelerator, "repo": spec.repo,
                       "max_hours": spec.max_hours, "est_cu": 0.0, "pid": os.getpid(), "spec": asdict(spec)})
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
                    "RCX_DEVICE": {"mps": "mps", "mlx": "mlx"}.get(decision.target, "cpu"),
                    "RCX_ACCELERATOR": decision.accelerator, "PYTHONUNBUFFERED": "1"})
        if decision.target == "mps":
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env.update({k: str(v) for k, v in run.get("env", {}).items()})
        log_path = rd / "logs" / "stdout.log"
        util.eprint(f"rcx: [{job_id}/{run['id']}] local {decision.target}: {run['command']}")
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(["/bin/bash", "-lc", run["command"]], cwd=cwd, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert proc.stdout
            for chunk in iter(lambda: proc.stdout.readline(), b""):
                log.write(chunk)
                if not detach:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.flush()
            rc = proc.wait()
        overall = overall or rc
        if rc != 0 and spec.stop_on_failure:
            break
    state = "succeeded" if overall == 0 else "failed"
    ledger.update_job(job_id, state=state, result={"exit_code": overall, "run_dir": str(jd)})
    util.eprint(f"rcx: [{job_id}] {state} (exit {overall}); outputs in {jd}/run")
    return overall


# ---------------------------------------------------------------- submit ----

def submit(specs: list[JobSpec], *, dry_run: bool = False, wait: bool = False) -> list[str]:
    """Approve and launch one or more cloud jobs (one approval covers the batch)."""
    prepared = []
    for spec in specs:
        d = router.route(_workload(spec))
        if d.target != "colab":
            raise SystemExit("rcx: internal: submit() is for cloud jobs")
        acct = resolve_account(spec)
        if acct != config.primary_account() and not spec.account:
            raise SystemExit("rcx: the secondary account is only used when chosen explicitly (--account)")
        if spec.use_drive and acct == config.primary_account() and not dry_run and not _relay_planned():
            synced, why = storage.primary_storage_synced()
            if not synced:
                raise SystemExit(f"rcx: {why}\n  Durable job storage lives in the primary Drive's ResearchCompute "
                                 "folder, which must exist on Google's servers before a runtime writes to it "
                                 "(otherwise Drive ends up with two folders of that name). Fix that, or pass "
                                 "--no-drive to accept outputs only at the end.")
        prepared.append((spec, d, acct))

    # Repository authorisation and snapshot (one per repo/spec).
    jobs = []
    for spec, d, acct in prepared:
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
                f"       rcx repo authorize {shlex.quote(str(snapshot.repo_root(spec.repo)))} "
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
            snap = snapshot.build(spec.repo, mode=spec.snapshot_mode, includes=spec.includes, out_dir=jd)
            if snap.blocked:
                shutil.rmtree(jd, ignore_errors=True)
                raise SystemExit("rcx: snapshot BLOCKED - nothing was uploaded:\n" + snap.summary() +
                                 "\nExclude those files via .rcxignore or remove the credentials, then retry.")
            snap_hash, snap_summary, requirements = snap.hash, snap.summary(), snap.requirements
        hours = spec.max_hours or d.hours
        jobs.append(dict(id=job_id, spec=spec, decision=d, account=acct, hours=hours, dir=jd,
                         snap_hash=snap_hash, snap_summary=snap_summary, requirements=requirements,
                         ds_plan=ds_plan, ds_lines=ds_lines))

    # Budget checks per account (provider-reported balance and concurrency).
    by_acct: dict[str, list[dict]] = {}
    for j in jobs:
        by_acct.setdefault(j["account"], []).append(j)
    total_est = 0.0
    lines = []
    for acct, js in by_acct.items():
        accel = js[0]["decision"].accelerator
        max_h = max(j["hours"] for j in js)
        chk, est, rate = budget.check_job(acct, accel, max_h, budget_cu=js[0]["spec"].budget_cu, jobs=len(js))
        total_est += est
        if not chk.ok:
            for j in jobs:
                shutil.rmtree(j["dir"], ignore_errors=True)
            raise SystemExit("rcx: budget policy refused this plan:\n  " + "\n  ".join(chk.violations)
                             + "\n  " + "\n  ".join(chk.facts))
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
    if len(by_acct) > 1:
        req.summary += ("\n\nNOTE: this batch spans several Google accounts. Colab's FAQ disallows using "
                        "multiple accounts to work around access or resource usage restrictions.")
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
        if appr.get("method") == "grant":   # a grant bounds the accelerators a fallback may use
            allowed = approval.grant_accelerators(appr.get("grant"))
            if allowed is not None:
                spec.fallback_accelerators = [a for a in spec.fallback_accelerators if a in allowed]
                spec.auto_fallbacks = [a for a in spec.auto_fallbacks if a in allowed]
        unattended = appr.get("method") in ("grant", "auto")
        if unattended and spec.use_drive and _unattended_drive() == "relay":
            spec.require_drive = False      # durability through the laptop relay if nobody grants Drive consent
        _write_remote_job(j, requirements=j["requirements"])
        ledger.upsert_job({
            "id": j["id"], "created": time.time(), "state": "approved", "account": j["account"],
            "target": "colab", "accelerator": d.accelerator, "session": f"rcx-{j['id'][2:]}",
            "repo": str(snapshot.repo_root(spec.repo)), "snapshot_hash": j["snap_hash"], "est_cu": 0.0,
            "budget_cu": spec.budget_cu or float(config.budget()["max_job_cu"]), "max_hours": j["hours"],
            "approval": appr, "spec": asdict(spec) | {"high_mem": d.high_mem, "unattended": unattended,
                                                      "dataset_share": {
                e["ref"]: e.get("share") for e in j["ds_plan"]}},
            "result": {"phase": "approved"}})
        ledger.event("job", f"approved ({appr['method']})", job_id=j["id"], account=j["account"])
        if spec.secret_env:
            _stage_secrets(j["dir"], spec.secret_env)
        spawn_engine(j["id"])
        ids.append(j["id"])
        print(f"{j['id']}  started -> {j['account']} / {d.accelerator}")
    print("follow:  rcx status <job> | rcx logs <job> | rcx wait <job> | rcx stop <job>")
    if wait:
        for jid in ids:
            wait_for(jid, timeout=None)
    return ids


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
        if ("/" in ref or ref.startswith(".")) and p.exists():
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
            if _relay_planned():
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


def _write_remote_job(j: dict, requirements: str | None) -> None:
    spec: JobSpec = j["spec"]
    acct = config.account(j["account"])
    remote_dir = f"{REMOTE_ROOT}/{j['id']}"
    repo_slug = storage.slug(Path(snapshot.repo_root(spec.repo)).name)
    drive_run_dir = None
    if spec.use_drive and acct.drive_root:
        drive_run_dir = (f"{paths.VM_DRIVE}/MyDrive/{acct.drive_root}/runs/{repo_slug}/"
                         f"{storage.slug(spec.experiment)}/{j['id']}")
    datasets = []
    for name in spec.datasets:
        ds = storage.dataset_for_job(name, j["account"])
        datasets.append(ds)
    tar = j["dir"] / "snapshot.tar.gz"
    data = tar.read_bytes()
    part = 24 * 1024 * 1024
    parts = []
    for i in range(0, max(len(data), 1), part):
        name = f"snapshot.tar.gz.{i // part:03d}"
        (j["dir"] / "upload").mkdir(exist_ok=True)
        (j["dir"] / "upload" / name).write_bytes(data[i:i + part])
        parts.append(name)
    b = config.budget()
    job = {
        "job_id": j["id"], "remote_dir": remote_dir, "snapshot_parts": parts,
        "snapshot_sha256": hashlib.sha256(data).hexdigest(), "snapshot_hash": j["snap_hash"],
        "runs": spec.runs, "env_mode": spec.env_mode, "keep_frameworks": spec.keep_frameworks,
        "requirements": requirements, "setup": spec.setup, "datasets": datasets,
        "resume_from": spec.resume_from, "drive_run_dir": drive_run_dir, "require_drive": spec.require_drive,
        "max_hours": j["hours"], "grace_s": 120, "sync_minutes": float(b["checkpoint_sync_minutes"]),
        "heartbeat_s": 30, "fetch_checkpoints": spec.fetch_checkpoints, "max_fetch_mb": 200, "part_mb": 24,
        "relay": True,
        "stop_on_failure": spec.stop_on_failure, "accelerator": j["decision"].accelerator,
        "needs_cuda": bool(spec.needs_cuda) or bool(j["decision"].scan.get("cuda_only")),
        "data_root": f"{paths.VM_CONTENT}/rcx-data", "drive_mount": paths.VM_DRIVE,
        "stage_hf_cache": f"{storage.vm_root(j['account'])}/hf-cache/hub" if spec.stage_hf_cache else None,
        "persist_hf_cache": f"{storage.vm_root(j['account'])}/hf-cache/hub" if spec.persist_hf_cache else None,
    }
    up = j["dir"] / "upload"
    up.mkdir(exist_ok=True)
    (up / "job.json").write_text(json.dumps(job, indent=1))
    shutil.copy2(paths.REMOTE_SRC / "runner.py", up / "runner.py")
    if (j["dir"] / "manifest.json").exists():  # snapshot provenance travels with the run (Drive _rcx/)
        shutil.copy2(j["dir"] / "manifest.json", up / "manifest.json")
    (up / "launcher.py").write_text(LAUNCHER.format(remote_dir=remote_dir))
    (j["dir"] / "remote_job.json").write_text(json.dumps(job, indent=1))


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
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines) + "\n")


def spawn_engine(job_id: str) -> int:
    log = paths.RUNS / job_id / "engine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(paths.RCX_BIN), "_execute", job_id]
    if Path("/usr/bin/caffeinate").exists():
        cmd = ["/usr/bin/caffeinate", "-i"] + cmd
    with open(log, "ab") as f:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, env=dict(os.environ))
    ledger.update_job(job_id, pid=p.pid)
    return p.pid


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

    def log(self, msg: str, level: str = "info") -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        ledger.event("engine", msg, level=level, job_id=self.id, account=self.acct)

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
        for ref in refs:
            if self._relay():
                d = storage.dataset_resolve(ref)
                base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
                missing = [f["path"] for f in d["files"] or [] if not (base / f["path"]).is_file()]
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

    _TRANSIENT = re.compile(r"HTTP (429|502|503|504)\b|capacity|temporarily unavailable|precondition failed|"
                            r"too many active sessions|rate limit|timed out", re.I)

    def _accelerator_order(self) -> list[str]:
        return try_order(self.acct, self.job["accelerator"], self.spec.get("fallback_accelerators") or [],
                         self.spec.get("auto_fallbacks") or [],
                         auto=str(self.spec.get("accelerator") or "auto").lower() == "auto")

    def _allocate_round(self, tries: list[str], hours: float):
        """One pass over the acceptable accelerators. Returns ('ok', acc, before, after), ('refused', ...),
        ('busy', ...) after a retryable failure, or ('none', ...)."""
        transient = False
        attempted = False
        self._round_reasons = []
        for acc in tries:
            with util.provision_lock(self.acct):
                before = budget.balance(self.acct, max_age_s=0)
                chk, _, _ = budget.check_job(self.acct, acc, hours, budget_cu=float(self.job["budget_cu"]),
                                             usage=before)
                if not chk.ok:
                    reason = f"{acc} refused at allocation time: {'; '.join(chk.violations)}"
                    self._round_reasons.append(reason)
                    self.log(reason, "warn")
                    if any("already active" in v for v in chk.violations):
                        transient = True       # the account's runtime slots are taken: wait for one
                        break
                    continue
                attempted = True
                args = ["new", "-s", self.session]
                if acc in ("V5E1", "V6E1"):
                    args += ["--tpu", acc]
                elif acc not in ("CPU", "NONE"):
                    args += ["--gpu", acc]
                if self.spec.get("high_mem"):
                    args.append("--high-mem")
                self.log(f"provisioning {acc} on {self.acct} ...")
                # The scheduler retries across rounds. Keep one CLI retry so it still reconciles an
                # uncertain allocation, without spending four POST attempts before trying a fallback.
                res = colabcli.run(self.acct, args, timeout=900, env_extra={"COLAB_CLI_ASSIGN_RETRIES": "1"})
                if res.returncode == 0:
                    ledger.record_availability(self.acct, acc, True)
                    if acc != self.job["accelerator"]:
                        self.log(f"using {acc} instead of {self.job['accelerator']} (same account)")
                        ledger.update_job(self.id, accelerator=acc)
                        self.job["accelerator"] = acc
                    after = colabcli.usage(self.acct)
                    ledger.record_usage(self.acct, after.balance, after.rate_hourly, after.assignments)
                    return "ok", acc, before, after
                detail = colabcli._tail(res.stderr or res.stdout)
                ledger.record_availability(self.acct, acc, False, detail)
                transient = transient or bool(self._TRANSIENT.search(detail))
                status = re.search(r"HTTP (429|502|503|504)\b", detail)
                reason = f"Colab returned HTTP {status[1]}" if status else detail
                self._round_reasons.append(f"{acc}: {reason}")
                self.log(f"{acc} allocation failed on {self.acct}: {reason}", "warn")
        if not attempted and not transient:
            self._refuse("; ".join(self._round_reasons))
            return "refused", None, None, None
        return ("busy" if transient else "none"), None, None, None

    def _sleep_unless_stopped(self, seconds: float) -> bool:
        end = time.time() + seconds
        while time.time() < end:
            if (ledger.get_job(self.id) or {}).get("state") == "stopped":
                return False
            time.sleep(min(15.0, max(end - time.time(), 0.05)))
        return (ledger.get_job(self.id) or {}).get("state") != "stopped"

    def provision(self) -> bool:
        self.phase("provisioning", "provisioning")
        hours = float(self.job["max_hours"])
        cap = config.load().get("capacity") or {}
        wait_min = self.spec.get("capacity_wait_minutes")
        wait_min = float(cap.get("wait_minutes", 180) if wait_min is None else wait_min)
        retry_s = max(float(cap.get("retry_minutes", 10)) * 60, 1.0)
        started = float(self.result.get("capacity_wait_started") or time.time())   # survives engine restarts
        deadline = started + wait_min * 60
        attempt = int(self.result.get("capacity_attempts") or 0)
        while True:
            attempt += 1
            tries = self._accelerator_order()
            outcome, got, before, after = self._allocate_round(tries, hours)
            if outcome == "ok":
                break
            if outcome == "refused":
                return False
            if outcome == "busy" and time.time() + retry_s <= deadline:
                self.phase("waiting", "waiting", capacity_wait_started=started, capacity_attempts=attempt,
                           next_try=time.time() + retry_s, waiting_for=tries)
                self.log(f"could not allocate {', '.join(tries)} on {self.acct} (round {attempt}: "
                         f"{'; '.join(dict.fromkeys(self._round_reasons))}); retrying every "
                         f"{retry_s / 60:g} min until {util.iso(deadline)}. No runtime is allocated to this job; "
                         f"`rcx stop {self.id}` cancels")
                if not self._sleep_unless_stopped(retry_s):
                    self.log("stopped while waiting for capacity; nothing was allocated")
                    self.phase("stopped", "stopped")
                    return False
                self.phase("provisioning", "provisioning")
                continue
            last = "; ".join(dict.fromkeys(self._round_reasons)) or "budget"
            why = (f"could not allocate {', '.join(tries)} on {self.acct} after {attempt} round(s) over "
                   f"{(time.time() - started) / 60:.0f} min ({last})" if outcome == "busy"
                   else f"no acceptable accelerator could be allocated ({last})")
            self.phase("unavailable", "unavailable", error=why, capacity_attempts=attempt)
            self.log(why, "error")
            util.notify("rcx: job not started", f"{self.id}: {why[:150]}")
            return False
        self.result.pop("next_try", None)
        self.endpoint = colabcli.session_endpoint(self.acct, self.session)
        delta = after.rate_hourly - before.rate_hourly
        if after.assignments == before.assignments + 1 and delta > 0:
            self.rate, src = delta, "observed (provider burn-rate delta)"
            ledger.record_rate(self.acct, self.job["accelerator"], "high" if self.spec.get("high_mem") else "std",
                               delta, "provider burn-rate delta")
        else:
            r = budget.rate_for(self.job["accelerator"])
            self.rate, src = r.cu_per_hour, r.source
        ledger.runtime_started(self.acct, self.session, self.job["accelerator"], self.id, "rcx-job",
                               rate=self.rate, rate_source=src, endpoint=self.endpoint)
        self.phase("provisioned", "uploading", rate=self.rate, rate_source=src, provisioned_at=time.time(),
                   endpoint=self.endpoint, balance_before=before.balance)
        self.log(f"runtime {self.session} ready (endpoint {self.endpoint}); burn rate {self.rate:.2f} CU/h [{src}]")
        projected = self.rate * hours
        if projected > float(self.job["budget_cu"]) + 1e-9:
            self.log(f"measured rate projects {projected:.1f} CU > job budget {self.job['budget_cu']}; aborting",
                     "warn")
            self.release()
            self.phase("aborted", "aborted", error=f"projected {projected:.1f} CU exceeds budget")
            return False
        return True

    def upload(self) -> None:
        self.phase("uploading", "uploading")
        mk = f"import os; os.makedirs({self.remote!r}, exist_ok=True); print('ok')"
        res = subprocess.run(colabcli.base_cmd(self.acct) + ["exec", "-s", self.session],
                             input=mk, text=True, capture_output=True, env=colabcli.colab_env(self.acct),
                             timeout=300)
        if res.returncode != 0:
            raise colabcli.ColabError(f"could not create remote dir: {colabcli._tail(res.stderr or res.stdout)}")
        up = self.dir / "upload"
        # A fallback can change the accelerator after job.json was written at submission.
        for path in (up / "job.json", self.dir / "remote_job.json"):
            job_config = json.loads(path.read_text())
            if job_config["accelerator"] != self.job["accelerator"]:
                job_config["accelerator"] = self.job["accelerator"]
                util.write_json(path, job_config)
        files = sorted(p for p in up.iterdir() if p.is_file())
        for p in files:
            colabcli.run(self.acct, ["upload", "-s", self.session, str(p), f"{self.remote}/{p.name}"],
                         timeout=900, check=True)
        secrets_file = up / ".secrets.env"
        if secrets_file.exists():
            secrets_file.unlink()
        self.log(f"uploaded {len(files)} file(s)")
        self.phase("uploaded")

    def _drive_probe(self) -> bool:
        probe = subprocess.run(colabcli.base_cmd(self.acct) + ["exec", "-s", self.session],
                               input=f"import os; print('RCX_DRIVE', os.path.isdir({paths.VM_DRIVE + '/MyDrive'!r}))",
                               text=True, capture_output=True, env=colabcli.colab_env(self.acct), timeout=120)
        return "RCX_DRIVE True" in (probe.stdout or "")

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
            consent_file.write_text(consent + "\n")
            os.chmod(consent_file, 0o600)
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
        colabcli.popen(self.acct, ["exec", "-s", self.session, "--timeout", "0", "-f",
                                   str(self.dir / "upload" / "launcher.py")], log_path=self.dir / "exec.log")
        self.phase("launched", "running", launched_at=time.time())
        self.log("runner launched")

    def fetch_status(self) -> dict | None:
        tmp = self.dir / "status.json.part"
        res = colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/status.json", str(tmp)],
                           timeout=120)
        if res.returncode != 0 or not tmp.exists():
            return None
        try:
            st = json.loads(tmp.read_text())
        except json.JSONDecodeError:
            return None
        os.replace(tmp, self.dir / "status.json")
        return st

    def session_alive(self) -> bool | None:
        try:
            return any(a.name == self.session for a in colabcli.sessions(self.acct))
        except colabcli.ColabError:
            return None

    def monitor(self) -> str:
        provisioned_at = self.result.get("provisioned_at") or time.time()
        rate = self.rate or self.result.get("rate") or budget.rate_for(self.job["accelerator"]).cu_per_hour
        last_usage = 0.0
        last_relay = time.time()
        relay_every = float(config.budget()["checkpoint_sync_minutes"]) * 60
        misses = 0
        stop_sent = False
        while True:
            if self.result.get("drive_api"):
                if time.time() - getattr(self, "_token_pushed", 0) >= 30 * 60:
                    try:
                        self._push_token()
                    except Exception as e:   # retried next poll; the runtime keeps its files meanwhile
                        self.log(f"Drive token refresh failed (retrying): {e}", "warn")
            elif not self.result.get("drive_mounted") and time.time() - last_relay >= relay_every:
                self.pull_relay()
                last_relay = time.time()
            st = self.fetch_status()
            spent = rate * (time.time() - provisioned_at) / 3600
            ledger.update_job(self.id, est_cu=round(spent, 3))
            ledger.runtime_update(self.acct, self.session, est_cu=round(spent, 3))
            if st is None:
                misses += 1
                if misses >= 6:
                    alive = self.session_alive()
                    if alive is False:
                        self.log("runtime disappeared (reclaimed by Colab or stopped elsewhere)", "warn")
                        return "lost"
                    misses = 0 if alive else misses
            else:
                misses = 0
                state = st.get("state")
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
                    return state
            if not stop_sent and spent > float(self.job["budget_cu"]):
                self.log(f"estimated spend {spent:.1f} CU exceeded job budget {self.job['budget_cu']}; "
                         "requesting graceful stop", "warn")
                self.request_stop("job budget exhausted")
                stop_sent = True
            hard_deadline = provisioned_at + (float(self.job["max_hours"]) + 0.5) * 3600
            if time.time() > hard_deadline:
                self.log("runtime exceeded max_hours + 30 min without finishing; releasing it", "warn")
                return "timeout"
            if time.time() - last_usage > 300:
                try:
                    u = colabcli.usage(self.acct)
                    ledger.record_usage(self.acct, u.balance, u.rate_hourly, u.assignments)
                    if u.balance <= float(config.budget()["reserve_cu"]) and not stop_sent:
                        self.log(f"balance {u.balance:.1f} CU reached the reserve; stopping gracefully", "warn")
                        self.request_stop("account reserve reached")
                        stop_sent = True
                except colabcli.ColabError:
                    pass
                last_usage = time.time()
            time.sleep(POLL_S)

    def request_stop(self, why: str) -> None:
        flag = self.dir / "STOP"
        flag.write_text(why)
        colabcli.run(self.acct, ["upload", "-s", self.session, str(flag), f"{self.remote}/STOP"], timeout=120)

    def fetch_artifacts(self) -> dict:
        self.phase("fetching", "fetching")
        art = self.dir / "artifacts"
        art.mkdir(exist_ok=True)
        idx_path = art / "index.json"
        res = colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/artifacts/index.json",
                                       str(idx_path)], timeout=180)
        if res.returncode != 0:
            return {"fetched": False, "error": colabcli._tail(res.stderr or res.stdout)}
        idx = json.loads(idx_path.read_text())
        buf = bytearray()
        for part in idx["parts"]:
            p = art / part
            colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/artifacts/{part}", str(p)],
                         timeout=1800, check=True)
            buf += p.read_bytes()
            p.unlink()
        if hashlib.sha256(buf).hexdigest() != idx["sha256"]:
            return {"fetched": False, "error": "artifact checksum mismatch"}
        tgz = art / "artifacts.tar.gz"
        tgz.write_bytes(bytes(buf))
        out = self.dir / "outputs"
        out.mkdir(exist_ok=True)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise RuntimeError(f"unsafe artifact path {m.name}")
            tf.extractall(out, filter="data")
        verified, mismatch = 0, []
        manifest = out / "_rcx" / "files.json"
        if manifest.exists():
            for rel, meta in json.loads(manifest.read_text()).items():
                f = out / rel
                if f.exists():
                    if hashlib.sha256(f.read_bytes()).hexdigest() == meta["sha256"]:
                        verified += 1
                    else:
                        mismatch.append(rel)
        self.log(f"artifacts fetched to {out} ({len(buf)/1e6:.1f} MB; {len(idx['skipped'])} file(s) left on "
                 f"Drive/runtime); {verified} file(s) match the runtime's sha256 manifest"
                 + (f", MISMATCH: {mismatch}" if mismatch else ""), "error" if mismatch else "info")
        return {"fetched": True, "dir": str(out), "bytes": len(buf), "skipped": idx["skipped"],
                "verified_files": verified, "mismatched_files": mismatch}

    def to_primary_storage(self) -> str | None:
        """Copy fetched outputs into the primary account's Drive (via Drive for desktop)."""
        drive_mounted = self.result.get("drive_mounted")
        primary = config.primary_account()
        if self.acct == primary and (drive_mounted or self.result.get("drive_api")):
            return None  # runner already put them on the primary Drive (mount or Drive API)
        root = storage.local_root(primary)
        if not root:
            return None
        repo_slug = storage.slug(Path(self.job["repo"]).name)
        dst = root / "runs" / repo_slug / storage.slug(self.spec.get("experiment", "default")) / self.id
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.dir / "outputs", dst, dirs_exist_ok=True)
        shutil.copy2(self.dir / "manifest.json", dst / "_rcx_manifest.json")
        verified, bad = 0, []
        manifest = dst / "_rcx" / "files.json"
        for rel, meta in (json.loads(manifest.read_text()).items() if manifest.exists() else []):
            f = dst / rel
            if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == meta["sha256"]:
                verified += 1
            else:
                bad.append(rel)
        self.result["primary_copy_check"] = {"verified": verified, "mismatched": bad}
        self.log(f"copied outputs to primary storage: {dst} ({verified} file(s) sha256-verified"
                 + (f", MISMATCH {bad[:5]}" if bad else "") + "); Drive for desktop uploads them under the "
                 "primary account", "error" if bad else "info")
        return str(dst)

    # --------------------------------------------- runtimes without a Drive mount ----
    def setup_drive_api(self) -> bool:
        """No Drive mount: let a PRIMARY-account runtime upload straight to the primary's Google Drive through
        the Drive API (Google-internal bandwidth, no laptop in the data path). The runtime gets only a
        short-lived access token, refreshed by this engine; never the refresh token or the client secret.
        A secondary-account runtime never gets primary credentials: it uses the relay."""
        from rcx import gdrive

        if self.acct != config.primary_account() or not self.spec.get("use_drive", True):
            return False
        if not (config.load().get("autonomy") or {}).get("drive_api_upload", True) or not gdrive.ready(self.acct):
            return False
        try:
            names = [config.account(self.acct).drive_root, "runs", storage.slug(Path(self.job["repo"]).name),
                     storage.slug(self.spec.get("experiment", "default")), self.id]
            fid = gdrive.run_folder(self.acct, names)
            self._push_token()
            cfg = self.dir / "drive_api.json"
            cfg.write_text(json.dumps({"folder_id": fid, "base": gdrive.API.rsplit("/drive/v3", 1)[0]}))
            colabcli.run(self.acct, ["upload", "-s", self.session, str(cfg), f"{self.remote}/drive_api.json"],
                         timeout=300, check=True)
        except Exception as e:
            self.log(f"Drive API upload not available ({e}); using the laptop relay", "warn")
            return False
        self.phase("drive", drive_mounted=False, drive_api=True, drive_api_folder=fid)
        self.log("runtime uploads checkpoints and outputs straight to Google Drive (Drive API, short-lived token "
                 "refreshed by this laptop every 30 min); no laptop relay needed")
        return True

    def _push_token(self) -> None:
        from rcx import gdrive

        tok = gdrive.access_token(self.acct)
        tmp = self.dir / ".drive_token.json"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, json.dumps(tok).encode())
        finally:
            os.close(fd)
        try:
            colabcli.run(self.acct, ["upload", "-s", self.session, str(tmp), f"{self.remote}/drive_token.json"],
                         timeout=300, check=True)
        finally:
            tmp.unlink(missing_ok=True)
        self._token_pushed = time.time()

    def _relay(self) -> bool:
        """An unattended job planned for the laptop relay (it never depends on Drive consent)."""
        return bool(self.spec.get("unattended")) and not self.spec.get("require_drive", True)

    def _archive_dir(self) -> Path:
        """Where this job's files live durably: the primary storage run folder (Drive for desktop uploads it
        under the primary account), or the job's own folder when primary storage is not available locally."""
        root = storage.local_root(config.primary_account())
        if root:
            return root / "runs" / storage.slug(Path(self.job["repo"]).name) / \
                storage.slug(self.spec.get("experiment", "default")) / self.id
        return self.dir / "relay" / "files"

    def _exec(self, code: str, timeout: int = 600) -> str:
        try:
            res = subprocess.run(colabcli.base_cmd(self.acct) + ["exec", "-s", self.session], input=code,
                                 text=True, capture_output=True, env=colabcli.colab_env(self.acct), timeout=timeout)
        except subprocess.TimeoutExpired:
            raise colabcli.ColabError(f"`colab exec` did not answer within {timeout} s") from None
        if res.returncode != 0:
            raise colabcli.ColabError(colabcli._tail(res.stderr or res.stdout))
        return res.stdout or ""

    def _push(self, files: list[tuple[Path, str]], remote_dir: str, what: str) -> None:
        """Upload exactly these files (local path, relative name) to remote_dir: tar, 24 MB parts, sha256,
        safe extraction on the runtime."""
        tmp = self.dir / "push"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        tar = tmp / "push.tar"
        with tarfile.open(tar, "w") as tf:
            for src, rel in files:
                tf.add(src, arcname=rel)
        data = tar.read_bytes()
        tar.unlink()
        part, names = 24 * 1024 * 1024, []
        for i in range(0, max(len(data), 1), part):
            (tmp / f"p{i // part:04d}").write_bytes(data[i:i + part])
            names.append(f"p{i // part:04d}")
        stage = f"{self.remote}/push-{hashlib.sha256(remote_dir.encode()).hexdigest()[:8]}"
        self._exec(f"import os; os.makedirs({stage!r}, exist_ok=True); print('ok')", timeout=180)
        for n in names:
            colabcli.run(self.acct, ["upload", "-s", self.session, str(tmp / n), f"{stage}/{n}"], timeout=900,
                         check=True)
        code = (f"import hashlib, io, os, shutil, tarfile\nstage, dst, names = {stage!r}, {remote_dir!r}, {names!r}\n"
                "buf = b''.join(open(os.path.join(stage, n), 'rb').read() for n in names)\n"
                f"assert hashlib.sha256(buf).hexdigest() == {hashlib.sha256(data).hexdigest()!r}, 'checksum'\n"
                "os.makedirs(dst, exist_ok=True)\n"
                "with tarfile.open(fileobj=io.BytesIO(buf)) as tf:\n"
                "    for m in tf.getmembers():\n"
                "        assert not m.name.startswith('/') and '..' not in m.name.split('/'), m.name\n"
                "    tf.extractall(dst, filter='data')\n"
                "shutil.rmtree(stage)\nprint('RCX_PUSH_OK')\n")
        if "RCX_PUSH_OK" not in self._exec(code):
            raise colabcli.ColabError(f"uploading {what} failed")
        shutil.rmtree(tmp, ignore_errors=True)
        self.log(f"uploaded {what}: {len(files)} file(s), {len(data) / 1e6:.1f} MB (sha256-verified on the runtime)")

    def push_without_drive(self) -> None:
        """No Drive mount: the runtime gets registered datasets and resume checkpoints from the laptop."""
        remote_job = json.loads((self.dir / "remote_job.json").read_text())
        for ds in remote_job.get("datasets") or []:
            d = storage.dataset_resolve(f"{ds['name']}@{ds['version']}" if ds.get("version") else ds["name"])
            base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
            files = [(base / f["path"], f["path"]) for f in d["files"] or []]
            missing = [rel for p, rel in files if not p.is_file()]
            if missing or not files:
                raise colabcli.ColabError(f"dataset {ds['name']}: local copy incomplete ({missing[:3]}); cannot "
                                          "upload it to a runtime without Drive")
            self._push(files, f"{self.remote}/data-upload/{ds['name']}", f"dataset {ds['name']}")
        old = self.spec.get("resume_of")
        if old and remote_job.get("resume_from"):
            src = Engine(old)._archive_dir()
            files = [(p, str(p.relative_to(src))) for p in sorted(src.rglob("*"))
                     if p.is_file() and "checkpoints" in p.relative_to(src).parts]
            if not files:
                raise colabcli.ColabError(f"resume: no checkpoints of {old} in {src}; refusing to restart from "
                                          "scratch silently")
            self._push(files, f"{self.remote}/resume-upload", f"checkpoints of {old}")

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
        res = colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/relay/index.json",
                                       str(idx_p)], timeout=180)
        if res.returncode != 0 or not idx_p.exists():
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
                    colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/relay/{part}",
                                             str(tmp)], timeout=1800, check=True)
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
                tf.extractall(ex, filter="data")
            tar.unlink()
            bad = [rel for rel, want in b["files"].items()
                   if not (ex / rel).is_file() or _file_sha256(ex / rel) != want]
            if bad:
                shutil.rmtree(ex, ignore_errors=True)
                self.log(f"relay bundle {b['seq']}: {len(bad)} file(s) failed sha256 ({bad[:3]}); will retry", "error")
                break
            for rel in b["files"]:
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ex / rel, dst / rel)
                state["files"][rel] = b["files"][rel]
            shutil.rmtree(ex, ignore_errors=True)
            done = state["seq"] = b["seq"]
            util.write_json(rdir / "state.json", state)
            self.log(f"relay bundle {b['seq']}: {len(b['files'])} file(s), {b['bytes'] / 1e6:.1f} MB verified and "
                     f"archived to {dst}")
        if done > int(state.get("acked", 0)):
            ack = rdir / "ack"
            ack.write_text(str(done))
            # an upload, not `colab exec`: exec hangs while the runtime is busy training
            r = colabcli.run(self.acct, ["upload", "-s", self.session, str(ack), f"{self.remote}/relay/ack"],
                             timeout=300)
            if r.returncode == 0:
                state["acked"] = done
                util.write_json(rdir / "state.json", state)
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
        if not self.result.get("drive_mounted") and not self.result.get("drive_api"):
            tmp = self.dir / "files.json"
            res = colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/files.json", str(tmp)],
                               timeout=180)
            files = json.loads(tmp.read_text()) if res.returncode == 0 and tmp.exists() else {}
            relayed = (util.read_json(self.dir / "relay" / "state.json", {}) or {}).get("files", {})
            missing = [k for k, m in files.items() if relayed.get(k) != m["sha256"]]
            out.update(verified=bool(files) and not missing, method="laptop relay into primary storage (sha256 "
                       "per file)", relay={"files": len(files), "verified": len(files) - len(missing),
                                           "missing": len(missing)})
            self.result["persistence"] = out
            self.log((f"durable copy verified in primary storage: {len(files)}/{len(files)} run file(s) relayed "
                      "with the runtime's sha256") if out["verified"] else
                     f"DURABLE COPY NOT VERIFIED: {len(missing)} run file(s) not relayed ({missing[:3]})",
                     "info" if out["verified"] else "error")
            return
        tmp = self.dir / "files.json"
        res = colabcli.run(self.acct, ["download", "-s", self.session, f"{self.remote}/files.json", str(tmp)],
                           timeout=180)
        files = json.loads(tmp.read_text()) if res.returncode == 0 and tmp.exists() else {}
        rb = out["runtime_readback"]
        out["verified"] = bool(files) and rb["missing"] == 0 and rb["mismatched"] == 0
        out["method"] = ("Drive API upload from the runtime" if self.result.get("drive_api")
                         else "runtime read-back through the Drive mount")
        if not files or not gdrive.ready(self.acct):
            return
        acct = config.account(self.acct)
        names = [acct.drive_root, "runs", storage.slug(Path(self.job["repo"]).name),
                 storage.slug(self.spec.get("experiment", "default")), self.id]
        manifest = [{"path": k, "size": m["bytes"], "sha256": m["sha256"]} for k, m in files.items()]
        rate = self.rate or self.result.get("rate") or budget.rate_for(self.job["accelerator"]).cu_per_hour
        spent = rate * (time.time() - (self.result.get("provisioned_at") or time.time())) / 3600
        left_h = max(0.0, (self.job.get("budget_cu") or 0) - spent) / rate if rate else 0.0
        wait_s = min(float((config.load().get("storage") or {}).get("persist_verify_minutes", 5)) * 60,
                     left_h * 3600)
        deadline = time.time() + wait_s
        while True:
            try:
                s = gdrive.session(self.acct)
                fid = gdrive._get(s, "root", "id")["id"]
                for n in names:
                    fid = gdrive._child_folder(s, fid, n, [])["id"]
                v = gdrive.verify_files(s, fid, manifest)
            except gdrive.Missing:
                v = {"files": len(manifest), "verified": 0, "missing": [m["path"] for m in manifest],
                     "pending": [], "mismatched": []}
            except gdrive.DriveError as e:
                out["google_drive"] = {"error": str(e)[:200]}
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
                     "; fetched artifacts are on the laptop, check the Drive run folder", "error")
            util.notify("rcx: Drive copy not verified", f"{self.id}: see rcx status {self.id}")

    def release(self) -> None:
        endpoint = getattr(self, "endpoint", None) or self.result.get("endpoint") \
            or colabcli.session_endpoint(self.acct, self.session)
        rel = colabcli.release_verified(self.acct, self.session, endpoint)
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
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another engine is already handling this job")
            return 0
        phase = self.result.get("phase", "approved")
        if phase == "done":
            print(f"{self.id} already finished ({self.job['state']})")
            return 0
        final = "error"
        try:
            if phase == "launching":
                # Crashed mid-launch: never start a second runner (it would queue behind the first).
                phase = "launched" if self.fetch_status() is not None else "uploaded"
            if phase in ("approved", "datasets"):
                if not self.prepare_datasets():
                    return 1
                phase = "approved"
            if phase in ("approved", "provisioning", "waiting"):
                if not self.provision():
                    return 1
                phase = "provisioned"
            if phase in ("provisioned", "uploading"):
                self.upload()
                phase = "uploaded"
            if phase in ("uploaded", "drive"):
                prefer_api = self._relay() and not (self.spec.get("stage_hf_cache") or
                                                   self.spec.get("persist_hf_cache"))
                if prefer_api and not (self.result.get("drive_mounted") or self.result.get("drive_api")):
                    self.setup_drive_api()
                if not self.result.get("drive_api"):
                    self.mount_drive()
                    if not self.result.get("drive_mounted") and (prefer_api or not self.setup_drive_api()):
                        self.log("checkpoints and outputs reach the primary storage through the laptop relay (every "
                                 f"{config.budget()['checkpoint_sync_minutes']} min, sha256-verified)")
                if not self.result.get("drive_mounted") or self._relay():
                    for attempt in range(3):     # a hung `colab exec` must not cost the job its runtime
                        try:
                            self.push_without_drive()
                            break
                        except colabcli.ColabError as e:
                            if attempt == 2:
                                raise
                            self.log(f"upload to the runtime failed ({e}); retrying", "warn")
                            time.sleep(10)
                self.launch()
                phase = "launched"
            final = self.monitor()
            if not self.result.get("drive_mounted") and not self.result.get("drive_api"):
                self.pull_relay()       # the last bundle (also after a lost runtime: whatever was pulled stays)
            if final != "lost":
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
            if self.result.get("phase") not in ("unavailable", "aborted", "refused", "stopped"):
                keep = self.spec.get("keep_runtime") and final in ("succeeded", "failed")
                if not keep:
                    self.release()
                else:
                    self.log(f"runtime kept (--keep); the reaper stops it after "
                             f"{config.budget()['idle_stop_minutes']} idle minutes")
                try:
                    u = colabcli.usage(self.acct)
                    ledger.record_usage(self.acct, u.balance, u.rate_hourly, u.assignments)
                    self.result["balance_after"] = u.balance
                except colabcli.ColabError:
                    pass
                self.phase("done", final, ended=time.time())
                util.notify(f"rcx job {final}", f"{self.id} on {self.acct}/{self.job['accelerator']}")
        return 0 if final == "succeeded" else 1


# ------------------------------------------------------------ user verbs ----

def stop(job_id: str, *, now: bool = False) -> None:
    job = ledger.get_job(job_id)
    if not job:
        raise SystemExit(f"rcx: unknown job {job_id}")
    if job["target"] != "colab" or job["state"] in TERMINAL:
        print(f"{job['id']} is {job['state']}; nothing to stop")
        return
    if job["state"] == "waiting":
        ledger.update_job(job["id"], state="stopped")   # nothing allocated yet; the engine sees this and exits
        print(f"{job['id']}: stopped before any runtime was allocated")
        return
    eng = Engine(job["id"])
    if now:
        eng.release()
        ledger.update_job(job["id"], state="stopped")
        print(f"{job['id']}: runtime released immediately (unsynced work on the VM is lost)")
    else:
        eng.request_stop("rcx stop")
        print(f"{job['id']}: graceful stop requested (SIGTERM, final sync, fetch, release)")


def resume(job_id: str, *, max_hours: float | None = None, accelerator: str | None = None) -> list[str]:
    old = ledger.get_job(job_id)
    if not old:
        raise SystemExit(f"rcx: unknown job {job_id}")
    remote = json.loads((paths.RUNS / old["id"] / "remote_job.json").read_text())
    if not remote.get("drive_run_dir"):
        raise SystemExit("rcx: that job had no Drive run directory; there are no durable checkpoints to resume")
    spec = JobSpec(**{k: v for k, v in old["spec"].items() if k in JobSpec.__dataclass_fields__})
    spec.resume_from = remote["drive_run_dir"]
    spec.resume_of = old["id"]
    spec.require_drive = True
    if max_hours:
        spec.max_hours = max_hours
    if accelerator:
        spec.accelerator = accelerator
    return submit([spec])


def sweep_runs(command: str, grid: list[str], seeds: list[int] | None) -> list[dict]:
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
        runs.append({"id": f"r{i:03d}", "command": cmd, "env": env, "params": params})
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
            return job["state"]
        if timeout is not None and time.time() - t0 > timeout:
            print(f"(still {job['state']} after {timeout:.0f}s; call `rcx wait {job['id']}` again)")
            return job["state"]
        time.sleep(15)
