"""rcx - unified multi-account compute CLI for research repositories (local CPU, Apple Silicon or CUDA + cloud)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from rcx import __version__, paths, util
from rcx.platform import host

EPILOG = """examples:
  rcx doctor                                  health check of the whole setup
  rcx accounts list | rcx accounts status     configured accounts, health, balances, eligibility
  rcx capacity                                unified fleet + local capacity view
  rcx auth status                             accounts, identities, provider-reported balances
  rcx plan -- python train.py --epochs 3      where would this run and what would it cost?
  rcx run --kind test -- pytest -q            stays local (never spends compute units)
  rcx run --gpu L4 --max-hours 2 -- python train.py
  rcx sweep --grid lr=1e-4,3e-4 --seeds 1,2,3 -- python train.py --lr {lr} --seed {seed}
  rcx queue | rcx jobs | rcx status | rcx logs JOB | rcx wait JOB | rcx stop JOB | rcx resume JOB
  rcx data add PATH --name N | rcx data restore N DEST     archive to / restore from the primary Drive (verified)
  rcx host                                    this machine: devices, storage mode, registry writer
  rcx config validate | rcx config migrate    validate or migrate schema v1 -> v2
docs: """ + str(paths.ROOT / "docs" / "README.md")


def _job_args(p: argparse.ArgumentParser, sweep: bool = False) -> None:
    g = p.add_argument_group("workload")
    g.add_argument("--repo", default=None, help="repository path (default: current directory)")
    g.add_argument("--kind", default="train",
                   choices=["test", "debug", "smoke", "lint", "eval", "inference", "train", "finetune", "sweep", "hpo"])
    g.add_argument("--target", default="auto", choices=["auto", "local", "cpu", "mps", "mlx", "cuda", "colab"])
    g.add_argument("--local-shell", default="auto", choices=["auto", "cmd", "powershell", "bash"],
                   help="how a local command string runs (auto: bash on macOS/Linux; on Windows no shell for "
                        "`-- prog args`, cmd for one quoted string). Cloud commands always run in bash on the runtime")
    g.add_argument("--gpu", "--accelerator", dest="accelerator", default="auto",
                   help="auto | T4 | L4 | A100 | G4 | H100 | V5E1 | V6E1 | CPU")
    g.add_argument("--fallback-gpu", action="append", default=[], help="also acceptable, same account")
    g.add_argument("--capacity-wait", type=float, default=None, metavar="MIN",
                   help="retry transient Colab allocation failures for up to MIN minutes "
                        "(default [capacity] wait_minutes; 0 = one pass over the allowed accelerators)")
    g.add_argument("--adopt", dest="adopt_existing", action="store_true",
                   help="adopt an existing unmanaged live Colab runtime (e.g. connected in Colab Web UI) "
                        "matching the requested accelerator instead of waiting on /tun/m/assign")
    g.add_argument("--endpoint", dest="adopt_endpoint", default=None,
                   help="adopt a specific live Colab runtime endpoint id (implies --adopt)")
    g.add_argument("--account", default=None,
                   help="account alias (default: configured default/primary); non-primary requires explicit selection")
    g.add_argument("--accounts", default=None,
                   help="explicit comma-separated account pool for authorized multi-account planning/sweeps")
    g.add_argument("--schedule-mode", default=None,
                   choices=["explicit", "primary_preference", "lowest_cost", "earliest_available",
                            "load_aware", "authorized_multi_account"],
                   help="scheduling policy mode (default from config [scheduling] mode)")
    g.add_argument("--priority", type=int, default=50, help="queue priority 0..100 (higher runs sooner; default 50)")
    g.add_argument("--queue", dest="enqueue", action="store_true",
                   help="enqueue job in the persistent priority queue and dispatch up to concurrency limits")
    g.add_argument("--max-hours", type=float, default=None, help="wall-clock ceiling enforced on the VM")
    g.add_argument("--budget-cu", type=float, default=None, help="per-job compute-unit ceiling")
    g.add_argument("--high-mem", action="store_true")
    g.add_argument("--params-b", type=float, default=None, help="model size in billions (VRAM estimate)")
    g.add_argument("--method", choices=["full", "lora", "qlora", "inference"], default=None)
    g.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16", "int8", "int4"])
    g.add_argument("--vram-gb", type=float, default=None)
    g.add_argument("--ram-gb", type=float, default=None)
    cuda = g.add_mutually_exclusive_group()
    cuda.add_argument("--needs-cuda", dest="needs_cuda", action="store_true", default=None)
    cuda.add_argument("--no-cuda", dest="needs_cuda", action="store_false")
    s = p.add_argument_group("snapshot & environment")
    s.add_argument("--snapshot", dest="snapshot_mode", default="committed", choices=["committed", "worktree"])
    s.add_argument("--include", action="append", default=[], help="explicitly add an untracked file/dir")
    s.add_argument("--env-mode", default="colab", choices=["colab", "locked", "none"],
                   help="colab: keep Colab's CUDA torch/TF/JAX, install the rest; locked: install everything")
    s.add_argument("--keep-frameworks", action="store_true", help="(colab mode) also install pinned frameworks")
    s.add_argument("--setup", action="append", default=[], help="extra setup shell command on the VM")
    s.add_argument("--env", action="append", default=[], help="KEY=VALUE for the workload (not secret)")
    s.add_argument("--secret-env", action="append", default=[],
                   help="pass this local env var to the VM in memory only (never written to manifests)")
    d = p.add_argument_group("data, storage, lifecycle")
    d.add_argument("--data", action="append", default=[], help="registered dataset NAME[@version] to stage")
    d.add_argument("--experiment", default="default")
    d.add_argument("--keep", dest="keep_runtime", action="store_true", help="keep the runtime after the job")
    d.add_argument("--fetch-checkpoints", action="store_true")
    d.add_argument("--max-fetch-mb", type=float, default=None,
                   help="local output fetch ceiling in MB (0 = unlimited; default [storage] max_fetch_mb)")
    d.add_argument("--require-drive", dest="require_drive", action="store_true", default=True,
                   help="(default) refuse to run unless Drive is mounted for durable checkpoints")
    d.add_argument("--drive-optional", dest="require_drive", action="store_false", default=True,
                   help="run even if Drive can't be mounted (outputs are fetched only at the end)")
    d.add_argument("--no-drive", dest="use_drive", action="store_false",
                   help="don't use Drive at all (outputs are fetched only at the end)")
    d.add_argument("--hf-cache", default="off", choices=["off", "stage", "persist", "both"])
    d.add_argument("--continue-on-failure", action="store_true")
    if sweep:
        d.add_argument("--grid", action="append", default=[], help="name=v1,v2 ; use {name} in the command")
        d.add_argument("--seeds", default="", help="comma-separated seeds; use {seed}")
        d.add_argument("--parallel", type=int, default=1, help="split runs across N runtimes (default: 1, reuse)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--wait", action="store_true", help="block until the job finishes")
    p.add_argument("--detach", action="store_true", help="(local) do not stream output")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run")


def _spec_from(args, runs: list[dict]):
    from rcx import jobs, snapshot

    repo = args.repo or os.getcwd()
    root = snapshot.repo_root(repo)
    env = {}
    for kv in args.env:
        if "=" not in kv:
            raise SystemExit(f"rcx: --env expects KEY=VALUE (got {kv})")
        k, v = kv.split("=", 1)
        env[k] = v
    for r in runs:
        r.setdefault("env", {}).update(env)
    hf = args.hf_cache
    auth_accts = [a.strip() for a in args.accounts.split(",") if a.strip()] if getattr(args, "accounts", None) else []
    return jobs.JobSpec(
        runs=runs, repo=str(root) if root else None, kind=args.kind, target=args.target,
        accelerator=args.accelerator, account=args.account, max_hours=args.max_hours, budget_cu=args.budget_cu,
        high_mem=args.high_mem, snapshot_mode=args.snapshot_mode, includes=args.include, env_mode=args.env_mode,
        keep_frameworks=args.keep_frameworks, setup=args.setup, datasets=args.data, experiment=args.experiment,
        keep_runtime=args.keep_runtime, fetch_checkpoints=args.fetch_checkpoints, max_fetch_mb=args.max_fetch_mb,
        require_drive=args.require_drive, use_drive=args.use_drive, secret_env=args.secret_env,
        fallback_accelerators=[a.upper() for a in args.fallback_gpu], capacity_wait_minutes=args.capacity_wait,
        stage_hf_cache=hf in ("stage", "both"), persist_hf_cache=hf in ("persist", "both"),
        params_b=args.params_b, method=args.method, precision=args.precision, vram_gb=args.vram_gb,
        ram_gb=args.ram_gb, needs_cuda=args.needs_cuda, stop_on_failure=not args.continue_on_failure,
        schedule_mode=getattr(args, "schedule_mode", None), authorized_accounts=auth_accts,
        priority=int(getattr(args, "priority", 50)), queue_if_busy=bool(getattr(args, "enqueue", False)),
        adopt_existing=bool(getattr(args, "adopt_existing", False) or getattr(args, "adopt_endpoint", None)),
        adopt_endpoint=getattr(args, "adopt_endpoint", None),
        local_shell=getattr(args, "local_shell", "auto"),
    )


def _command(args) -> str:
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("rcx: give the command after `--`, e.g. rcx run -- python train.py")
    import shlex

    return cmd[0] if len(cmd) == 1 else shlex.join(cmd)


def _argv(args) -> list[str] | None:
    """The command as separate arguments (Windows local runs start them without any shell); None for one string."""
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    return list(cmd) if host.name == "windows" and len(cmd) > 1 else None


_JSON: list = []


def _json(args, data) -> bool:
    """In --json mode, queue `data` for stdout and tell the caller to skip human output."""
    if getattr(args, "json", False):
        _JSON.append(data)
        return True
    return False


# ------------------------------------------------------------- commands ----

def cmd_run(args) -> int:
    from rcx import jobs, ledger, router

    spec = _spec_from(args, [{"id": "r0", "command": _command(args)} | ({"argv": a} if (a := _argv(args)) else {})])
    d = router.route(jobs._workload(spec))
    if d.target != "colab":
        print(f"rcx: route -> local {d.target.upper()}: " + "; ".join(d.reasons))
        if args.dry_run:
            _json(args, {"route": asdict(d), "jobs": [], "dry_run": True,
                         "selected_account": None, "selected_accelerator": d.accelerator})
            return 0
        rc = jobs.run_local(spec, d, detach=args.detach)
        _json(args, {"route": asdict(d), "local_exit_code": rc,
                     "selected_account": None, "selected_accelerator": d.accelerator})
        return rc
    ids = jobs.submit([spec], dry_run=args.dry_run, wait=args.wait, enqueue_only=bool(args.enqueue))
    j = ledger.get_job(ids[0]) if ids else None
    res = (j.get("result") or {}) if j else {}
    _json(args, {
        "route": asdict(d),
        "jobs": ids or [],
        "job_id": ids[0] if ids else None,
        "selected_account": j["account"] if j else None,
        "selected_accelerator": j["accelerator"] if j else d.accelerator,
        "state": j["state"] if j else None,
        "scheduling": res.get("scheduling"),
        "estimated_resources": {"max_hours": j["max_hours"], "budget_cu": j["budget_cu"],
                                "vram_est_gb": d.vram_est_gb} if j else None,
        "dry_run": bool(args.dry_run),
    })
    return 0


def cmd_sweep(args) -> int:
    from rcx import config, jobs, ledger, router

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    runs = jobs.sweep_runs(_command(args), args.grid, seeds, _argv(args))
    print(f"rcx: sweep with {len(runs)} run(s)")
    spec = _spec_from(args, runs)
    d = router.route(jobs._workload(spec))
    if d.target != "colab":
        if args.dry_run:
            _json(args, {"route": asdict(d), "runs": len(runs), "jobs": [], "dry_run": True})
            return 0
        rc = jobs.run_local(spec, d, detach=args.detach)
        _json(args, {"route": asdict(d), "runs": len(runs), "local_exit_code": rc})
        return rc
    n = max(1, min(args.parallel, len(runs)))
    if args.accounts:
        accts = [a.strip() for a in args.accounts.split(",") if a.strip()]
        for a in accts:
            config.account(a, require_enabled=True)
    else:
        accts = [spec.account]
    specs = []
    for i in range(n):
        chunk = runs[i::n]
        s = _spec_from(args, chunk)
        s.account = accts[i % len(accts)]
        s.authorized_accounts = []
        s.experiment = args.experiment
        specs.append(s)
    ids = jobs.submit(specs, dry_run=args.dry_run, wait=args.wait, enqueue_only=bool(args.enqueue))
    job_rows = [ledger.get_job(jid) for jid in (ids or [])]
    _json(args, {
        "runs": len(runs),
        "jobs": ids or [],
        "assignments": [{"job_id": j["id"], "account": j["account"], "accelerator": j["accelerator"],
                         "state": j["state"]} for j in job_rows if j],
        "dry_run": bool(args.dry_run),
    })
    return 0


def cmd_plan(args) -> int:
    from rcx import jobs

    spec = _spec_from(args, [{"id": "r0", "command": _command(args)}])
    p = jobs.plan(spec)
    if not _json(args, p):
        print(jobs.format_plan(p))
        sched = p.get("scheduling") or {}
        if sched.get("rationale"):
            print("scheduling:")
            for ln in sched["rationale"][-3:]:
                print(f"  - {ln}")
    return 0


def cmd_accounts(args) -> int:
    from rcx import config, inventory, registry, util

    act = args.action
    if act == "list":
        accts = list(config.accounts(include_disabled=not args.enabled_only).values())
        vr = registry.validate()
        if _json(args, {"accounts": [asdict(a) for a in accts], "validation": vr.to_dict()}):
            return 0 if vr.ok else 1
        rows = [[a.name, a.role, "yes" if a.enabled else "NO", a.provider, a.email or "(unset)",
                 a.priority, a.max_concurrent or config.budget()["max_concurrent_per_account"],
                 ",".join(a.tags) or "-"] for a in accts]
        print(util.table(rows, ["account", "role", "enabled", "provider", "email", "prio", "max-conc", "tags"]))
        if not vr.ok:
            print("\nVALIDATION ERRORS:\n  - " + "\n  - ".join(vr.errors))
            return 1
        return 0
    if act == "validate":
        vr = registry.validate()
        if _json(args, vr.to_dict()):
            return 0 if vr.ok else 1
        print(f"registry valid: {'yes' if vr.ok else 'NO'} ({vr.enabled_count}/{vr.total_count} enabled; "
              f"primary={vr.primary_account})")
        for e in vr.errors:
            print(f"  ERROR: {e}")
        for w in vr.warnings:
            print(f"  WARN:  {w}")
        return 0 if vr.ok else 1
    if act in ("status", "show"):
        names = [args.account] if args.account else None
        items = inventory.probe_all(live=args.live, account_names=names, include_disabled=not args.enabled_only)
        data = [x.to_dict() for x in items]
        if _json(args, data[0] if (act == "show" and data) else data):
            return 0
        rows = []
        for x in items:
            bal = "-" if x.balance_cu is None else f"{x.balance_cu:.1f}"
            rate = "-" if x.burn_rate_cu_hr is None else f"{x.burn_rate_cu_hr:.2f}"
            slots = f"{int(x.active_assignments or 0)}+{x.reserved_slots}/{x.constraints.get('max_concurrent', '?')}"
            rows.append([x.account, x.role, "yes" if x.enabled else "NO", x.health,
                         "yes" if x.auth_verified else "NO", bal, rate, slots,
                         ",".join(x.effective_accelerators[:5]) or "-", (x.last_sync_error or x.auth_detail)[:48]])
        print(util.table(rows, ["account", "role", "en", "health", "auth", "CU", "CU/h", "slots", "eligible", "detail"]))
        return 0
    if act == "add":
        if not args.account or not args.email:
            raise SystemExit("rcx: accounts add ALIAS --email EMAIL")
        res = registry.add_account(
            args.account, email=args.email, role=args.role, enabled=not args.disabled,
            provider=args.provider, plan=args.plan, drive_root=args.drive_root,
            local_drive_mount=args.local_drive_mount or "", priority=args.priority,
            max_concurrent=args.max_concurrent, reserve_cu=args.reserve_cu,
            max_job_cu=args.max_job_cu, max_job_hours=args.max_job_hours,
            monthly_cu_cap=args.monthly_cu_cap,
            allowed_accelerators=args.allow_gpu or (), denied_accelerators=args.deny_gpu or (),
            tags=args.tag or (), notes=args.note or "",
            quota_project=getattr(args, "quota_project", None) or "",
        )
        if not _json(args, res):
            print(f"added account '{args.account}' ({args.role}, enabled={not args.disabled}); "
                  f"next: rcx auth login {args.account}")
        return 0
    if act == "enable":
        if not args.account:
            raise SystemExit("rcx: accounts enable ALIAS")
        res = registry.set_enabled(args.account, True)
        if not _json(args, res):
            print(f"enabled account '{args.account}'")
        return 0
    if act == "disable":
        if not args.account:
            raise SystemExit("rcx: accounts disable ALIAS")
        res = registry.set_enabled(args.account, False)
        if not _json(args, res):
            print(f"disabled account '{args.account}'")
        return 0
    if act == "remove":
        if not args.account:
            raise SystemExit("rcx: accounts remove ALIAS")
        res = registry.remove_account(args.account, force=args.force)
        if not _json(args, res):
            print(f"removed account '{args.account}' from config.toml (stored credentials and ledger history kept)")
        return 0
    raise SystemExit(f"rcx: unknown accounts action {act}")


def cmd_capacity(args) -> int:
    from rcx import inventory, util

    names = [a.strip() for a in args.account.split(",") if a.strip()] if args.account else None
    summary = inventory.fleet_summary(live=args.live, account_names=names)
    if args.accelerator:
        acc_u = args.accelerator.upper()
        summary["filter_accelerator"] = acc_u
        summary["matching_accounts"] = [
            a["account"] for a in summary["accounts"]
            if a["enabled"] and acc_u in (a.get("effective_accelerators") or [])
        ]
    if _json(args, summary):
        return 0
    agg = summary["aggregate"]
    print(f"fleet: {agg['healthy_accounts']}/{agg['enabled_accounts']} healthy enabled accounts "
          f"({agg['total_accounts']} configured) | active runtimes: {agg['total_active_runtimes']} | "
          f"reserved slots: {agg['total_reserved_slots']} | free slots: {agg['total_available_slots']}")
    if agg["total_balance_cu"] is not None:
        print(f"total balance (observability only, non-transferable): {agg['total_balance_cu']:.2f} CU | "
              f"burn: {agg['total_burn_rate_cu_hr']:.2f} CU/h")
    rows = []
    for a in summary["accounts"]:
        bal = "-" if a["balance_cu"] is None else f"{a['balance_cu']:.1f}"
        avail_cu = "-" if a["available_cu_after_reserve"] is None else f"{a['available_cu_after_reserve']:.1f}"
        rows.append([
            a["account"], a["role"], a["health"], bal, avail_cu,
            f"{a['available_slots']}/{a['constraints'].get('max_concurrent', '?')}",
            ",".join(a["effective_accelerators"]) or "-",
        ])
    print(util.table(rows, ["account", "role", "health", "balance CU", "spendable CU", "free slots", "eligible accels"]))
    loc = summary["local"]
    print(f"\nlocal: {loc['platform']}/{loc['machine']} ({loc['cpu_count']} CPUs, "
          f"devices={','.join(loc['devices'])}, usable_gpu={loc['usable_gpu_gb']:g} GB, "
          f"active_local_jobs={loc['active_local_jobs']})")
    q = summary["queue"]
    print(f"queue: {q['queued']} queued, {q['claimed']} claimed")
    return 0


def cmd_queue(args) -> int:
    from rcx import jobs, queue_mgr, util

    act = args.action or "list"
    if act == "dispatch":
        dispatched = jobs.dispatch_queue(account=args.account)
        if not _json(args, {"dispatched": dispatched}):
            print(f"dispatched {len(dispatched)} job(s): {', '.join(dispatched) or 'none'}")
        return 0
    if act == "cancel":
        if not args.job:
            raise SystemExit("rcx: queue cancel JOB")
        jobs.stop(args.job)
        _json(args, {"cancelled": args.job})
        return 0
    items = queue_mgr.list_queue(account=args.account)
    if _json(args, {"queue": items, "reservations": queue_mgr.active_reservations(args.account)}):
        return 0
    if not items:
        print("queue is empty")
        return 0
    rows = [[q["job_id"], q["state"], q["priority"], q["account"], q["accelerator"], q["attempts"],
             util.iso(q["created"]), (q.get("reason") or "")[:50]] for q in items]
    print(util.table(rows, ["job", "state", "prio", "account", "accel", "tries", "queued", "reason"]))
    return 0


def cmd_config(args) -> int:
    from rcx import registry

    if args.action == "validate":
        vr = registry.validate()
        if not _json(args, vr.to_dict()):
            print(f"config valid: {'yes' if vr.ok else 'NO'} (primary={vr.primary_account}, "
                  f"{vr.enabled_count}/{vr.total_count} enabled)")
            for e in vr.errors:
                print(f"  ERROR: {e}")
            for w in vr.warnings:
                print(f"  WARN:  {w}")
        return 0 if vr.ok else 1
    if args.action == "migrate":
        res = registry.migrate_config(dry_run=args.dry_run)
        if not _json(args, res):
            if res.get("already_current"):
                print(f"config.toml is already at schema {res['schema']}; nothing to migrate")
            else:
                verb = "would migrate" if args.dry_run else "migrated"
                print(f"{verb} schema {res['from_schema']} -> {res['to_schema']}:")
                for ch in res["changes"]:
                    print(f"  - {ch}")
                if res.get("backup"):
                    print(f"backup saved to: {res['backup']}")
        return 0
    if args.action == "rollback":
        res = registry.rollback_config(args.backup)
        if not _json(args, res):
            print(f"restored config.toml from {res['restored_from']} (schema {res['schema']})")
        return 0
    raise SystemExit(f"rcx: unknown config action {args.action}")


def cmd_mcp(args) -> int:
    from rcx import mcp_server

    if args.action == "serve":
        return mcp_server.serve()
    info = mcp_server.server_info()
    if not _json(args, info):
        print(f"MCP adapter: {info['name']} v{info['version']} (protocol {info['protocol_version']}, stdio)")
        print(f"launch: {' '.join(info['launch_command'])}")
        print(f"tools ({len(info['tools'])}): {', '.join(info['tools'])}")
        print(f"resources ({len(info['resources'])}): {', '.join(info['resources'])}")
    return 0


def cmd_auth(args) -> int:
    from rcx import accounts, config, util

    if args.action == "login":
        return accounts.login(args.account or config.default_account(), force=args.force)
    if args.action == "logout":
        if not args.account:
            raise SystemExit("rcx: name the account to sign out")
        return accounts.logout(args.account)
    rows = accounts.status(live=not args.offline)
    if _json(args, rows):
        return 0
    print(util.table([[r["account"], r["role"], "yes" if r.get("enabled", True) else "NO", r["email"],
                       "yes" if r["signed_in"] else "no", "yes" if r["verified"] else "NO",
                       "-" if r.get("balance") is None else f"{r['balance']:.2f}",
                       "-" if r.get("rate") is None else f"{r['rate']:.2f}",
                       r.get("assignments", "-"), r.get("detail") or ""] for r in rows],
                     ["account", "role", "en", "email", "signed-in", "verified", "balance CU", "burn CU/h", "runtimes", "detail"]))
    print("(balance / burn rate / runtimes are provider-reported by `colab usage`)")
    return 0


def cmd_usage(args) -> int:
    from rcx import budget, config, ledger, util

    rows, data = [], []
    target_accts = [args.account] if args.account else list(config.accounts(include_disabled=True))
    total_bal = 0.0
    have_bal = False
    for name in target_accts:
        acct = config.account(name)
        if not acct.enabled and not args.account:
            rows.append([name, "-", "-", "-", "disabled"])
            data.append({"account": name, "enabled": False, "role": acct.role})
            continue
        try:
            u = budget.balance(name, max_age_s=0 if args.live else 600)
            total_bal += u.balance
            have_bal = True
            rows.append([name, f"{u.balance:.2f}", f"{u.rate_hourly:.2f}", u.assignments,
                         f"{ledger.estimated_month_cu(name):.2f}"])
            data.append({"account": name, "role": acct.role, "enabled": acct.enabled,
                         "balance_cu": u.balance, "burn_cu_per_hour": u.rate_hourly,
                         "active_runtimes": u.assignments, "source": "provider (colab usage)",
                         "month_cu_local_estimate": ledger.estimated_month_cu(name)})
        except Exception as e:
            rows.append([name, "-", "-", "-", f"unavailable: {e}"[:60]])
            data.append({"account": name, "role": acct.role, "enabled": acct.enabled, "error": str(e)})
    if _json(args, data):
        return 0
    print(util.table(rows, ["account", "balance CU [provider]", "burn CU/h [provider]", "runtimes [provider]",
                            "this month CU [local estimate]"]))
    if have_bal and len(target_accts) > 1:
        print(f"(observability total across enabled accounts: {total_bal:.2f} CU — balances are independent and non-transferable)")
    if args.history:
        for name in target_accts:
            hist = ledger.usage_history(name, since=time.time() - args.history * 86400)
            print(f"\n{name}: {len(hist)} samples in the last {args.history} day(s)")
            for h in hist[-40:]:
                print(f"  {util.iso(h['ts'])}  balance {h['balance']:8.2f}  rate {h['rate_hourly']:5.2f}  "
                      f"runtimes {h['assignments']}")
    return 0


def cmd_budget(args) -> int:
    from rcx import budget, config, util

    b = config.budget()
    if _json(args, {"accounts": budget.summary(), "policy": dict(b)}):
        return 0
    rows = []
    for r in budget.summary():
        dep = r["inferred_deposits"]
        rows.append([r["account"], r["role"], "yes" if r["enabled"] else "NO",
                     "-" if r["balance"] is None else f"{r['balance']:.2f}",
                     util.iso(r["sampled"]), f"{r['month_est']:.2f}", f"{r['reserved_cu']:.1f}",
                     r["allocation"] or "unknown", r["renewal_day"] or "unknown",
                     f"{util.iso(dep[-1][0])} (+{dep[-1][1]:.0f})" if dep else "-"])
    print(util.table(rows, ["account", "role", "en", "last balance [provider]", "sampled", "month CU [est]",
                            "reserved CU", "allocation [decl]", "renewal [decl]", "last deposit [inferred]"]))
    print(f"\npolicy: reserve {b['reserve_cu']} CU | per-job <= {b['max_job_cu']} CU, <= {b['max_job_hours']} h | "
          f"<= {b['max_concurrent_per_account']} runtimes/account | idle stop {b['idle_stop_minutes']} min | "
          f"monthly caps {dict(b.get('monthly_cu', {}))}")
    print(f"edit {paths.CONFIG} to change; rcx never buys compute units.")
    return 0


def cmd_gpus(args) -> int:
    from concurrent.futures import ThreadPoolExecutor

    from rcx import budget, colabcli, config, failures, ledger, util

    accts = list(config.enabled_accounts().keys())
    elig: dict[str, dict | None] = {}
    if len(accts) > 1:
        workers = max(1, min(int(config.resilience().get("probe_max_workers", 4)), len(accts)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(colabcli.eligibility, name, refresh=True): name for name in accts}
            for fut, name in futs.items():
                try:
                    elig[name] = fut.result(timeout=35)
                except Exception:
                    elig[name] = colabcli.eligibility(name, refresh=False)
    else:
        for name in accts:
            elig[name] = colabcli.eligibility(name, refresh=True)

    rows, data = [], []
    for acc, info in config.accelerator_catalog().items():
        r = budget.rate_for(acc)
        obs = ledger.observed_gpu(acc)
        el = {n: colabcli.accelerator_eligible(elig.get(n), acc) for n in accts}
        breakers = {n: failures.breaker_status(n, acc) for n in accts}
        data.append({"accelerator": acc, "kind": info["kind"], "nominal_mem_gb": info["mem_gb"],
                     "observed_gpu": dict(obs) if obs else None, "cu_per_hour": r.cu_per_hour,
                     "rate_source": r.source, "eligible": el, "breakers": breakers,
                     "last_allocation": {n: (dict(a) if (a := ledger.last_availability(n, acc)) else None)
                                         for n in accts}})
        avail = []
        for name in accts:
            a = ledger.last_availability(name, acc)
            brk = breakers[name]
            btag = f"[OPEN {brk['cooldown_remaining_s']:.0f}s]" if brk["state"] == "open" else ""
            if a:
                st = ledger.availability_streak(name, acc)
                streak = (f" ({st['count']}x since {util.iso(st['since'])[11:16]})"
                          if st["count"] > 1 and not st["ok"] else "")
                avail.append(f"{name}:{'ok' if a['ok'] else 'NO'}@{util.iso(a['ts'])[5:]}{streak}{btag}")
            elif btag:
                avail.append(f"{name}:{btag}")
        el_txt = " ".join(f"{n}:{'yes' if v else ('NO' if v is False else '?')}" for n, v in el.items())
        rows.append([acc, info["kind"], f"{info['mem_gb']:g}" + (f" ({obs['mem_mb']//1024} seen)" if obs else ""),
                     el_txt, f"{r.cu_per_hour:.2f}", r.source[:42], " ".join(avail) or "never tried"])
    if _json(args, data):
        return 0
    print(util.table(rows, ["accel", "kind", "mem GB", "eligible [provider]", "CU/h", "rate source",
                            "last allocation attempt / breaker"]))
    print("\nAvailability is only known when Google allocates a runtime; nothing here is a promise.")
    return 0


def cmd_jobs(args) -> int:
    from rcx import ledger, util

    js = ledger.list_jobs(limit=args.limit, account=getattr(args, "account", None))
    if not args.all:
        js = [j for j in js if j["created"] > time.time() - 7 * 86400]
    if _json(args, js):
        return 0
    rows = [[j["id"], j["state"], j["target"], j["account"] or "-", j["accelerator"],
             util.iso(j["created"]), f"{j['est_cu'] or 0:.2f}", Path(j["repo"] or "-").name] for j in js]
    print(util.table(rows, ["job", "state", "target", "account", "accel", "created", "CU est", "repo"]))
    return 0


def cmd_status(args) -> int:
    from rcx import failures, jobs, ledger, queue_mgr, util

    if not args.job:
        active = ledger.list_jobs(states=jobs.ACTIVE)
        rts = [dict(r) for r in ledger.open_runtimes()]
        q = queue_mgr.list_queue()
        res_list = queue_mgr.active_reservations()
        if _json(args, {"active_jobs": active, "open_runtimes": rts, "queue": q, "reservations": res_list}):
            return 0
        print(f"active jobs: {len(active)} (queued: {len(q)})")
        for j in active:
            st = util.read_json(paths.RUNS / j["id"] / "status.json", {}) or {}
            print(f"  {j['id']} {j['state']:<12} {j['account']}/{j['accelerator']} ~{j['est_cu'] or 0:.2f} CU"
                  f" remote={st.get('state', '-')} elapsed={util.dur(st.get('elapsed_s'))}")
        print(f"open runtimes (ledger): {len(rts)}")
        for r in rts:
            print(f"  {r['account']}/{r['session']} {r['accelerator']} since {util.iso(r['created'])} "
                  f"({r['source']}, {r['rate_hourly'] or 0:.2f} CU/h)")
        return 0
    j = ledger.get_job(args.job)
    if not j:
        raise SystemExit(f"rcx: unknown job {args.job}")
    st = util.read_json(paths.RUNS / j["id"] / "status.json", {}) or {}
    out_dir = paths.RUNS / j["id"] / ("outputs" if j["target"] == "colab" else "run")
    res = j.get("result") or {}
    art = res.get("artifacts") or {}
    skipped_outputs = [s for s in (art.get("skipped") or []) if not str(s[2]).startswith("checkpoint")]
    brk = failures.breaker_status(j["account"], j["accelerator"]) if j.get("account") else None
    q_item = queue_mgr.get_queue_item(j["id"])
    fclass = res.get("failure_classification")
    payload = {
        "job_id": j["id"],
        "state": j["state"],
        "selected_account": j.get("account"),
        "selected_accelerator": j.get("accelerator"),
        "scheduling_rationale": (res.get("scheduling") or {}).get("rationale"),
        "estimated_resources": {"est_cu": j.get("est_cu"), "budget_cu": j.get("budget_cu"),
                                "max_hours": j.get("max_hours")},
        "failure_classification": fclass,
        "retry_status": res.get("retry_status"),
        "circuit_breaker": brk,
        "queue_item": q_item,
        "artifact_locations": {
            "local_outputs": str(out_dir) if out_dir.exists() else None,
            "primary_copy": res.get("primary_copy"),
            "drive_api_folder": res.get("drive_api_folder"),
        },
        "action_hint": (fclass or {}).get("action_hint"),
        "job": j,
        "remote_status": st,
        "outputs_dir": str(out_dir) if out_dir.exists() else None,
        "skipped_outputs": skipped_outputs,
    }
    if _json(args, payload):
        return 0
    print(json.dumps({k: j[k] for k in ("id", "state", "target", "account", "accelerator", "session", "repo",
                                        "snapshot_hash", "est_cu", "budget_cu", "max_hours")}, indent=1, default=str))
    if fclass:
        print(f"failure: [{fclass.get('kind')}] {fclass.get('summary')}")
        if fclass.get("action_hint"):
            print(f"  hint: {fclass['action_hint']}")
    if res.get("retry_status"):
        rs = res["retry_status"]
        print(f"retry: attempt {rs.get('attempt')}, backoff {rs.get('backoff_s')}s, next {util.iso(rs.get('next_try'))}")
    if out_dir.exists():
        print(f"outputs: {out_dir}")
    if skipped_outputs:
        print(f"WARNING: {len(skipped_outputs)} output file(s) were skipped during fetch (run `rcx pull {j['id']}`):")
        for rel, sz, why in skipped_outputs[:10]:
            print(f"  - {rel} ({util.human_mb(sz)}, {why})")
    if j.get("result"):
        print("result:", json.dumps(j["result"], indent=1, default=str)[:3000])
    if st:
        print(f"remote: {st.get('state')} elapsed {util.dur(st.get('elapsed_s'))} gpus "
              f"{[(g['name'], g['util_pct'], g['memory_used_mb']) for g in st.get('gpus', [])]}")
        for rid, r in st.get("runs", {}).items():
            print(f"  run {rid}: {r.get('state')} exit={r.get('exit_code', '-')}  {r.get('command', '')[:100]}")
        for ts, msg in st.get("events", [])[-8:]:
            print(f"  [{util.iso(ts)}] {msg}")
    return 0


def cmd_logs(args) -> int:
    from rcx import colabcli, jobs, ledger, util

    j = ledger.get_job(args.job)
    if not j:
        raise SystemExit(f"rcx: unknown job {args.job}")
    jd = paths.RUNS / j["id"]
    engine_log = jd / "engine.log"
    while True:
        run_id = args.run
        if j["target"] != "colab":
            p = jd / "run" / (run_id or "r0") / "logs" / "stdout.log"
            print("\n".join(p.read_text(errors="replace").splitlines()[-args.n:]) if p.exists() else "(no log)")
        elif j["state"] in jobs.TERMINAL:
            logs = sorted((jd / "outputs").glob(f"{run_id or '*'}/logs/stdout.log"))
            for p in logs:
                print(f"==> {p.relative_to(jd)}")
                print("\n".join(p.read_text(errors="replace").splitlines()[-args.n:]))
            if not logs and engine_log.exists():
                print("==> engine.log")
                print("\n".join(engine_log.read_text(errors="replace").splitlines()[-args.n:]))
            elif not logs:
                print("(no fetched logs; see `rcx status` for the error)")
        else:
            st = util.read_json(jd / "status.json", {}) or {}
            tail_matches = (run_id is None or run_id == st.get("current_run"))
            if not st and j["state"] in ("queued", "approved", "waiting", "provisioning", "uploading", "launching"):
                print("==> engine.log")
                print("\n".join(engine_log.read_text(errors="replace").splitlines()[-args.n:])
                      if engine_log.exists() else "(engine log not available yet)")
            elif tail_matches and args.n <= 80 and st.get("tail"):
                print("\n".join(st["tail"][-args.n:]))
            else:
                rid = run_id or next((k for k, v in st.get("runs", {}).items() if v.get("state") == "running"), "r0")
                tmp = jd / f"live-{rid}.log"
                ok = colabcli.download_file(j["account"], j["session"],
                                            f"{jobs.REMOTE_ROOT}/{j['id']}/run/{rid}/logs/stdout.log",
                                            tmp, timeout=180, retries=2, quiet_missing=True)
                if ok and tmp.exists():
                    print("\n".join(tmp.read_text(errors="replace").splitlines()[-args.n:]))
                else:
                    shown = False
                    for fname in ("setup.log", "runner.log"):
                        ftmp = jd / f"live-{fname}"
                        if colabcli.download_file(j["account"], j["session"],
                                                  f"{jobs.REMOTE_ROOT}/{j['id']}/{fname}",
                                                  ftmp, timeout=120, retries=1, quiet_missing=True):
                            print(f"==> {fname}")
                            print("\n".join(ftmp.read_text(errors="replace").splitlines()[-args.n:]))
                            shown = True
                            break
                    if not shown and engine_log.exists():
                        print("==> engine.log")
                        print("\n".join(engine_log.read_text(errors="replace").splitlines()[-args.n:]))
                    elif not shown:
                        print("(log not available yet)")
        if not args.follow or j["state"] in jobs.TERMINAL:
            return 0
        time.sleep(30)
        j = ledger.get_job(args.job)
        print("-" * 60)


def cmd_wait(args) -> int:
    from rcx import jobs, ledger

    state = jobs.wait_for(args.job, timeout=args.timeout)
    j = ledger.get_job(args.job) or {}
    res = j.get("result") or {}
    art = res.get("artifacts") or {}
    out_dir = paths.RUNS / j["id"] / ("outputs" if j.get("target") == "colab" else "run") if j.get("id") else None
    _json(args, {
        "job_id": j.get("id", args.job), "state": state, "est_cu": j.get("est_cu"),
        "selected_account": j.get("account"), "selected_accelerator": j.get("accelerator"),
        "failure_classification": res.get("failure_classification"),
        "outputs_dir": str(out_dir) if out_dir and out_dir.exists() else None,
        "skipped": art.get("skipped") or [], "persistence": res.get("persistence"),
    })
    return 0 if state == "succeeded" else (0 if state not in jobs.TERMINAL else 1)


def cmd_public_api(args) -> int:
    from rcx import colabcli, config, gdrive, registry, util

    names = [args.account] if args.account else list(config.enabled_accounts())
    results = []
    any_fail = False
    for name in names:
        acct = config.account(name)
        proj = (args.project or "").strip() if args.account else ""
        if not proj:
            proj = acct.quota_project.strip()
        if not proj and args.action == "setup":
            # Auto-detect the account's existing Drive OAuth client GCP project from Keychain if present.
            try:
                cc = gdrive.client_config(name) or {}
                inner = cc.get("installed") or cc.get("web") or cc
                if isinstance(inner, dict) and inner.get("project_id"):
                    proj = str(inner["project_id"]).strip()
            except Exception:
                pass
        if not proj:
            rec = {
                "account": name, "ok": False, "project": None,
                "error": "no quota_project configured (pass --project GCP_PROJECT_ID)",
            }
            results.append(rec)
            any_fail = True
            continue
        try:
            if args.action == "setup":
                res = colabcli.public_enable_service(name, quota_project=proj)
                if res.get("ok"):
                    registry.update_account(name, quota_project=proj)
            else:
                res = colabcli.public_probe(name, quota_project=proj)
        except colabcli.ColabError as e:
            res = {"ok": False, "project": proj, "error": str(e)}
        rec = {"account": name, **res}
        results.append(rec)
        if not rec.get("ok"):
            any_fail = True

    if _json(args, results[0] if (args.account and results) else results):
        return 0 if not any_fail else 1
    rows = []
    for r in results:
        specs = r.get("eligible_specs") or []
        gpus = sorted({s.get("accelerator") for s in specs if s.get("variant") == "VARIANT_GPU" and s.get("accelerator")})
        rows.append([
            r["account"],
            r.get("project") or "-",
            "yes" if r.get("ok") else "NO",
            r.get("subscription_tier") or "-",
            ",".join(gpus) or "-",
            len(r.get("active_runtimes") or []) if r.get("ok") else "-",
            (r.get("message") or r.get("error") or r.get("reason") or "")[:60],
        ])
    print(util.table(rows, ["account", "quota_project", "ready", "tier", "eligible GPUs", "active", "detail"]))
    return 0 if not any_fail else 1


def cmd_adopt(args) -> int:
    from rcx import jobs

    res = jobs.adopt(args.job, account=args.account, endpoint=args.endpoint)
    if not _json(args, res):
        print(f"rcx: requested adoption of {res['account']}/{res['endpoint']} ({res['accelerator']}) "
              f"for job {res['job_id']}; engine will attach within seconds")
    return 0


def cmd_stop(args) -> int:
    from rcx import jobs, ledger

    jobs.stop(args.job, now=args.now)
    j = ledger.get_job(args.job)
    _json(args, {"job_id": args.job, "state": j["state"] if j else None, "now": bool(args.now)})
    return 0


def cmd_resume(args) -> int:
    from rcx import jobs

    ids = jobs.resume(args.job, max_hours=args.max_hours, accelerator=args.gpu,
                      account=getattr(args, "account", None))
    _json(args, {"jobs": ids or []})
    return 0


def cmd_pull(args) -> int:
    from rcx import jobs

    res = jobs.pull_artifacts(args.job, checkpoints=args.checkpoints, path_filter=args.path, max_mb=args.max_mb)
    if not _json(args, res):
        print(f"pulled {res['downloaded_files']} file(s) ({util.human_mb(res['bytes'])}) to {res['dir']} "
              f"[{res['source']}]"
              + (f"; {len(res['skipped'])} skipped" if res.get("skipped") else ""))
    return 0 if not res.get("mismatched_files") else 1


def cmd_runs(args) -> int:
    from rcx import jobs

    victims = jobs.prune_runs(older_than_days=args.older_than, apply=args.apply)
    total_b = sum(v["bytes"] for v in victims)
    if not _json(args, {"applied": bool(args.apply), "count": len(victims), "bytes": total_b, "runs": victims}):
        verb = "deleted" if args.apply else "would delete (dry run; add --apply)"
        print(f"{verb}: {len(victims)} local run dir(s), {util.human_mb(total_b)}")
        for v in victims[:50]:
            print(f"  {v['job']}  {v['state']:<11}  {util.human_mb(v['bytes'])}")
    return 0


def cmd_monitor(args) -> int:
    from rcx import jobs

    pid = jobs.spawn_engine(args.job)
    print(f"engine restarted (pid {pid})")
    return 0


def cmd_execute(args) -> int:
    from rcx import jobs

    return jobs.Engine(args.job).run()


def cmd_approve(args) -> int:
    from rcx import approval, config

    accts = [a.strip() for a in (args.accounts or config.default_account()).split(",")]
    for a in accts:
        config.account(a, require_enabled=True)
    g = approval.create_grant(accounts=accts, accelerators=args.gpus.split(","), max_jobs=args.max_jobs,
                              max_cu=args.max_cu, max_hours_per_job=args.max_hours, hours_valid=args.valid_hours,
                              repos=args.repo or None, note=args.note)
    print(f"grant {g['id']} active until {time.strftime('%Y-%m-%d %H:%M', time.localtime(g['expires']))}")
    return 0


def cmd_grants(args) -> int:
    from rcx import approval, util

    if args.revoke:
        print("revoked" if approval.revoke_grant(args.revoke) else "not found")
        return 0
    if _json(args, approval.list_grants()):
        return 0
    rows = [[g["id"], "active" if g["active"] else ("REVOKED" if g["revoked"] else
                                                     ("BAD-SIG" if not g["valid_sig"] else "spent/expired")),
             ",".join(g["accounts"]), ",".join(g["accelerators"]), f"{g['used_jobs']}/{g['max_jobs']}",
             f"{g['used_cu']:.1f}/{g['max_cu']:g}", f"{g['max_hours_per_job']:g}h", util.iso(g["expires"])]
            for g in approval.list_grants()]
    print(util.table(rows, ["grant", "status", "accounts", "accel", "jobs", "CU", "h/job", "expires"]))
    return 0


def cmd_repo(args) -> int:
    from rcx import approval, snapshot, util

    if args.action == "list":
        if _json(args, approval.list_repos()):
            return 0
        rows = [[r["path"], r["classification"], util.iso(r["authorized"]),
                 "revoked" if r.get("revoked") else ("ok" if r["valid_sig"] else "BAD-SIG")]
                for r in approval.list_repos()]
        print(util.table(rows, ["repository", "class", "authorised", "status"]))
        return 0
    if args.action == "revoke" and args.tree:
        root = Path(args.path or os.getcwd()).expanduser().resolve()
        print("revoked" if approval.revoke_repo(str(root)) else "was not authorised")
        return 0
    if args.action == "authorize" and args.tree:
        root = Path(args.path or os.getcwd()).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"rcx: {root} is not a directory")
        approval.authorize_repo(str(root), args.classification, args.note, tree=True)
        print(f"authorised every repository under {root} ({args.classification})")
        return 0
    root = snapshot.repo_root(args.path or os.getcwd())
    if not root:
        raise SystemExit("rcx: not a git repository (use --tree to authorise a folder of repositories)")
    if args.action == "authorize":
        approval.authorize_repo(str(root), args.classification, args.note)
        print(f"authorised {root} ({args.classification})")
    else:
        print("revoked" if approval.revoke_repo(str(root)) else "was not authorised")
    return 0


def cmd_snapshot(args) -> int:
    from rcx import snapshot

    out = Path(args.out) if args.out else None
    snap = snapshot.build(args.repo or os.getcwd(), mode=args.mode, includes=args.include,
                          out_dir=out, write=bool(out))
    if _json(args, snap.manifest() | {"excluded": snap.excluded, "blocked": snap.blocked,
                                      "warnings": snap.warnings}):
        return 1 if snap.blocked else 0
    print(snap.summary())
    if args.show:
        for f in snap.files:
            print(f"  + {f['path']}  {f['size']}  {f['sha256'][:12]}  [{f['source']}]")
        for e in snap.excluded:
            print(f"  - {e['path']}  ({e['reason']})")
        for b in snap.blocked:
            print(f"  ! {b['path']}  ({b['reason']})")
    return 1 if snap.blocked else 0


def cmd_storage(args) -> int:
    from rcx import config, storage, util

    if args.action == "init":
        root = storage.init()
        print(f"storage ready: {root}")
    elif args.action == "status":
        s = storage.usage_summary()
        if _json(args, s):
            return 0
        print(f"primary storage root: {s['root'] or 'NOT MOUNTED'}")
        if storage.mode() == "api":
            print("  (no Drive for desktop here: rcx reads and writes the primary Drive through the Drive API)")
        for k, v in s.get("sections", {}).items():
            print(f"  {k:<10} {util.human_mb(v)}")
        if "volume_free_bytes" in s:
            print(f"  (Drive volume reports {util.human_mb(s['volume_free_bytes'])} free)")
    elif args.action == "quota":
        data = {name: storage.quota(name) for name in ([args.account] if args.account else list(config.accounts()))}
        if _json(args, data):
            return 0
        for name, obs in data.items():
            if not obs:
                print(f"{name} ({config.account(name).email}): quota unknown here (needs Drive API access, `rcx drive "
                      f"login {name}`, or Drive for desktop)")
            for q in obs:
                lim, rem = (util.human_mb(q[k]) if q[k] is not None else "none reported"
                            for k in ("limit_bytes", "remaining_bytes"))
                print(f"{name} ({config.account(name).email}): limit {lim}, "
                      f"used {util.human_mb(q['used_bytes'])}, free {rem}  "
                      f"[{q['source']}; {util.iso(q['ts'])}]")
    elif args.action == "prune":
        victims = storage.prune_checkpoints(args.keep_last, apply=args.apply)
        print(("deleted" if args.apply else "would delete (dry run; add --apply)") + f": {len(victims)}")
        for v in victims[:50]:
            print(f"  {v}")
    return 0


def cmd_drive(args) -> int:
    from rcx import config, gdrive, util

    try:
        if args.action == "setup":
            if not args.account or not args.client_json:
                raise SystemExit("rcx: rcx drive setup ACCOUNT --client-json FILE (each account has its own client)")
            config.account(args.account)
            r = gdrive.import_client(args.account, args.client_json)
            if not _json(args, r):
                print(f"rcx: Drive OAuth client for {args.account} (project {r['project_id']}) stored in the {host.credential_store}"
                      + (" (secret rotated; existing consent kept)" if r["secret_rotated"] else "")
                      + f". Delete {r['source']} now.\nNext (one browser consent): rcx drive login {args.account}")
            return 0
        if args.action == "login":
            names = [args.account] if args.account else list(config.enabled_accounts())
            for n in names:
                r = gdrive.login(n)
                if not _json(args, r):
                    print(f"rcx: Drive access for {n} = {r['email']} recorded ({', '.join(r['scopes'])})")
            return 0
        if args.action == "logout":
            if not args.account:
                raise SystemExit("rcx: name the account")
            print("revoked and removed" if gdrive.logout(args.account) else "no Drive token stored")
            return 0
    except gdrive.DriveError as e:
        raise SystemExit(f"rcx: {e}") from None
    rows = gdrive.status(live=not args.offline)
    if _json(args, rows):
        return 0
    print(util.table([[r["account"], r.get("role", "-"), "yes" if r.get("enabled", True) else "NO",
                       r["email"], r["project"] or "NO", "yes" if r["token"] else "no",
                       {True: "yes", False: "NO", None: "-"}[r["verified"]], " ".join(x.rsplit("/", 1)[-1]
                                                                                    for x in r["scopes"]),
                       (r["error"] or "")[:70]] for r in rows],
                     ["account", "role", "en", "email", "client project", "token", "verified", "scopes", "detail"]))
    return 0


def cmd_data(args) -> int:
    from rcx import approval, config, gdrive, storage, util

    if args.action == "restore":
        if not (args.path and args.dest):
            raise SystemExit("rcx: rcx data restore NAME[@VERSION] DEST_FOLDER")
        r = storage.restore(args.path, args.dest)
        if not _json(args, r):
            print(f"{r['name']}@{r['version']} -> {r['dir']}: {r['verified']}/{r['files']} file(s) verified (count, size, "
                  f"SHA-256), {util.human_mb(r['bytes'])}" + (f"; {r['reused']} already there" if r["reused"] else ""))
            for f in r["renamed"]:
                print(f"  stored under a Windows-safe name: {f} -> {host.local_name(f)}")
            for f in r["failed"]:
                print(f"  FAILED {f}")
        return 0 if r["ok"] else 1
    if args.action in ("share", "unshare", "verify"):
        if not args.path:
            raise SystemExit(f"rcx: rcx data {args.action} NAME[@VERSION]")
        d = storage.dataset_resolve(args.path)
        try:
            if args.action == "verify":
                r = storage.cloud_copy_state(args.path)
                for acct, sh in (d["info"].get("shared_with") or {}).items():
                    r.setdefault("shared_with", {})[acct] = sh
                if not _json(args, r):
                    print(json.dumps(r, indent=1, default=str))
                return 0 if r.get("ok") else 1
            if args.to:
                acct = config.account(args.to, require_enabled=(args.action == "share")).name
            else:
                secondaries = list(config.secondary_accounts(include_disabled=(args.action == "unshare")))
                if len(secondaries) == 1:
                    acct = secondaries[0]
                elif len(secondaries) == 0:
                    raise SystemExit("rcx: no secondary compute accounts configured; add one with `rcx accounts add`")
                else:
                    raise SystemExit(
                        f"rcx: multiple secondary accounts configured ({', '.join(secondaries)}); "
                        "specify the target explicitly with `--to ACCOUNT`"
                    )
            if args.action == "unshare":
                r = gdrive.unshare(d["name"], d["version"], acct)
                storage.forget_share(d["name"], d["version"], acct)
            else:
                email = config.account(acct).email
                approval.human(approval.Request(
                    "dataset-share", config.primary_account(),
                    f"Share ONE dataset version READ-ONLY with {email}:\n  {d['name']}@{d['version']} "
                    f"({d['info']['files']} file(s), {util.human_mb(d['info']['bytes'])}, {d['classification']})\n"
                    f"  only the folder ResearchCompute/datasets/{d['name']}/{d['version']}; plus a shortcut in "
                    f"that account's My Drive/{config.account(config.primary_account()).drive_root}-shared"))
                r = gdrive.ensure_shared(d["name"], d["version"], acct, d["files"], d["classification"])
                storage.record_share(d["name"], d["version"], acct, r)
        except gdrive.DriveError as e:
            raise SystemExit(f"rcx: {e}") from None
        if not _json(args, r):
            print(json.dumps(r, indent=1, default=str))
        return 0 if r.get("ok", True) else 1
    if args.action == "add":
        if not (args.path and args.name):
            raise SystemExit("rcx: data add PATH --name NAME")
        r = storage.dataset_add(args.path, args.name, note=args.note, classification=args.classification)
        if _json(args, r):
            return 0
        print(f"{r['name']}@{r['version']}  {util.human_mb(r['bytes'])}  {'(deduplicated)' if r.get('dedup') else ''}")
    else:
        if _json(args, storage.dataset_list()):
            return 0
        rows = [[d["name"], d["version"] + (" *" if d["latest"] else ""), util.human_mb(d["bytes"]), d["files"],
                 util.iso(d["created"]), d.get("alias_of", "")] for d in storage.dataset_list()]
        print(util.table(rows, ["dataset", "version", "size", "files", "created", "alias of"]))
    return 0


def cmd_reap(args) -> int:
    from rcx import reaper

    actions = reaper.reap(dry_run=args.dry_run, quiet=args.quiet)
    _json(args, {"dry_run": bool(args.dry_run), "actions": actions})
    return 0


def cmd_reaper(args) -> int:
    from rcx import reaper

    if args.action == "install":
        print(f"installed {reaper.install_agent(args.interval)} (every {args.interval}s)")
    elif args.action == "uninstall":
        print("removed" if reaper.uninstall_agent() else "not installed")
    else:
        print(reaper.agent_status())
    return 0


def cmd_colab(args) -> int:
    rest = args.rest[1:] if args.rest and args.rest[0] == "--" else args.rest
    env = dict(os.environ)
    if args.account:
        env["RCX_ACCOUNT"] = args.account
    return host.exec_replace([*paths.GUARD_CMD, *rest], env)


def cmd_host(args) -> int:
    from rcx import config, hardware, hostid, storage

    if args.action == "claim":
        if args.registry:
            storage.claim_registry()
            print("this machine now writes the dataset registry of the primary Drive")
        else:
            hostid.claim()
            print(f"{paths.STATE} now belongs to this machine")
        return 0
    prim = config.primary_account()
    how = storage.mode()
    try:
        writer = storage.registry_writer() if how else {}
    except SystemExit as e:
        writer = {"error": str(e)}
    info = {"host_id": hostid.host_id(), "foreign_state": hostid.foreign_state(), **hardware.summary(),
            "credential_store": host.credential_store, "storage_mode": how, "primary": prim,
            "mount": str(storage.local_mount(prim) or "") or None, "registry_writer": writer}
    if _json(args, info):
        return 0
    print(f"host:       {info['host_id'][:8]} ({host.label})" + (f"  WARNING: {info['foreign_state']}"
                                                                 if info["foreign_state"] else ""))
    print(f"devices:    {', '.join(info['devices'])}; {info['ram_gb'] or '?'} GB RAM")
    for g in info["gpus"]:
        print(f"gpu:        {g['name']}, {g['memory_total_mb']} MB, driver {g['driver']}")
    print(f"secrets in: {info['credential_store']}")
    print(f"storage:    {({'mount': 'Drive for desktop mount', 'api': 'Google Drive API'}).get(how, 'not reachable')}"
          + (f" ({info['mount']})" if info["mount"] else ""))
    who = "unknown (" + writer["error"] + ")" if writer.get("error") else "this machine" if writer.get("this_machine") \
        else "another machine" if writer.get("host") else "nobody yet"
    print(f"registry:   written by {who}")
    return 0


def cmd_self_update(args) -> int:
    py = str(host.venv_python(paths.VENV))
    spec = "google-colab-cli" + (f"=={args.version}" if args.version else "")
    res = subprocess.run(["uv", "pip", "install", "--python", py, "-U", spec])
    if res.returncode == 0:
        from rcx import skills

        skills.install(quiet=True)
        subprocess.run([str(paths.COLAB_BIN), "version"])
    return res.returncode


def cmd_skills(args) -> int:
    from rcx import skills

    if args.action == "install":
        skills.install()
    elif args.action == "uninstall":
        print("\n".join(skills.uninstall()) or "nothing of ours is installed")
    else:
        for line in skills.status():
            print(line)
    return 0


def cmd_doctor(args) -> int:
    from rcx import doctor

    if getattr(args, "json", False):
        report = doctor.check(live=args.live)
        _json(args, report)
        return 0 if report["ok"] else 1
    return doctor.run(live=args.live)


# ------------------------------------------------------------------ main ----

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcx", description=__doc__, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"rcx {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("doctor", help="check the whole installation")
    s.add_argument("--live", action="store_true", help="also verify identities/balances online")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("accounts", help="manage configured compute accounts dynamically")
    s.add_argument("action", choices=["list", "status", "show", "add", "enable", "disable", "remove", "validate"])
    s.add_argument("account", nargs="?", help="account alias")
    s.add_argument("--email", default=None)
    s.add_argument("--role", default="secondary", choices=["primary", "secondary"])
    s.add_argument("--provider", default="colab")
    s.add_argument("--plan", default="Google AI Pro")
    s.add_argument("--drive-root", default=None)
    s.add_argument("--local-drive-mount", default="")
    s.add_argument("--priority", type=int, default=None)
    s.add_argument("--max-concurrent", type=int, default=None)
    s.add_argument("--reserve-cu", type=float, default=None)
    s.add_argument("--max-job-cu", type=float, default=None)
    s.add_argument("--max-job-hours", type=float, default=None)
    s.add_argument("--monthly-cu-cap", type=float, default=None)
    s.add_argument("--allow-gpu", action="append", default=[])
    s.add_argument("--deny-gpu", action="append", default=[])
    s.add_argument("--tag", action="append", default=[])
    s.add_argument("--note", default="")
    s.add_argument("--quota-project", default="", help="GCP quota project ID with colaboratory.googleapis.com enabled")
    s.add_argument("--disabled", action="store_true")
    s.add_argument("--enabled-only", action="store_true")
    s.add_argument("--live", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_accounts)

    s = sub.add_parser("capacity", help="unified per-account, aggregated, and local compute capacity")
    s.add_argument("--live", action="store_true", help="refresh live non-allocating provider probes")
    s.add_argument("--account", default=None, help="comma-separated account aliases to include")
    s.add_argument("--accelerator", default=None, help="filter for accounts eligible for this accelerator")
    s.set_defaults(func=cmd_capacity)

    s = sub.add_parser("queue", help="inspect, dispatch, or cancel jobs in the persistent priority queue")
    s.add_argument("action", nargs="?", default="list", choices=["list", "dispatch", "cancel"])
    s.add_argument("job", nargs="?", help="job id (for cancel)")
    s.add_argument("--account", default=None)
    s.set_defaults(func=cmd_queue)

    s = sub.add_parser("config", help="validate, migrate (v1 -> v2), or roll back config.toml")
    s.add_argument("action", choices=["validate", "migrate", "rollback"])
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--backup", default=None, help="backup file path for rollback (default: latest)")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("mcp", help="optional stdio MCP server adapter over the shared RCX core")
    s.add_argument("action", choices=["serve", "info"])
    s.set_defaults(func=cmd_mcp)

    s = sub.add_parser("auth", help="sign in / verify / sign out a Google account")
    s.add_argument("action", choices=["login", "status", "logout"])
    s.add_argument("account", nargs="?")
    s.add_argument("--force", action="store_true")
    s.add_argument("--offline", action="store_true", help="status from cache, no network")
    s.set_defaults(func=cmd_auth)

    s = sub.add_parser("usage", help="compute-unit balance and burn rate")
    s.add_argument("--account")
    s.add_argument("--live", action="store_true")
    s.add_argument("--history", type=int, default=0, help="show N days of samples")
    s.set_defaults(func=cmd_usage)

    sub.add_parser("budget", help="budget policy, monthly estimates, declared allocations").set_defaults(func=cmd_budget)
    sub.add_parser("gpus", help="accelerator catalog, observed rates and availability").set_defaults(func=cmd_gpus)

    for name, fn, sweep in (("plan", cmd_plan, False), ("run", cmd_run, False), ("sweep", cmd_sweep, True)):
        s = sub.add_parser(name, help={"plan": "route + schedule + cost estimate, no side effects",
                                       "run": "run a command locally or on Colab",
                                       "sweep": "grid / multi-seed runs (one approval)"}[name])
        _job_args(s, sweep=sweep)
        s.set_defaults(func=fn)

    s = sub.add_parser("jobs", help="list jobs")
    s.add_argument("--all", action="store_true")
    s.add_argument("--account", default=None)
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(func=cmd_jobs)
    s = sub.add_parser("status", help="overall or per-job status")
    s.add_argument("job", nargs="?")
    s.set_defaults(func=cmd_status)
    s = sub.add_parser("logs", help="job logs")
    s.add_argument("job")
    s.add_argument("-n", type=int, default=40)
    s.add_argument("--run", default=None)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(func=cmd_logs)
    s = sub.add_parser("wait", help="wait for a job (bounded)")
    s.add_argument("job")
    s.add_argument("--timeout", type=float, default=540)
    s.set_defaults(func=cmd_wait)
    s = sub.add_parser("public-api", help="enable or check Google Colab Public REST API (colaboratory.googleapis.com)")
    s.add_argument("action", choices=["status", "setup"])
    s.add_argument("account", nargs="?", help="account alias (default: all enabled accounts)")
    s.add_argument("--project", default=None, help="GCP quota project ID (for setup; auto-detects Drive project if omitted)")
    s.set_defaults(func=cmd_public_api)

    s = sub.add_parser("adopt", help="attach an existing unmanaged Colab runtime (e.g. Web UI) to a waiting job")
    s.add_argument("job", help="waiting or provisioning job id")
    s.add_argument("--account", default=None, help="account alias holding the live runtime")
    s.add_argument("--endpoint", default=None, help="specific Colab endpoint id to adopt")
    s.set_defaults(func=cmd_adopt)
    s = sub.add_parser("stop", help="graceful stop (or --now)")
    s.add_argument("job")
    s.add_argument("--now", action="store_true")
    s.set_defaults(func=cmd_stop)
    s = sub.add_parser("resume", help="re-run a job from its Drive checkpoints")
    s.add_argument("job")
    s.add_argument("--max-hours", type=float)
    s.add_argument("--gpu")
    s.add_argument("--account", default=None, help="optional explicit target account for cross-runtime resume")
    s.set_defaults(func=cmd_resume)
    s = sub.add_parser("pull", help="pull job outputs or checkpoints from Google Drive to local runs/<job>/outputs/")
    s.add_argument("job")
    s.add_argument("--checkpoints", action="store_true", help="also download checkpoints")
    s.add_argument("--path", default=None, help="only download a relative subpath (e.g. r0/outputs)")
    s.add_argument("--max-mb", type=float, default=0, help="size cap in MB (0 = unlimited)")
    s.set_defaults(func=cmd_pull)
    s = sub.add_parser("runs", help="manage local run directories")
    s.add_argument("action", choices=["prune"])
    s.add_argument("--older-than", type=float, default=14.0, metavar="DAYS",
                   help="only prune terminal local run dirs older than DAYS (default: 14)")
    s.add_argument("--apply", action="store_true", help="actually delete (default: dry run)")
    s.set_defaults(func=cmd_runs)
    s = sub.add_parser("monitor", help="restart a job's engine")
    s.add_argument("job")
    s.set_defaults(func=cmd_monitor)
    s = sub.add_parser("_execute")
    s.add_argument("job")
    s.set_defaults(func=cmd_execute)

    s = sub.add_parser("approve", help="create a pre-approved, bounded batch (human confirms)")
    s.add_argument("--accounts", default=None)
    s.add_argument("--gpus", default="T4,L4")
    s.add_argument("--max-jobs", type=int, default=3)
    s.add_argument("--max-cu", type=float, default=20)
    s.add_argument("--max-hours", type=float, default=3)
    s.add_argument("--valid-hours", type=float, default=24)
    s.add_argument("--repo", action="append")
    s.add_argument("--note", default="")
    s.set_defaults(func=cmd_approve)
    s = sub.add_parser("grants", help="list or revoke grants")
    s.add_argument("--revoke")
    s.set_defaults(func=cmd_grants)

    s = sub.add_parser("repo", help="authorise repositories for cloud execution")
    s.add_argument("action", choices=["authorize", "revoke", "list"])
    s.add_argument("path", nargs="?")
    s.add_argument("--classification", default="research", choices=["personal", "research", "open-source",
                                                                      "corporate", "confidential"])
    s.add_argument("--note", default="")
    s.add_argument("--tree", action="store_true", help="authorise (or revoke) every repository under a folder, "
                                                        "e.g. ~/research, so agents can work in new repos there")
    s.set_defaults(func=cmd_repo)

    s = sub.add_parser("snapshot", help="show exactly what would be uploaded")
    s.add_argument("--repo")
    s.add_argument("--mode", default="committed", choices=["committed", "worktree"])
    s.add_argument("--include", action="append", default=[])
    s.add_argument("--show", action="store_true")
    s.add_argument("--out")
    s.set_defaults(func=cmd_snapshot)

    s = sub.add_parser("storage", help="primary Drive storage")
    s.add_argument("action", choices=["init", "status", "quota", "prune"])
    s.add_argument("--account")
    s.add_argument("--keep-last", type=int, default=3)
    s.add_argument("--apply", action="store_true")
    s.set_defaults(func=cmd_storage)

    s = sub.add_parser("data", help="archive datasets to the primary Drive, verify, restore, share")
    s.add_argument("action", choices=["add", "list", "verify", "restore", "share", "unshare"])
    s.add_argument("path", nargs="?", help="PATH for add; NAME[@VERSION] for the others")
    s.add_argument("dest", nargs="?", help="destination folder (restore)")
    s.add_argument("--name")
    s.add_argument("--note", default="")
    s.add_argument("--classification", default="research", choices=["research", "personal", "open-source",
                                                                     "corporate", "confidential"],
                   help="corporate/confidential data is refused (never uploaded or shared by rcx)")
    s.add_argument("--to", help="target secondary account alias for share/unshare")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("drive", help="Google Drive API access for primary uploads & cross-account dataset sharing")
    s.add_argument("action", choices=["setup", "login", "logout", "status"])
    s.add_argument("account", nargs="?")
    s.add_argument("--client-json", help="this account's Desktop-app OAuth client JSON (from its own project)")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(func=cmd_drive)

    s = sub.add_parser("reap", help="stop idle runtimes, report orphans, repair monitors, dispatch queue")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_reap)
    s = sub.add_parser("reaper", help="run `rcx reap` periodically (LaunchAgent on macOS, scheduled task on Windows)")
    s.add_argument("action", choices=["install", "uninstall", "status"])
    s.add_argument("--interval", type=int, default=900)
    s.set_defaults(func=cmd_reaper)

    s = sub.add_parser("host", help="this machine: devices, credential store, storage mode, registry writer")
    s.add_argument("action", nargs="?", default="show", choices=["show", "claim"])
    s.add_argument("--registry", action="store_true",
                   help="(claim) make this machine the writer of the shared dataset registry")
    s.set_defaults(func=cmd_host)

    s = sub.add_parser("colab", help="run the guarded official colab CLI for an account")
    s.add_argument("--account")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_colab)

    s = sub.add_parser("self-update", help="upgrade the official Colab CLI inside rcx")
    s.add_argument("--version")
    s.set_defaults(func=cmd_self_update)
    s = sub.add_parser("skills", help="install agent skills for Claude Code, Codex, Antigravity")
    s.add_argument("action", choices=["install", "status", "uninstall"])
    s.set_defaults(func=cmd_skills)
    return p


JSON_COMMANDS = (
    "doctor", "accounts", "capacity", "queue", "config", "mcp", "public-api",
    "auth", "usage", "budget", "gpus", "plan", "run", "sweep", "jobs", "status", "wait",
    "adopt", "stop", "resume", "pull", "runs", "grants", "repo", "snapshot", "storage", "data", "drive", "reap", "host",
)


def main(argv: list[str] | None = None) -> int:
    from rcx import config, hostid

    paths.pin_real_home()
    paths.ensure_dirs()
    hostid.record()
    if not os.environ.get("RCX_NO_AUDIT"):
        util.audit_invocation(list(sys.argv[1:] if argv is None else argv))
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for name in JSON_COMMANDS:
        sub.choices[name].add_argument("--json", action="store_true",
                                       help="machine-readable JSON on stdout (progress goes to stderr)")
    args = parser.parse_args(argv)
    if getattr(args, "json", False):
        import contextlib

        real = sys.stdout
        _JSON.clear()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                rc = int(args.func(args) or 0)
        except config.ConfigError as e:
            real.write(json.dumps(util.redact_obj({"error": f"rcx: {e}", "exit_code": 2})) + "\n")
            raise SystemExit(2) from None
        except SystemExit as e:
            err_msg = util.redact_secrets(str(e.code)) if not isinstance(e.code, int) else None
            real.write(json.dumps({"error": err_msg, "exit_code": e.code if isinstance(e.code, int) else 1}) + "\n")
            raise
        except KeyboardInterrupt:
            real.write(json.dumps({"error": "interrupted", "exit_code": 130}) + "\n")
            return 130
        except Exception as e:     # --json callers (agents) always get one JSON object, never an empty stdout
            real.write(json.dumps({"error": util.redact_secrets(f"rcx: {type(e).__name__}: {e}"),
                                   "exit_code": 1}) + "\n")
            return 1
        out_obj = util.redact_obj(_JSON[-1] if _JSON else {"exit_code": rc})
        real.write(json.dumps(out_obj, indent=1, default=str) + "\n")
        return rc
    try:
        return int(args.func(args) or 0)
    except config.ConfigError as e:
        raise SystemExit(f"rcx: {e}") from None
    except KeyboardInterrupt:
        return 130
