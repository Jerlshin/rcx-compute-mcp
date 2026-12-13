"""rcx - unified compute CLI for research repositories (local Apple Silicon + Google Colab)."""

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

EPILOG = """examples:
  rcx doctor                                  health check of the whole setup
  rcx auth status                             accounts, identities, provider-reported balances
  rcx plan -- python train.py --epochs 3      where would this run and what would it cost?
  rcx run --kind test -- pytest -q            stays local (never spends compute units)
  rcx run --gpu L4 --max-hours 2 -- python train.py
  rcx sweep --grid lr=1e-4,3e-4 --seeds 1,2,3 -- python train.py --lr {lr} --seed {seed}
  rcx status | rcx logs JOB | rcx wait JOB | rcx stop JOB | rcx resume JOB
  rcx approve --gpus T4,L4 --max-jobs 5 --max-cu 30 --max-hours 3   (pre-approved batch)
docs: ~/.research-compute/docs/README.md"""


def _job_args(p: argparse.ArgumentParser, sweep: bool = False) -> None:
    g = p.add_argument_group("workload")
    g.add_argument("--repo", default=None, help="repository path (default: current directory)")
    g.add_argument("--kind", default="train",
                   choices=["test", "debug", "smoke", "lint", "eval", "inference", "train", "finetune", "sweep", "hpo"])
    g.add_argument("--target", default="auto", choices=["auto", "local", "cpu", "mps", "mlx", "colab"])
    g.add_argument("--gpu", "--accelerator", dest="accelerator", default="auto",
                   help="auto | T4 | L4 | A100 | G4 | H100 | V5E1 | V6E1 | CPU")
    g.add_argument("--fallback-gpu", action="append", default=[], help="also acceptable, same account")
    g.add_argument("--capacity-wait", type=float, default=None, metavar="MIN",
                   help="retry transient Colab allocation failures for up to MIN minutes "
                        "(default [capacity] wait_minutes; 0 = one pass over the allowed accelerators)")
    g.add_argument("--account", default=None, help="primary (default) | secondary - never chosen automatically")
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
        d.add_argument("--accounts", default=None, help="explicit list for a parallel batch, e.g. primary,secondary")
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
    return jobs.JobSpec(
        runs=runs, repo=str(root) if root else None, kind=args.kind, target=args.target,
        accelerator=args.accelerator, account=args.account, max_hours=args.max_hours, budget_cu=args.budget_cu,
        high_mem=args.high_mem, snapshot_mode=args.snapshot_mode, includes=args.include, env_mode=args.env_mode,
        keep_frameworks=args.keep_frameworks, setup=args.setup, datasets=args.data, experiment=args.experiment,
        keep_runtime=args.keep_runtime, fetch_checkpoints=args.fetch_checkpoints, max_fetch_mb=args.max_fetch_mb,
        require_drive=args.require_drive, use_drive=args.use_drive, secret_env=args.secret_env,
        fallback_accelerators=[a.upper() for a in args.fallback_gpu], capacity_wait_minutes=args.capacity_wait, stage_hf_cache=hf in ("stage", "both"),
        persist_hf_cache=hf in ("persist", "both"), params_b=args.params_b, method=args.method,
        precision=args.precision, vram_gb=args.vram_gb, ram_gb=args.ram_gb, needs_cuda=args.needs_cuda,
        stop_on_failure=not args.continue_on_failure)


def _command(args) -> str:
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("rcx: give the command after `--`, e.g. rcx run -- python train.py")
    import shlex

    return cmd[0] if len(cmd) == 1 else shlex.join(cmd)


_JSON: list = []


def _json(args, data) -> bool:
    """In --json mode, queue `data` for stdout and tell the caller to skip human output."""
    if getattr(args, "json", False):
        _JSON.append(data)
        return True
    return False


# ------------------------------------------------------------- commands ----

def cmd_run(args) -> int:
    from rcx import jobs, router


    spec = _spec_from(args, [{"id": "r0", "command": _command(args)}])
    d = router.route(jobs._workload(spec))
    if d.target != "colab":
        print(f"rcx: route -> local {d.target.upper()}: " + "; ".join(d.reasons))
        if args.dry_run:
            _json(args, {"route": asdict(d), "jobs": [], "dry_run": True})
            return 0
        rc = jobs.run_local(spec, d, detach=args.detach)
        _json(args, {"route": asdict(d), "local_exit_code": rc})
        return rc
    ids = jobs.submit([spec], dry_run=args.dry_run, wait=args.wait)
    _json(args, {"route": asdict(d), "jobs": ids or [], "dry_run": bool(args.dry_run)})
    return 0


def cmd_sweep(args) -> int:
    from rcx import jobs, router

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    runs = jobs.sweep_runs(_command(args), args.grid, seeds)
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
    accts = [a.strip() for a in args.accounts.split(",")] if args.accounts else [spec.account]
    specs = []
    for i in range(n):
        chunk = runs[i::n]
        s = _spec_from(args, chunk)
        s.account = accts[i % len(accts)]
        s.experiment = args.experiment
        specs.append(s)
    ids = jobs.submit(specs, dry_run=args.dry_run, wait=args.wait)
    _json(args, {"runs": len(runs), "jobs": ids or [], "dry_run": bool(args.dry_run)})
    return 0


def cmd_plan(args) -> int:
    from rcx import jobs

    spec = _spec_from(args, [{"id": "r0", "command": _command(args)}])
    p = jobs.plan(spec)
    if not _json(args, p):
        print(jobs.format_plan(p))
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
    print(util.table([[r["account"], r["email"], "yes" if r["signed_in"] else "no", "yes" if r["verified"] else "NO",
                       "-" if r.get("balance") is None else f"{r['balance']:.2f}",
                       "-" if r.get("rate") is None else f"{r['rate']:.2f}",
                       r.get("assignments", "-"), r.get("detail") or ""] for r in rows],
                     ["account", "email", "signed-in", "verified", "balance CU", "burn CU/h", "runtimes", "detail"]))
    print("(balance / burn rate / runtimes are provider-reported by `colab usage`)")
    return 0


def cmd_usage(args) -> int:
    from rcx import budget, config, ledger, util

    rows, data = [], []
    for name in ([args.account] if args.account else list(config.accounts())):
        try:
            u = budget.balance(name, max_age_s=0 if args.live else 600)
            rows.append([name, f"{u.balance:.2f}", f"{u.rate_hourly:.2f}", u.assignments,
                         f"{ledger.estimated_month_cu(name):.2f}"])
            data.append({"account": name, "balance_cu": u.balance, "burn_cu_per_hour": u.rate_hourly,
                         "active_runtimes": u.assignments, "source": "provider (colab usage)",
                         "month_cu_local_estimate": ledger.estimated_month_cu(name)})
        except Exception as e:
            rows.append([name, "-", "-", "-", f"unavailable: {e}"[:60]])
            data.append({"account": name, "error": str(e)})
    if _json(args, data):
        return 0
    print(util.table(rows, ["account", "balance CU [provider]", "burn CU/h [provider]", "runtimes [provider]",
                            "this month CU [local estimate]"]))
    if args.history:
        for name in ([args.account] if args.account else list(config.accounts())):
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
        rows.append([r["account"], "-" if r["balance"] is None else f"{r['balance']:.2f}",
                     util.iso(r["sampled"]), f"{r['month_est']:.2f}",
                     r["allocation"] or "unknown", r["renewal_day"] or "unknown",
                     f"{util.iso(dep[-1][0])} (+{dep[-1][1]:.0f})" if dep else "-"])
    print(util.table(rows, ["account", "last balance [provider]", "sampled", "month CU [estimate]",
                            "allocation [declared]", "renewal day [declared]", "last deposit [inferred]"]))
    print(f"\npolicy: reserve {b['reserve_cu']} CU | per-job <= {b['max_job_cu']} CU, <= {b['max_job_hours']} h | "
          f"<= {b['max_concurrent_per_account']} runtimes/account | idle stop {b['idle_stop_minutes']} min | "
          f"monthly caps {dict(b.get('monthly_cu', {}))}")
    print("edit ~/.research-compute/config.toml to change; rcx never buys compute units.")
    return 0


def cmd_gpus(args) -> int:
    from rcx import budget, config, ledger, util

    from rcx import colabcli

    elig = {name: colabcli.eligibility(name, refresh=True) for name in config.accounts()}
    rows, data = [], []
    for acc, info in config.accelerator_catalog().items():
        r = budget.rate_for(acc)
        obs = ledger.observed_gpu(acc)
        el = {n: colabcli.accelerator_eligible(e, acc) for n, e in elig.items()}
        data.append({"accelerator": acc, "kind": info["kind"], "nominal_mem_gb": info["mem_gb"],
                     "observed_gpu": dict(obs) if obs else None, "cu_per_hour": r.cu_per_hour,
                     "rate_source": r.source, "eligible": el,
                     "last_allocation": {n: (dict(a) if (a := ledger.last_availability(n, acc)) else None)
                                         for n in config.accounts()}})
        avail = []
        for name in config.accounts():
            a = ledger.last_availability(name, acc)
            if a:
                st = ledger.availability_streak(name, acc)
                streak = (f" ({st['count']}x since {util.iso(st['since'])[11:16]})"
                          if st["count"] > 1 and not st["ok"] else "")
                avail.append(f"{name}:{'ok' if a['ok'] else 'NO'}@{util.iso(a['ts'])[5:]}{streak}")
        el_txt = " ".join(f"{n}:{'yes' if v else ('NO' if v is False else '?')}" for n, v in el.items())
        rows.append([acc, info["kind"], f"{info['mem_gb']:g}" + (f" ({obs['mem_mb']//1024} seen)" if obs else ""),
                     el_txt, f"{r.cu_per_hour:.2f}", r.source[:42], " ".join(avail) or "never tried"])
    if _json(args, data):
        return 0
    print(util.table(rows, ["accel", "kind", "mem GB", "eligible [provider]", "CU/h", "rate source",
                            "last allocation attempt"]))
    print("\nAvailability is only known when Google allocates a runtime; nothing here is a promise.")
    return 0


def cmd_jobs(args) -> int:
    from rcx import ledger, util

    js = ledger.list_jobs(limit=args.limit)
    if not args.all:
        js = [j for j in js if j["created"] > time.time() - 7 * 86400]
    if _json(args, js):
        return 0
    rows = [[j["id"], j["state"], j["target"], j["account"] or "-", j["accelerator"],
             util.iso(j["created"]), f"{j['est_cu'] or 0:.2f}", (j["repo"] or "-").split("/")[-1]] for j in js]
    print(util.table(rows, ["job", "state", "target", "account", "accel", "created", "CU est", "repo"]))
    return 0


def cmd_status(args) -> int:
    from rcx import jobs, ledger, util

    if not args.job:
        active = ledger.list_jobs(states=jobs.ACTIVE)
        if _json(args, {"active_jobs": active, "open_runtimes": [dict(r) for r in ledger.open_runtimes()]}):
            return 0
        print(f"active jobs: {len(active)}")
        for j in active:
            st = util.read_json(paths.RUNS / j["id"] / "status.json", {}) or {}
            print(f"  {j['id']} {j['state']:<12} {j['account']}/{j['accelerator']} ~{j['est_cu'] or 0:.2f} CU"
                  f" remote={st.get('state', '-')} elapsed={util.dur(st.get('elapsed_s'))}")
        rts = ledger.open_runtimes()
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
    art = (j.get("result") or {}).get("artifacts") or {}
    skipped_outputs = [s for s in (art.get("skipped") or []) if not str(s[2]).startswith("checkpoint")]
    if _json(args, {"job": j, "remote_status": st, "outputs_dir": str(out_dir) if out_dir.exists() else None,
                    "skipped_outputs": skipped_outputs}):
        return 0
    print(json.dumps({k: j[k] for k in ("id", "state", "target", "account", "accelerator", "session", "repo",
                                        "snapshot_hash", "est_cu", "budget_cu", "max_hours")}, indent=1, default=str))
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
            if not st and j["state"] in ("approved", "waiting", "provisioning", "uploading", "launching"):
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
                    # During setup/staging before stdout.log exists, show setup.log / runner.log / engine.log.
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
    art = (j.get("result") or {}).get("artifacts") or {}
    out_dir = paths.RUNS / j["id"] / ("outputs" if j.get("target") == "colab" else "run") if j.get("id") else None
    _json(args, {
        "job_id": j.get("id", args.job), "state": state, "est_cu": j.get("est_cu"),
        "outputs_dir": str(out_dir) if out_dir and out_dir.exists() else None,
        "skipped": art.get("skipped") or [], "persistence": (j.get("result") or {}).get("persistence"),
    })
    return 0 if state == "succeeded" else (0 if state not in jobs.TERMINAL else 1)


def cmd_stop(args) -> int:
    from rcx import jobs

    jobs.stop(args.job, now=args.now)
    return 0


def cmd_resume(args) -> int:
    from rcx import jobs

    ids = jobs.resume(args.job, max_hours=args.max_hours, accelerator=args.gpu)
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
        config.account(a)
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
                print(f"{name} ({config.account(name).email}): no quota observation yet - it is measured on the "
                      "runtime's Drive mount during the first cloud job on this account")
            for q in obs:
                print(f"{name} ({config.account(name).email}): limit {util.human_mb(q['limit_bytes'])}, "
                      f"used {util.human_mb(q['used_bytes'])}, free {util.human_mb(q['remaining_bytes'])}  "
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
            r = gdrive.import_client(args.account, args.client_json)
            if not _json(args, r):
                print(f"rcx: Drive OAuth client for {args.account} (project {r['project_id']}) stored in the keychain"
                      + (" (secret rotated; existing consent kept)" if r["secret_rotated"] else "")
                      + f". Delete {r['source']} now.\nNext (one browser consent): rcx drive login {args.account}")
            return 0
        if args.action == "login":
            names = [args.account] if args.account else list(config.accounts())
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
    print(util.table([[r["account"], r["email"], r["project"] or "NO", "yes" if r["token"] else "no",
                       {True: "yes", False: "NO", None: "-"}[r["verified"]], " ".join(x.rsplit("/", 1)[-1]
                                                                                    for x in r["scopes"]),
                       (r["error"] or "")[:70]] for r in rows],
                     ["account", "email", "client project", "token", "verified", "scopes", "detail"]))
    return 0


def cmd_data(args) -> int:
    from rcx import approval, config, gdrive, storage, util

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
            acct = args.to or next(a for a in config.accounts() if a != config.primary_account())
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

    reaper.reap(dry_run=args.dry_run, quiet=args.quiet)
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
    os.execve(str(paths.ROOT / "bin" / "colab"), [str(paths.ROOT / "bin" / "colab"), *rest], env)
    return 0


def cmd_self_update(args) -> int:
    py = str(paths.VENV / "bin" / "python")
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
    else:
        for line in skills.status():
            print(line)
    return 0


def cmd_doctor(args) -> int:
    from rcx import doctor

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
        s = sub.add_parser(name, help={"plan": "route + cost estimate, no side effects",
                                       "run": "run a command locally or on Colab",
                                       "sweep": "grid / multi-seed runs (one approval)"}[name])
        _job_args(s, sweep=sweep)
        s.set_defaults(func=fn)

    s = sub.add_parser("jobs", help="list jobs")
    s.add_argument("--all", action="store_true")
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
    s = sub.add_parser("stop", help="graceful stop (or --now)")
    s.add_argument("job")
    s.add_argument("--now", action="store_true")
    s.set_defaults(func=cmd_stop)
    s = sub.add_parser("resume", help="re-run a job from its Drive checkpoints")
    s.add_argument("job")
    s.add_argument("--max-hours", type=float)
    s.add_argument("--gpu")
    s.set_defaults(func=cmd_resume)
    s = sub.add_parser("pull", help="pull job outputs or checkpoints from Google Drive to local runs/<job>/outputs/")
    s.add_argument("job")
    s.add_argument("--checkpoints", action="store_true", help="also download checkpoints")
    s.add_argument("--path", default=None, help="only download a relative subpath (e.g. r0/outputs)")
    s.add_argument("--max-mb", type=float, default=0, help="size cap in MB (0 = unlimited)")
    s.set_defaults(func=cmd_pull)
    s = sub.add_parser("runs", help="manage local ~/.research-compute/runs/ directories")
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

    s = sub.add_parser("data", help="register / list / verify / share datasets")
    s.add_argument("action", choices=["add", "list", "verify", "share", "unshare"])
    s.add_argument("path", nargs="?", help="PATH for add; NAME[@VERSION] for verify/share/unshare")
    s.add_argument("--name")
    s.add_argument("--note", default="")
    s.add_argument("--classification", default="research", choices=["research", "personal", "open-source",
                                                                     "corporate", "confidential"],
                   help="corporate/confidential data is refused (never uploaded or shared by rcx)")
    s.add_argument("--to", help="account for share/unshare (default: the secondary)")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("drive", help="Google Drive API access for automatic cross-account dataset sharing")
    s.add_argument("action", choices=["setup", "login", "logout", "status"])
    s.add_argument("account", nargs="?")
    s.add_argument("--client-json", help="this account's Desktop-app OAuth client JSON (from its own project)")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(func=cmd_drive)

    s = sub.add_parser("reap", help="stop idle runtimes, report orphans, repair monitors")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_reap)
    s = sub.add_parser("reaper", help="LaunchAgent that runs `rcx reap` periodically")
    s.add_argument("action", choices=["install", "uninstall", "status"])
    s.add_argument("--interval", type=int, default=900)
    s.set_defaults(func=cmd_reaper)

    s = sub.add_parser("colab", help="run the guarded official colab CLI for an account")
    s.add_argument("--account")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_colab)

    s = sub.add_parser("self-update", help="upgrade the official Colab CLI inside rcx")
    s.add_argument("--version")
    s.set_defaults(func=cmd_self_update)
    s = sub.add_parser("skills", help="install agent skills for Claude Code, Codex, Antigravity")
    s.add_argument("action", choices=["install", "status"])
    s.set_defaults(func=cmd_skills)
    return p


JSON_COMMANDS = ("auth", "usage", "budget", "gpus", "plan", "run", "sweep", "jobs", "status", "wait",
                 "resume", "pull", "runs", "grants", "repo", "snapshot", "storage", "data", "drive")


def main(argv: list[str] | None = None) -> int:
    paths.pin_real_home()
    paths.ensure_dirs()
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
        except SystemExit as e:
            real.write(json.dumps({"error": str(e.code) if not isinstance(e.code, int) else None,
                                   "exit_code": e.code if isinstance(e.code, int) else 1}) + "\n")
            raise
        real.write(json.dumps(_JSON[-1] if _JSON else {"exit_code": rc}, indent=1, default=str) + "\n")
        return rc
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
