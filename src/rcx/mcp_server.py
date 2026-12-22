"""Optional, zero-dependency MCP (Model Context Protocol) stdio server adapter over RCX core.

This adapter is strictly optional: the `rcx` CLI and Agent Skills remain first-class and
self-sufficient. Every MCP tool delegates directly to the shared orchestration core
(zero duplicated scheduling, budgeting, approval, or security logic) and applies secret
redaction to all outputs. Interactive browser logins and billing actions are never exposed.

Launch: `rcx mcp serve`
"""

from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import asdict
from typing import Any, Callable, TextIO

from rcx import (__version__, accounts, budget, config, doctor, inventory, jobs, ledger,
                 queue_mgr, registry, router, snapshot, util)

PROTOCOL_VERSION = "2024-11-05"


def _spec_from_args(args: dict[str, Any]):
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        raise ValueError("'command' is required")
    repo = args.get("repo")
    root = str(snapshot.repo_root(repo)) if repo and snapshot.repo_root(repo) else repo
    return jobs.JobSpec(
        runs=[{"id": "r0", "command": cmd, "env": dict(args.get("env") or {})}],
        repo=root,
        kind=str(args.get("kind", "train")),
        target=str(args.get("target", "auto")),
        accelerator=str(args.get("accelerator", "auto")),
        account=args.get("account"),
        max_hours=float(args["max_hours"]) if args.get("max_hours") is not None else None,
        budget_cu=float(args["budget_cu"]) if args.get("budget_cu") is not None else None,
        high_mem=bool(args.get("high_mem", False)),
        snapshot_mode=str(args.get("snapshot_mode", "committed")),
        includes=list(args.get("includes") or []),
        env_mode=str(args.get("env_mode", "colab")),
        datasets=list(args.get("datasets") or []),
        experiment=str(args.get("experiment", "default")),
        fallback_accelerators=[str(x).upper() for x in (args.get("fallback_accelerators") or [])],
        capacity_wait_minutes=float(args["capacity_wait_minutes"]) if args.get("capacity_wait_minutes") is not None else None,
        params_b=float(args["params_b"]) if args.get("params_b") is not None else None,
        method=args.get("method"),
        precision=str(args.get("precision", "bf16")),
        vram_gb=float(args["vram_gb"]) if args.get("vram_gb") is not None else None,
        ram_gb=float(args["ram_gb"]) if args.get("ram_gb") is not None else None,
        needs_cuda=args.get("needs_cuda"),
        schedule_mode=args.get("schedule_mode"),
        authorized_accounts=list(args.get("authorized_accounts") or []),
        priority=int(args.get("priority", 50)),
        queue_if_busy=bool(args.get("queue", False)),
        adopt_existing=bool(args.get("adopt_existing", False) or args.get("adopt_endpoint")),
        adopt_endpoint=args.get("adopt_endpoint"),
    )


def _tool_accounts_list(args: dict[str, Any]) -> Any:
    inc = bool(args.get("include_disabled", True))
    return {
        "accounts": [asdict(a) for a in config.accounts(include_disabled=inc).values()],
        "validation": registry.validate().to_dict(),
    }


def _tool_accounts_status(args: dict[str, Any]) -> Any:
    live = bool(args.get("live", False))
    accts = args.get("accounts")
    return [x.to_dict() for x in inventory.probe_all(live=live, account_names=accts)]


def _tool_capacity(args: dict[str, Any]) -> Any:
    return inventory.fleet_summary(live=bool(args.get("live", False)), account_names=args.get("accounts"))


def _tool_plan(args: dict[str, Any]) -> Any:
    spec = _spec_from_args(args)
    return jobs.plan(spec, build_snapshot=bool(args.get("build_snapshot", True)))


def _tool_run(args: dict[str, Any]) -> Any:
    spec = _spec_from_args(args)
    d = router.route(jobs._workload(spec))
    dry_run = bool(args.get("dry_run", False))
    if d.target != "colab":
        if dry_run:
            return {"route": asdict(d), "jobs": [], "dry_run": True}
        info: dict[str, Any] = {}
        rc = jobs.run_local(spec, d, detach=True, info=info)
        return {"route": asdict(d), "local_exit_code": rc, "job_id": info.get("job_id"),
                "run_dir": info.get("run_dir")}
    ids = jobs.submit([spec], dry_run=dry_run, wait=False, enqueue_only=bool(args.get("queue", False)))
    j = ledger.get_job(ids[0]) if ids else None
    return {
        "route": asdict(d),
        "jobs": ids,
        "job_id": ids[0] if ids else None,
        "state": j["state"] if j else None,
        "selected_account": j["account"] if j else None,
        "selected_accelerator": j["accelerator"] if j else None,
        "scheduling": (j.get("result") or {}).get("scheduling") if j else None,
        "dry_run": dry_run,
    }


def _tool_status(args: dict[str, Any]) -> Any:
    jid = args.get("job_id")
    if not jid:
        return {
            "active_jobs": ledger.list_jobs(states=jobs.ACTIVE),
            "open_runtimes": [dict(r) for r in ledger.open_runtimes()],
            "queue": queue_mgr.list_queue(),
            "reservations": queue_mgr.active_reservations(),
        }
    j = ledger.get_job(str(jid))
    if not j:
        raise ValueError(f"unknown job {jid!r}")
    res = j.get("result") or {}
    out_dir = config.paths.RUNS / j["id"] / "outputs"
    return {
        "job": j,
        "failure_classification": res.get("failure_classification"),
        "retry_status": res.get("retry_status"),
        "scheduling": res.get("scheduling"),
        "queue_item": queue_mgr.get_queue_item(j["id"]),
        "storage": _storage_summary(j),
        "artifact_locations": {
            "local_outputs": str(out_dir) if out_dir.exists() else None,
            "primary_copy": res.get("primary_copy"),
            "drive_api_folder": res.get("drive_api_folder"),
            "relay_archive": (res.get("relay") or {}).get("archive"),
        },
        "persistence": res.get("persistence"),
        "artifacts": res.get("artifacts"),
    }


def _storage_summary(j: dict[str, Any]) -> dict[str, Any]:
    """Where this job's checkpoints/outputs go, in one line an agent can relay to the user."""
    res = j.get("result") or {}
    if res.get("drive_api"):
        how = (f"direct to the primary Google Drive via the Drive API (compute on {j.get('account')}, storage on "
               f"{res.get('drive_api_account') or config.storage_account()})")
    elif res.get("drive_mounted"):
        how = f"Drive mount of {j.get('account')}"
    elif (j.get("spec") or {}).get("use_drive", True) and res.get("phase") not in ("queued", "approved", None):
        how = ("laptop relay every checkpoint_sync_minutes (primary Drive API access is not set up or failed; "
               "`rcx drive status`)")
    else:
        how = "not decided yet" if (j.get("spec") or {}).get("use_drive", True) else "none (--no-drive)"
    return {"mode": how, "run_folder": "/".join(jobs.run_folder_names(j["repo"], (j.get("spec") or {}).get(
        "experiment"), j["id"])) if j.get("repo") else None}


def _tool_logs(args: dict[str, Any]) -> Any:
    jid = str(args.get("job_id") or "")
    if not jid:
        raise ValueError("'job_id' is required")
    j = ledger.get_job(jid)
    if not j:
        raise ValueError(f"unknown job {jid!r}")
    n = max(1, min(int(args.get("lines", 60)), 1000))
    jd = config.paths.RUNS / j["id"]
    out: dict[str, Any] = {"job_id": j["id"], "state": j["state"]}
    log = jd / "engine.log"
    out["engine_log"] = log.read_text(errors="replace").splitlines()[-n:] if log.exists() else []
    st = util.read_json(jd / "status.json", {}) or {}
    out["runtime_tail"] = (st.get("tail") or [])[-n:]
    return out


def _tool_pull(args: dict[str, Any]) -> Any:
    jid = str(args.get("job_id") or "")
    if not jid:
        raise ValueError("'job_id' is required")
    return jobs.pull_artifacts(jid, checkpoints=bool(args.get("checkpoints", False)),
                               path_filter=args.get("path"), max_mb=float(args.get("max_mb", 0) or 0))


def _tool_jobs(args: dict[str, Any]) -> Any:
    return ledger.list_jobs(limit=int(args.get("limit", 30)), account=args.get("account"))


def _tool_queue(args: dict[str, Any]) -> Any:
    action = str(args.get("action", "list"))
    if action == "dispatch":
        return {"dispatched": jobs.dispatch_queue(account=args.get("account"))}
    if action == "cancel":
        jid = str(args.get("job_id") or "")
        if not jid:
            raise ValueError("'job_id' required for cancel")
        jobs.stop(jid)
        return {"cancelled": jid}
    return {"queue": queue_mgr.list_queue(account=args.get("account"))}


def _tool_usage(args: dict[str, Any]) -> Any:
    acct = args.get("account")
    names = [acct] if acct else list(config.accounts(include_disabled=True))
    out = []
    for n in names:
        try:
            u = budget.balance(n, max_age_s=0 if args.get("live") else 600)
            out.append({"account": n, "balance_cu": u.balance, "burn_cu_per_hour": u.rate_hourly,
                        "active_runtimes": u.assignments, "month_cu_local_estimate": ledger.estimated_month_cu(n)})
        except Exception as e:
            out.append({"account": n, "error": str(e)})
    return out


def _tool_stop(args: dict[str, Any]) -> Any:
    jid = str(args.get("job_id") or "")
    if not jid:
        raise ValueError("'job_id' is required")
    jobs.stop(jid, now=bool(args.get("now", False)))
    j = ledger.get_job(jid)
    return {"job_id": jid, "state": j["state"] if j else None}


def _tool_resume(args: dict[str, Any]) -> Any:
    jid = str(args.get("job_id") or "")
    if not jid:
        raise ValueError("'job_id' is required")
    ids = jobs.resume(
        jid,
        max_hours=float(args["max_hours"]) if args.get("max_hours") is not None else None,
        accelerator=args.get("accelerator"),
        account=args.get("account"),
    )
    return {"jobs": ids}


def _tool_doctor(args: dict[str, Any]) -> Any:
    return doctor.check(live=bool(args.get("live", False)))


TOOLS: dict[str, tuple[str, dict[str, Any], Callable[[dict[str, Any]], Any]]] = {
    "rcx_accounts_list": (
        "List configured RCX compute accounts and registry validation status.",
        {"type": "object", "properties": {"include_disabled": {"type": "boolean"}}},
        _tool_accounts_list,
    ),
    "rcx_accounts_status": (
        "Inspect per-account health, authentication, balances, eligibility, and circuit breakers.",
        {"type": "object", "properties": {"live": {"type": "boolean"}, "accounts": {"type": "array", "items": {"type": "string"}}}},
        _tool_accounts_status,
    ),
    "rcx_capacity": (
        "Unified fleet and local (CPU, Apple Silicon or CUDA) compute capacity report (observability balances are non-transferable).",
        {"type": "object", "properties": {"live": {"type": "boolean"}, "accounts": {"type": "array", "items": {"type": "string"}}}},
        _tool_capacity,
    ),
    "rcx_plan": (
        "Plan a workload: local vs cloud routing, scheduling rationale, worst-case CU cost, and snapshot check (no side effects).",
        {"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string"}, "repo": {"type": "string"}, "kind": {"type": "string"},
            "target": {"type": "string"}, "accelerator": {"type": "string"}, "account": {"type": "string"},
            "max_hours": {"type": "number"}, "budget_cu": {"type": "number"}, "params_b": {"type": "number"},
            "method": {"type": "string"}, "vram_gb": {"type": "number"}, "needs_cuda": {"type": "boolean"},
            "schedule_mode": {"type": "string"}, "authorized_accounts": {"type": "array", "items": {"type": "string"}},
            "priority": {"type": "integer"}, "queue": {"type": "boolean"}, "build_snapshot": {"type": "boolean"},
        }},
        _tool_plan,
    ),
    "rcx_run": (
        "Submit a local or cloud research workload through RCX policy, budget, and scheduling controls.",
        {"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string"}, "repo": {"type": "string"}, "kind": {"type": "string"},
            "target": {"type": "string"}, "accelerator": {"type": "string"}, "account": {"type": "string"},
            "max_hours": {"type": "number"}, "budget_cu": {"type": "number"}, "datasets": {"type": "array", "items": {"type": "string"}},
            "experiment": {"type": "string"}, "fallback_accelerators": {"type": "array", "items": {"type": "string"}},
            "schedule_mode": {"type": "string"}, "authorized_accounts": {"type": "array", "items": {"type": "string"}},
            "priority": {"type": "integer"}, "queue": {"type": "boolean"}, "dry_run": {"type": "boolean"},
            "adopt_existing": {"type": "boolean"}, "adopt_endpoint": {"type": "string"},
        }},
        _tool_run,
    ),
    "rcx_status": (
        "Get overall active jobs/runtimes/queue status or detailed status for a specific job ID.",
        {"type": "object", "properties": {"job_id": {"type": "string"}}},
        _tool_status,
    ),
    "rcx_logs": (
        "Tail a job's engine log (allocation, storage, sync, release) and the runtime's latest output lines.",
        {"type": "object", "required": ["job_id"], "properties": {"job_id": {"type": "string"},
                                                                    "lines": {"type": "integer"}}},
        _tool_logs,
    ),
    "rcx_pull": (
        "Download a job's outputs (and optionally checkpoints) from the primary Google Drive into "
        "~/.research-compute/runs/<job>/outputs, sha256-verified. Works for jobs computed on any account.",
        {"type": "object", "required": ["job_id"], "properties": {
            "job_id": {"type": "string"}, "checkpoints": {"type": "boolean"}, "path": {"type": "string"},
            "max_mb": {"type": "number"}}},
        _tool_pull,
    ),
    "rcx_jobs": (
        "List recent jobs recorded in the RCX ledger.",
        {"type": "object", "properties": {"limit": {"type": "integer"}, "account": {"type": "string"}}},
        _tool_jobs,
    ),
    "rcx_queue": (
        "Inspect, dispatch, or cancel items in the persistent job queue.",
        {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["list", "dispatch", "cancel"]},
            "account": {"type": "string"}, "job_id": {"type": "string"},
        }},
        _tool_queue,
    ),
    "rcx_usage": (
        "Query per-account compute-unit balance, burn rate, active assignments, and monthly local estimate.",
        {"type": "object", "properties": {"account": {"type": "string"}, "live": {"type": "boolean"}}},
        _tool_usage,
    ),
    "rcx_stop": (
        "Gracefully stop (or immediately release with now=true) a running, waiting, or queued job.",
        {"type": "object", "required": ["job_id"], "properties": {"job_id": {"type": "string"}, "now": {"type": "boolean"}}},
        _tool_stop,
    ),
    "rcx_resume": (
        "Resume a previous job from its durable Drive checkpoints.",
        {"type": "object", "required": ["job_id"], "properties": {
            "job_id": {"type": "string"}, "max_hours": {"type": "number"},
            "accelerator": {"type": "string"}, "account": {"type": "string"},
        }},
        _tool_resume,
    ),
    "rcx_doctor": (
        "Run RCX installation, registry, authentication, and storage health diagnostics.",
        {"type": "object", "properties": {"live": {"type": "boolean"}}},
        _tool_doctor,
    ),
}

RESOURCES = [
    {"uri": "rcx://inventory", "name": "RCX Fleet Inventory", "mimeType": "application/json",
     "description": "Cached per-account and aggregated compute inventory plus the state of this machine."},
    {"uri": "rcx://queue", "name": "RCX Job Queue", "mimeType": "application/json",
     "description": "Active queued and claimed jobs in the persistent priority queue."},
    {"uri": "rcx://jobs/active", "name": "RCX Active Jobs", "mimeType": "application/json",
     "description": "Currently active jobs and open runtimes."},
    {"uri": "rcx://accounts", "name": "RCX Account Registry", "mimeType": "application/json",
     "description": "Configured accounts and registry validation state."},
]


def _read_resource(uri: str) -> Any:
    if uri == "rcx://inventory":
        return inventory.fleet_summary(live=False)
    if uri == "rcx://queue":
        return {"queue": queue_mgr.list_queue(), "reservations": queue_mgr.active_reservations()}
    if uri == "rcx://jobs/active":
        return {"active_jobs": ledger.list_jobs(states=jobs.ACTIVE), "open_runtimes": [dict(r) for r in ledger.open_runtimes()]}
    if uri == "rcx://accounts":
        return {"accounts": accounts.status(live=False), "validation": registry.validate().to_dict()}
    raise ValueError(f"unknown resource URI: {uri}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return a JSON-RPC response (or None for notifications)."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "invalid request: expected a JSON-RPC object (batches are "
                                                     "not supported)"}}
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized" or (method and str(method).startswith("notifications/")):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "rcx-compute-mcp", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": name, "description": desc, "inputSchema": schema}
                    for name, (desc, schema, _) in TOOLS.items()
                ]
            }
        elif method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            if tname not in TOOLS:
                return {"jsonrpc": "2.0", "id": req_id,
                        "error": {"code": -32601, "message": f"unknown tool: {tname}"}}
            _, _, fn = TOOLS[tname]
            try:
                if not isinstance(targs, dict):
                    raise ValueError("tool arguments must be a JSON object")
                # stdout is the JSON-RPC channel: anything a tool prints goes to stderr instead
                with contextlib.redirect_stdout(sys.stderr):
                    data = util.redact_obj(fn(targs))
                result = {"content": [{"type": "text", "text": json.dumps(data, indent=1, default=str)}], "isError": False}
            except (SystemExit, Exception) as exc:
                msg = util.redact_secrets(str(exc.code if isinstance(exc, SystemExit) else exc))
                result = {"content": [{"type": "text", "text": json.dumps({"error": msg})}], "isError": True}
        elif method == "resources/list":
            result = {"resources": RESOURCES}
        elif method == "resources/read":
            uri = str(params.get("uri") or "")
            data = util.redact_obj(_read_resource(uri))
            result = {"contents": [{"uri": uri, "mimeType": "application/json",
                                    "text": json.dumps(data, indent=1, default=str)}]}
        else:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32601, "message": f"method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32603, "message": util.redact_secrets(str(e))}}


def serve(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdio."""
    for stream in (sys.stdin, sys.stdout):       # the protocol is UTF-8 with \n on every host
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", newline="\n")
    inp = stdin or sys.stdin
    out = stdout or sys.stdout
    for line in inp:
        line = line.strip().removeprefix("\ufeff")     # PowerShell may send a byte order mark first
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {e}"}}
        else:
            try:
                resp = handle_request(req)
            except Exception as e:      # one bad message never takes the server down
                resp = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32603, "message": util.redact_secrets(str(e))}}
        if resp is not None:
            out.write(json.dumps(resp, default=str) + "\n")
            out.flush()
    return 0


def server_info() -> dict[str, Any]:
    return {
        "name": "rcx-compute-mcp",
        "version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "transport": "stdio",
        "optional_adapter": True,
        # On Windows this is python.exe itself: MCP clients start servers without a shell, which cannot run .cmd files.
        "launch_command": [*config.paths.RCX_CMD, "mcp", "serve"],
        "tools": sorted(TOOLS.keys()),
        "resources": [r["uri"] for r in RESOURCES],
    }
