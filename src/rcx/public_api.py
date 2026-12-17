"""Colab Public REST API (`colaboratory.googleapis.com`) helper running inside the private CLI venv.

Uses the authenticated account's OAuth credentials with `with_quota_project(project)` and
`x-goog-user-project: <project>` to invoke Google's official Colab Public API (Long-Running
Operations with up to 200s wait deadline, avoiding the legacy `/tun/m/assign` ~30s HTTP 503
frontend cutoff).

Security invariant: runtime proxy tokens and OAuth tokens are written ONLY into the profile's
0600 `sessions.json` via `colab_cli.state.StateStore` and NEVER printed to stdout or stderr.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import HIGH_MEM_ONLY_ACCELERATORS, Accelerator, Shape
from colab_cli.state import SessionState, StateStore
from google.auth.transport.requests import AuthorizedSession

PUBLIC_API = "https://colaboratory.googleapis.com"
TUNNEL_API = "https://colab.research.google.com/tun/m"
SERVICE_USAGE_API = "https://serviceusage.googleapis.com"
COLAB_SERVICE = "colaboratory.googleapis.com"

_SINGLE_SHAPE = {a.value for a in HIGH_MEM_ONLY_ACCELERATORS} | {"G4", "H100"}


def _authorized_session(quota_project: str) -> tuple[AuthorizedSession, dict[str, str]]:
    base_sess = get_credentials(
        os.path.expanduser("~/.colab-cli-oauth-config.json"),
        provider=AuthProvider.OAUTH2,
    )
    creds = base_sess.credentials
    if quota_project and hasattr(creds, "with_quota_project"):
        creds = creds.with_quota_project(quota_project)
    sess = AuthorizedSession(creds)
    hdrs = {
        "Accept": "application/json",
        "X-Colab-Client-Agent": "colab-cli",
    }
    if quota_project:
        hdrs["x-goog-user-project"] = quota_project
    return sess, hdrs


def _public_spec(accelerator: str, high_mem: bool) -> tuple[str, str, str]:
    acc = (accelerator or "CPU").strip().upper()
    if acc in ("CPU", "NONE", ""):
        variant, acc_val = "VARIANT_CPU", "NONE"
    elif acc in ("V5E1", "V6E1"):
        variant, acc_val = "VARIANT_TPU", acc
    else:
        variant, acc_val = "VARIANT_GPU", acc
    use_hm = bool(high_mem) and acc_val not in _SINGLE_SHAPE
    shape = "SHAPE_HIGHMEM" if use_hm else "SHAPE_STANDARD"
    return variant, acc_val, shape


def _parse_error(resp: requests.Response) -> dict[str, Any]:
    reason = None
    msg = resp.reason or f"HTTP {resp.status_code}"
    rpc_code = None
    try:
        data = resp.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg = str(err.get("message") or msg)
            rpc_code = err.get("code")
            for d in err.get("details") or []:
                if isinstance(d, dict) and d.get("reason"):
                    reason = str(d["reason"])
                    break
            if not reason and err.get("status"):
                reason = str(err["status"])
    except Exception:
        if resp.text:
            msg = resp.text.strip()[:300]
    return {
        "ok": False,
        "http_status": resp.status_code,
        "rpc_code": rpc_code,
        "reason": reason,
        "message": msg[:400],
    }


def _parse_op_error(op_err: dict[str, Any]) -> dict[str, Any]:
    reason = None
    for d in op_err.get("details") or []:
        if isinstance(d, dict) and d.get("reason"):
            reason = str(d["reason"])
            break
    return {
        "ok": False,
        "http_status": None,
        "rpc_code": op_err.get("code"),
        "reason": reason,
        "message": str(op_err.get("message") or "operation failed")[:400],
    }


def _runtime_map_path(config_path: str) -> Path:
    return Path(config_path).parent / "public_runtimes.json"


def _write_map_atomic(p: Path, data: dict[str, Any]) -> None:
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _record_runtime_name(config_path: str, session_name: str, endpoint: str, runtime_name: str, url: str) -> None:
    p = _runtime_map_path(config_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lock_p = p.with_name(f"{p.name}.lock")
    with open(lock_p, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            try:
                data = json.loads(p.read_text()) if p.exists() else {}
            except (OSError, json.JSONDecodeError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            # Key ONLY by session_name (never duplicate top-level endpoint keys).
            data[session_name] = {
                "runtime_name": runtime_name,
                "endpoint": endpoint,
                "session": session_name,
                "url": url,
                "ts": time.time(),
            }
            _write_map_atomic(p, data)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _forget_runtime_name(config_path: str, *keys: str) -> None:
    p = _runtime_map_path(config_path)
    if not p.exists():
        return
    key_set = {k for k in keys if k}
    if not key_set:
        return
    lock_p = p.with_name(f"{p.name}.lock")
    with open(lock_p, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            try:
                data = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                return
            if not isinstance(data, dict):
                return
            changed = False
            for k in list(data.keys()):
                rec = data.get(k)
                if k in key_set or (
                    isinstance(rec, dict)
                    and (rec.get("runtime_name") in key_set or rec.get("endpoint") in key_set or rec.get("session") in key_set)
                ):
                    data.pop(k, None)
                    changed = True
            if changed:
                _write_map_atomic(p, data)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _resolve_tunnel_endpoint(sess: AuthorizedSession, proxy_url: str, *, attempts: int = 5) -> str | None:
    """Resolve the canonical Tunnel endpoint ID (`gpu-a100-...`) matching `proxy_url` so
    `colab sessions`, `colab exec`, `colab upload`, and `colab stop` interoperate seamlessly."""
    want_url = (proxy_url or "").rstrip("/")
    want_host = urlparse(want_url).netloc.lower()
    delays = (0.5, 1.0, 1.5, 2.0)
    for attempt in range(max(1, attempts)):
        try:
            r = sess.get(
                f"{TUNNEL_API}/assignments",
                params={"authuser": "0"},
                headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
                timeout=20,
            )
            if r.ok:
                body = r.text.removeprefix(")]}'\n")
                assigns = json.loads(body).get("assignments") or []
                for a in assigns:
                    au = str((a.get("runtimeProxyInfo") or {}).get("url") or "").rstrip("/")
                    if au and au == want_url and a.get("endpoint"):
                        return str(a["endpoint"])
                if want_host:
                    for a in assigns:
                        au = str((a.get("runtimeProxyInfo") or {}).get("url") or "").rstrip("/")
                        if au and urlparse(au).netloc.lower() == want_host and a.get("endpoint"):
                            return str(a["endpoint"])
        except Exception:
            pass
        if attempt + 1 < attempts:
            time.sleep(delays[min(attempt, len(delays) - 1)])
    return None


def _pending_update(path: str | None, **fields: Any) -> None:
    """Record (or with `_done=True` remove) an in-flight CreateRuntime operation for the laptop reaper.

    The file outlives this process on purpose: if the LRO finishes after we stopped waiting (deadline,
    network error, helper killed), the runtime it creates belongs to nobody, and only the operation name
    identifies it. The reaper polls that operation and deletes the runtime unless a job adopted it.
    """
    if not path:
        return
    p = Path(path)
    try:
        if fields.pop("_done", False):
            p.unlink(missing_ok=True)
            return
        data: dict[str, Any] = {}
        if p.exists():
            try:
                data = json.loads(p.read_text()) or {}
            except (OSError, json.JSONDecodeError):
                data = {}
        data.update(fields)
        _write_map_atomic(p, data)
    except OSError:
        pass


def _parse_expire(expire_time: str | None) -> datetime:
    if expire_time:
        try:
            return datetime.fromisoformat(expire_time.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.now(timezone.utc) + timedelta(seconds=3600)


def cmd_create(args) -> int:
    t0 = time.monotonic()
    sess, hdrs = _authorized_session(args.project)
    variant, acc_val, shape = _public_spec(args.accelerator, args.high_mem)
    req_id = args.request_id or str(uuid.uuid4())
    body = {"runtimeSpec": {"variant": variant, "accelerator": acc_val, "shape": shape}}

    try:
        r = sess.post(
            f"{PUBLIC_API}/v1beta/runtimes",
            params={"requestId": req_id},
            json=body,
            headers=hdrs,
            timeout=60,
        )
    except requests.RequestException as e:
        json.dump({
            "ok": False, "http_status": None, "rpc_code": None, "reason": "NETWORK_ERROR",
            "message": f"CreateRuntime request error: {e}", "elapsed_s": round(time.monotonic() - t0, 2),
        }, sys.stdout)
        return 0

    if not r.ok:
        out = _parse_error(r)
        out["elapsed_s"] = round(time.monotonic() - t0, 2)
        json.dump(out, sys.stdout)
        return 0

    op = r.json()
    op_name = op.get("name")
    if op_name:
        _pending_update(args.pending_file, operation=op_name, request_id=req_id)
    deadline = t0 + max(30.0, float(args.wait_seconds))
    while not op.get("done") and time.monotonic() < deadline and op_name:
        rem = max(5, min(60, int(deadline - time.monotonic())))
        try:
            rw = sess.get(
                f"{PUBLIC_API}/v1/{op_name}:wait",
                params={"timeout": f"{rem}s"},
                headers=hdrs,
                timeout=rem + 30,
            )
        except requests.exceptions.ReadTimeout:
            # LRO may still be running server-side; re-poll the same operation instead of duplicating.
            continue
        except requests.RequestException as e:
            json.dump({
                "ok": False, "http_status": None, "rpc_code": None, "reason": "NETWORK_ERROR",
                "message": f"waitOperation error: {e}", "operation": op_name,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }, sys.stdout)
            return 0
        if not rw.ok:
            out = _parse_error(rw)
            out["operation"] = op_name
            out["elapsed_s"] = round(time.monotonic() - t0, 2)
            json.dump(out, sys.stdout)
            return 0
        op = rw.json()

    elapsed = round(time.monotonic() - t0, 2)
    if not op.get("done"):
        json.dump({
            "ok": False, "http_status": None, "rpc_code": 4, "reason": "DEADLINE_EXCEEDED",
            "message": f"CreateRuntime operation {op_name} did not complete within {args.wait_seconds:g}s",
            "operation": op_name, "elapsed_s": elapsed,
        }, sys.stdout)
        return 0

    if op.get("error"):
        _pending_update(args.pending_file, _done=True)   # the operation failed: no runtime exists
        out = _parse_op_error(op["error"])
        out["operation"] = op_name
        out["elapsed_s"] = elapsed
        json.dump(out, sys.stdout)
        return 0

    rt = op.get("response") or {}
    runtime_name = str(rt.get("name") or "")
    ci = rt.get("connectionInfo") or {}
    proxy_url = str(ci.get("url") or "")
    proxy_token = str(ci.get("token") or "")
    if not runtime_name or not proxy_url or not proxy_token:
        json.dump({
            "ok": False, "http_status": None, "rpc_code": None, "reason": "MISSING_CONNECTION_INFO",
            "message": f"CreateRuntime response missing connectionInfo for {runtime_name or '?'}",
            "elapsed_s": elapsed,
        }, sys.stdout)
        return 0

    tunnel_ep = str(ci.get("endpoint") or "") or _resolve_tunnel_endpoint(sess, proxy_url)
    endpoint = tunnel_ep or runtime_name.removeprefix("runtimes/")
    rt_spec = rt.get("runtimeSpec") or {}
    got_var = str(rt_spec.get("variant") or variant)
    got_acc = str(rt_spec.get("accelerator") or acc_val).upper()
    got_shape = str(rt_spec.get("shape") or shape)

    cli_variant = "GPU" if got_var == "VARIANT_GPU" else ("TPU" if got_var == "VARIANT_TPU" else "DEFAULT")
    cli_shape = Shape.HIGH_RAM.name if got_shape == "SHAPE_HIGHMEM" else Shape.STANDARD.name
    try:
        cli_acc = Accelerator(got_acc).value
    except ValueError:
        cli_acc = Accelerator.NONE.value

    sess_state = SessionState(
        name=args.session,
        token=proxy_token,
        url=proxy_url,
        endpoint=endpoint,
        token_expires_at=_parse_expire(ci.get("expireTime")),
        variant=cli_variant,
        accelerator=cli_acc,
        machine_shape=cli_shape,
    )
    StateStore(args.config).add(sess_state)
    _record_runtime_name(args.config, args.session, endpoint, runtime_name, proxy_url)
    _pending_update(args.pending_file, _done=True)       # handed to the caller: tracked from here on

    json.dump({
        "ok": True,
        "endpoint": endpoint,
        "tunnel_endpoint_resolved": bool(tunnel_ep),
        "runtime_name": runtime_name,
        "accelerator": "CPU" if cli_acc == "NONE" else cli_acc,
        "variant": cli_variant,
        "machine_shape": cli_shape,
        "high_mem": cli_shape == Shape.HIGH_RAM.name,
        "version": rt.get("version"),
        "elapsed_s": elapsed,
    }, sys.stdout)
    return 0


def cmd_operation(args) -> int:
    """Report a CreateRuntime operation: whether it is done and which runtime it created (no secrets)."""
    sess, hdrs = _authorized_session(args.project)
    try:
        r = sess.get(f"{PUBLIC_API}/v1/{args.name}", headers=hdrs, timeout=30)
    except requests.RequestException as e:
        json.dump({"ok": False, "reason": "NETWORK_ERROR", "message": str(e)[:300]}, sys.stdout)
        return 0
    if r.status_code == 404:
        json.dump({"ok": True, "done": True, "gone": True}, sys.stdout)
        return 0
    if not r.ok:
        json.dump(_parse_error(r), sys.stdout)
        return 0
    op = r.json()
    out: dict[str, Any] = {"ok": True, "done": bool(op.get("done")), "failed": bool(op.get("error"))}
    rt = op.get("response") or {}
    if rt.get("name"):
        ci = rt.get("connectionInfo") or {}
        out["runtime_name"] = str(rt["name"])
        ep = str(ci.get("endpoint") or "")
        if not ep and ci.get("url"):
            ep = _resolve_tunnel_endpoint(sess, str(ci["url"]), attempts=2) or ""
        out["endpoint"] = ep or None
    json.dump(out, sys.stdout)
    return 0


def cmd_delete(args) -> int:
    sess, hdrs = _authorized_session(args.project)
    rname = args.runtime_name
    if not rname and args.config:
        p = _runtime_map_path(args.config)
        if p.exists():
            try:
                data = json.loads(p.read_text())
                if isinstance(data, dict):
                    for key in (args.session, args.endpoint):
                        if key and isinstance(data.get(key), dict) and data[key].get("runtime_name"):
                            rname = str(data[key]["runtime_name"])
                            break
                    if not rname:
                        for rec in data.values():
                            if not isinstance(rec, dict) or not rec.get("runtime_name"):
                                continue
                            if (args.session and rec.get("session") == args.session) or (
                                args.endpoint and rec.get("endpoint") == args.endpoint
                            ):
                                rname = str(rec["runtime_name"])
                                break
            except (OSError, json.JSONDecodeError):
                pass
    if not rname and args.endpoint:
        # Resolve from live Public API list if endpoint matches runtime id or connectionInfo.endpoint.
        try:
            rl = sess.get(f"{PUBLIC_API}/v1beta/runtimes", headers=hdrs, timeout=30)
            if rl.ok:
                for rt in rl.json().get("runtimes") or []:
                    ci = rt.get("connectionInfo") or {}
                    if ci.get("endpoint") == args.endpoint or rt.get("name") in (args.endpoint, f"runtimes/{args.endpoint}"):
                        rname = str(rt["name"])
                        break
        except requests.RequestException:
            pass
    if not rname:
        json.dump({"ok": False, "reason": "NOT_FOUND", "message": "runtime_name could not be resolved"}, sys.stdout)
        return 0
    if not rname.startswith("runtimes/"):
        rname = f"runtimes/{rname}"
    try:
        r = sess.delete(f"{PUBLIC_API}/v1beta/{rname}", params={"allowMissing": "true"}, headers=hdrs, timeout=30)
    except requests.RequestException as e:
        json.dump({"ok": False, "http_status": None, "rpc_code": None, "reason": "NETWORK_ERROR", "message": str(e)[:300]}, sys.stdout)
        return 0
    if not r.ok:
        json.dump(_parse_error(r), sys.stdout)
        return 0
    if args.config:
        _forget_runtime_name(args.config, *(k for k in (rname, args.session, args.endpoint) if k))
        if args.session:
            try:
                StateStore(args.config).remove(args.session)
            except Exception:
                pass
    json.dump({"ok": True, "deleted": rname}, sys.stdout)
    return 0


def cmd_probe(args) -> int:
    sess, hdrs = _authorized_session(args.project)
    out: dict[str, Any] = {"ok": False, "project": args.project}
    try:
        r_sub = sess.get(f"{PUBLIC_API}/v1beta/subscription", headers=hdrs, timeout=25)
    except requests.RequestException as e:
        out.update({"reason": "NETWORK_ERROR", "message": str(e)[:300]})
        json.dump(out, sys.stdout)
        return 0
    if not r_sub.ok:
        err = _parse_error(r_sub)
        out.update(err)
        json.dump(out, sys.stdout)
        return 0
    sub = r_sub.json()
    out["subscription_tier"] = sub.get("tier")
    try:
        r_specs = sess.get(f"{PUBLIC_API}/v1beta/runtimespecs", headers=hdrs, timeout=25)
        if r_specs.ok:
            specs = r_specs.json().get("runtimeSpecs") or []
            out["eligible_specs"] = [s.get("key") for s in specs if s.get("eligible")]
            out["ineligible_specs"] = [s.get("key") for s in specs if not s.get("eligible")]
    except requests.RequestException:
        pass
    try:
        r_rts = sess.get(f"{PUBLIC_API}/v1beta/runtimes", headers=hdrs, timeout=25)
        if r_rts.ok:
            rts = r_rts.json().get("runtimes") or []
            out["active_runtimes"] = [
                {
                    "name": rt.get("name"),
                    "endpoint": (rt.get("connectionInfo") or {}).get("endpoint"),
                    "spec": rt.get("runtimeSpec"),
                    "version": rt.get("version"),
                }
                for rt in rts
            ]
    except requests.RequestException:
        pass
    out["ok"] = True
    json.dump(out, sys.stdout)
    return 0


def cmd_enable(args) -> int:
    sess, hdrs = _authorized_session(args.project)
    svc_url = f"{SERVICE_USAGE_API}/v1/projects/{args.project}/services/{COLAB_SERVICE}"
    try:
        r = sess.get(svc_url, timeout=30)
    except requests.RequestException as e:
        json.dump({"ok": False, "project": args.project, "reason": "NETWORK_ERROR", "message": str(e)[:300]}, sys.stdout)
        return 0
    if not r.ok:
        out = _parse_error(r)
        out["project"] = args.project
        json.dump(out, sys.stdout)
        return 0
    state = r.json().get("state")
    enabled_now = False
    if state != "ENABLED":
        try:
            re_en = sess.post(f"{svc_url}:enable", json={}, timeout=60)
        except requests.RequestException as e:
            json.dump({"ok": False, "project": args.project, "reason": "NETWORK_ERROR", "message": str(e)[:300]}, sys.stdout)
            return 0
        if not re_en.ok:
            out = _parse_error(re_en)
            out["project"] = args.project
            json.dump(out, sys.stdout)
            return 0
        op = re_en.json()
        op_name = op.get("name")
        if op_name and not op.get("done"):
            for _ in range(30):
                time.sleep(2)
                try:
                    rop = sess.get(f"{SERVICE_USAGE_API}/v1/{op_name}", timeout=30)
                except requests.RequestException:
                    continue
                if rop.ok and rop.json().get("done"):
                    if rop.json().get("error"):
                        out = _parse_op_error(rop.json()["error"])
                        out["project"] = args.project
                        json.dump(out, sys.stdout)
                        return 0
                    break
        enabled_now = True
    # Verify access immediately after enabling.
    try:
        r_sub = sess.get(f"{PUBLIC_API}/v1beta/subscription", headers=hdrs, timeout=25)
    except requests.RequestException as e:
        json.dump({"ok": False, "project": args.project, "service_enabled": True, "reason": "NETWORK_ERROR", "message": str(e)[:300]}, sys.stdout)
        return 0
    if not r_sub.ok:
        out = _parse_error(r_sub)
        out["project"] = args.project
        out["service_enabled"] = True
        json.dump(out, sys.stdout)
        return 0
    try:
        r_specs = sess.get(f"{PUBLIC_API}/v1beta/runtimespecs", headers=hdrs, timeout=25)
        elig = [s.get("key") for s in (r_specs.json().get("runtimeSpecs") or []) if s.get("eligible")] if r_specs.ok else []
    except requests.RequestException:
        elig = []
    json.dump({
        "ok": True,
        "project": args.project,
        "service": COLAB_SERVICE,
        "enabled_now": enabled_now,
        "subscription_tier": r_sub.json().get("tier"),
        "eligible_specs": elig,
    }, sys.stdout)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create")
    c.add_argument("--project", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--session", required=True)
    c.add_argument("--accelerator", required=True)
    c.add_argument("--high-mem", action="store_true")
    c.add_argument("--wait-seconds", type=float, default=200.0)
    c.add_argument("--request-id", default=None)
    c.add_argument("--pending-file", default=None)
    c.set_defaults(func=cmd_create)

    o = sub.add_parser("operation")
    o.add_argument("--project", required=True)
    o.add_argument("--name", required=True)
    o.set_defaults(func=cmd_operation)

    d = sub.add_parser("delete")
    d.add_argument("--project", required=True)
    d.add_argument("--config", default=None)
    d.add_argument("--session", default=None)
    d.add_argument("--endpoint", default=None)
    d.add_argument("--runtime-name", default=None)
    d.set_defaults(func=cmd_delete)

    pr = sub.add_parser("probe")
    pr.add_argument("--project", required=True)
    pr.set_defaults(func=cmd_probe)

    en = sub.add_parser("enable")
    en.add_argument("--project", required=True)
    en.set_defaults(func=cmd_enable)

    args = p.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
