"""Adopt an existing live server-side Colab assignment into a profile's sessions.json.

Runs inside the private CLI venv with the per-account keyring profile set (just like
rcx.ccu_probe). Uses the official `colab_cli` client (`list_assignments`) and `StateStore`
so runtime proxy tokens never cross stdout/stderr or enter RCX logs or SQLite.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from colab_cli.client import HIGH_MEM_ONLY_ACCELERATORS, Accelerator, Shape
from colab_cli.common import state
from colab_cli.state import SessionState

from rcx import ledger

_SINGLE_SHAPE = set(HIGH_MEM_ONLY_ACCELERATORS) | {Accelerator.G4, Accelerator.H100}


def _norm_acc(value: str | None) -> str:
    acc = (value or "").strip().upper()
    return "NONE" if acc in ("", "CPU", "NONE") else acc


def foreign_jobs(url: str, token: str) -> list[str]:
    """rcx jobs on this runtime that this machine's ledger does not know: it is in use by rcx on another machine.
    An unreachable or brand-new runtime answers nothing, which counts as no foreign job."""
    import requests

    try:
        r = requests.get(f"{url.rstrip('/')}/api/contents/content/rcx", timeout=(10, 20),
                         params={"authuser": "0", "colab-runtime-proxy-token": token},
                         headers={"X-Colab-Client-Agent": "colab-cli"})
        items = r.json().get("content") if r.status_code == 200 else None
        names = [str(i.get("name")) for i in items or [] if isinstance(i, dict)]
    except (requests.RequestException, ValueError, AttributeError):
        return []
    return [n for n in names if re.fullmatch(r"j-\d{8}-\d{6}-[0-9a-f]+", n) and ledger.get_job(n) is None]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="path to profile sessions.json")
    p.add_argument("--session", required=True, help="local session name to bind")
    p.add_argument("--endpoint", default=None, help="explicit server endpoint id to adopt")
    p.add_argument("--accelerator", default=None, help="expected accelerator (e.g. A100, L4, T4, CPU)")
    p.add_argument("--high-mem", action="store_true", help="require high-RAM shape when accelerator supports it")
    p.add_argument("--exclude-endpoint", action="append", default=[], help="endpoints to skip")
    p.add_argument("--dry-run", action="store_true", help="report matching assignment without writing sessions.json")
    args = p.parse_args(argv)

    state.config_path = args.config
    assignments = state.client.list_assignments()
    stored = state.store.list()
    stored_endpoints = {s.endpoint for s in stored.values() if s.endpoint}
    excluded = set(args.exclude_endpoint or [])
    want_acc = _norm_acc(args.accelerator) if args.accelerator else None

    chosen = None
    if args.endpoint:
        for a in assignments:
            if a.endpoint == args.endpoint:
                if a.endpoint in excluded:
                    json.dump({"adopted": False, "reason": f"endpoint {a.endpoint} is excluded"}, sys.stdout)
                    return 0
                if want_acc and a.accelerator.value.upper() != want_acc:
                    json.dump({
                        "adopted": False,
                        "reason": f"endpoint {a.endpoint} is {a.accelerator.value}, expected {want_acc}",
                    }, sys.stdout)
                    return 0
                chosen = a
                break
        if chosen is None:
            json.dump({"adopted": False, "reason": f"endpoint {args.endpoint} not found on server"}, sys.stdout)
            return 0
    else:
        for a in assignments:
            if a.endpoint in excluded or a.endpoint in stored_endpoints:
                continue
            if want_acc and a.accelerator.value.upper() != want_acc:
                continue
            if args.high_mem and a.accelerator not in _SINGLE_SHAPE and a.machine_shape != Shape.HIGH_RAM:
                continue
            chosen = a
            break
        if chosen is None:
            json.dump({"adopted": False, "reason": "no matching unmanaged server assignment found"}, sys.stdout)
            return 0

    others = foreign_jobs(chosen.runtime_proxy_info.url, chosen.runtime_proxy_info.token)
    if others:
        json.dump({"adopted": False, "foreign": True, "reason": f"endpoint {chosen.endpoint} is running rcx job "
                   f"{others[0]} started on another machine; it is left alone"}, sys.stdout)
        return 0

    if not args.dry_run:
        sess_state = SessionState(
            name=args.session,
            token=chosen.runtime_proxy_info.token,
            url=chosen.runtime_proxy_info.url,
            endpoint=chosen.endpoint,
            token_expires_at=chosen.runtime_proxy_info.expires_at(),
            variant=chosen.variant.name,
            accelerator=chosen.accelerator.value,
            machine_shape=chosen.machine_shape.name,
        )
        state.store.add(sess_state)

    json.dump({
        "adopted": True,
        "endpoint": chosen.endpoint,
        "accelerator": "CPU" if chosen.accelerator == Accelerator.NONE else chosen.accelerator.value,
        "variant": chosen.variant.name,
        "machine_shape": chosen.machine_shape.name,
    }, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
