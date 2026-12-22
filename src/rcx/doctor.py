"""`rcx doctor`: one-screen health check of the whole infrastructure (human and --json)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from rcx import (accounts, colabcli, config, failures, hardware, hostid, paths, queue_mgr, reaper, registry, skills,
                 storage)
from rcx.platform import host


def _item(ok: bool | None, what: str, detail: str = "") -> dict[str, Any]:
    status = {True: "ok", False: "fail", None: "warn"}[ok]
    return {"status": status, "ok": ok, "check": what, "detail": detail}


def _is_guard(which: Path) -> bool:
    if host.name != "windows":
        return which.resolve() == paths.GUARD_BIN.resolve()
    return paths.GUARD_BIN.is_file() and which.is_file() and which.read_bytes() == paths.GUARD_BIN.read_bytes()


def _credential_store_item() -> dict[str, Any]:
    """A read of a name that does not exist: proves the store answers, without touching any credential."""
    import rcx_keyring

    try:
        rcx_keyring.default_store().get_password("research-compute/doctor", "probe")
    except Exception as e:
        return _item(False, "secure credential store", f"{host.credential_store}: {str(e)[:200]}")
    return _item(True, "secure credential store", host.credential_store)


def _state_location() -> dict[str, Any]:
    """The ledger is a live SQLite database: a cloud-synchronised folder would corrupt it and mix machines."""
    root = str(paths.STATE.resolve()).replace("\\", "/").lower()
    marks = [str(v).replace("\\", "/").lower().rstrip("/") + "/" for k in ("OneDrive", "OneDriveCommercial",
             "OneDriveConsumer") if (v := os.environ.get(k))]
    synced = any(root.startswith(m) for m in marks) or any(x in root for x in ("/my drive/", "/cloudstorage/", "/dropbox/"))
    why = hostid.foreign_state()
    if synced:
        return _item(False, "state directory", f"{paths.STATE} is inside a cloud-synchronised folder; move rcx out of it")
    return _item(why is None, "state directory", why or f"belongs to this machine (host {hostid.host_id()[:8]})")


def check(*, live: bool = False) -> dict[str, Any]:
    """Run full non-allocating installation, registry, auth, storage, and resilience checks."""
    items: list[dict[str, Any]] = []

    res = subprocess.run([str(paths.COLAB_BIN), "version"], capture_output=True, text=True)
    items.append(_item(
        res.returncode == 0,
        "official Colab CLI",
        (res.stdout or res.stderr).strip().splitlines()[-1] if (res.stdout or res.stderr) else str(paths.COLAB_BIN),
    ))

    py = host.venv_python(paths.VENV)
    if py.exists():
        res2 = subprocess.run([str(py), "-c", "import rcx_keyring, keyring; print(keyring.__name__)"],
                              capture_output=True, text=True)
        items.append(_item(res2.returncode == 0, "per-account keychain backend importable in the CLI venv",
                           res2.stderr.strip()[-200:]))
        items.append(_credential_store_item())
    else:
        items.append(_item(None, "per-account keychain backend importable in the CLI venv", f"{py} absent"))

    which = shutil.which("colab")
    items.append(_item(
        which is not None and _is_guard(Path(which)),
        "`colab` on PATH is the research-compute guard",
        which or "not on PATH",
    ))
    items.append(_item(shutil.which("rcx") is not None, "`rcx` on PATH", shutil.which("rcx") or "missing"))
    items.append(_item(paths.CONFIG.exists(), "config", str(paths.CONFIG)))
    items.append(_state_location())
    hw = hardware.summary()
    gpus = ", ".join(f"{g['name']} {g['memory_total_mb']} MB (driver {g['driver']})" for g in hw["gpus"])
    items.append(_item(True, "local compute", f"{', '.join(hw['devices'])}; {hw['ram_gb'] or '?'} GB RAM"
                       + (f"; {gpus}" if gpus else "")))

    # Registry invariants
    vr = registry.validate()
    if vr.ok:
        items.append(_item(
            True, "account registry",
            f"{vr.enabled_count}/{vr.total_count} enabled; primary storage = {vr.primary_account}",
        ))
    else:
        items.append(_item(False, "account registry", "; ".join(vr.errors)))
    for w in vr.warnings:
        items.append(_item(None, "config warning", w))
    if registry.needs_migration():
        items.append(_item(None, "config schema", "schema v1 detected -> optional upgrade with `rcx config migrate`"))

    # Per-account auth + circuit breaker health
    for name, acct in config.accounts(include_disabled=True).items():
        role_tag = f"{acct.role}, {acct.provider}"
        if not acct.enabled:
            items.append(_item(None, f"account {name} ({role_tag})", "disabled in config.toml"))
            continue
        if not acct.email:
            items.append(_item(
                False, f"account {name} ({role_tag})",
                f"accounts.{name}.email is not set in {paths.CONFIG} (disable or remove if unused)",
            ))
            continue
        tok = accounts.has_token(name)
        v = accounts.verify(name, live=live) if tok else {"ok": False, "reason": "not signed in"}
        ok = v["ok"] if tok else None
        detail = f"{acct.email}: " + ("verified" + (" (live)" if live else " (cached)") if v["ok"] else v["reason"])
        if not tok:
            detail += f"  -> run `rcx auth login {name}` in a terminal"
        brk = failures.breaker_status(name, None)
        if brk["state"] == "open":
            ok = None
            detail += f" [breaker OPEN {brk['cooldown_remaining_s']:.0f}s: {brk.get('last_failure_kind')}]"
        items.append(_item(ok, f"account {name} ({role_tag})", detail))

    # Primary storage checks
    try:
        prim = config.primary_account()
    except config.ConfigError as e:
        prim = None
        items.append(_item(False, "primary storage account", str(e)))

    if prim:
        m = storage.local_mount(prim)
        api = storage.mode() == "api"
        items.append(_item(m is not None or (None if api else False), f"primary Google Drive ({prim}, Drive for desktop)",
                           str(m) if m else "not mounted" + ("; using the Drive API instead" if api else "")))
        if m:
            owner_ok, owner_why = storage.mount_identity(prim)
            items.append(_item(owner_ok, "mounted Drive belongs to the primary account", owner_why))
        root = storage.local_root(prim)
        synced, why = storage.primary_storage_synced()
        items.append(_item(synced or None, "primary storage really syncing to Google Drive", why))
        if not api:
            items.append(_item(bool(root and root.exists()) or None, "primary storage tree",
                               str(root) + ("" if root and root.exists() else "  -> rcx storage init")))

    from rcx import gdrive

    for r in gdrive.status(live=live):
        if not r.get("enabled", True):
            continue
        if r["account"] != prim and config.shared_primary_storage() and not (r["client"] and r["token"]):
            items.append(_item(True, f"Drive API access {r['account']}",
                               "not needed: its runtimes store in the primary Drive with the primary's token (ADR-007)"))
            continue
        if not r["client"]:
            items.append(_item(None, f"Drive API access {r['account']}",
                               f"not set up -> rcx drive setup {r['account']} --client-json FILE (docs/RUNBOOK.md section 5)"))
            continue
        ok = (r["verified"] if live else r["token"]) and not r["error"]
        items.append(_item(ok or None, f"Drive API access {r['account']}", (r["error"] or ("verified" if r["verified"] else
              "token stored" if r["token"] else f"-> rcx drive login {r['account']}"))))

    items.append(_item(
        not colabcli.legacy_token_present(),
        "no shared legacy Colab token file",
        str(colabcli.LEGACY_TOKEN) + (" EXISTS - move it away" if colabcli.legacy_token_present() else " absent"),
    ))

    # Open circuit breakers & queue/reservations visibility
    open_breakers = [b for b in failures.list_breakers() if b["state"] == "open"]
    if open_breakers:
        summary_b = ", ".join(f"{b['scope_key']} ({b['cooldown_remaining_s']:.0f}s)" for b in open_breakers[:6])
        items.append(_item(None, "open circuit breakers", summary_b))
    q = queue_mgr.list_queue()
    res_active = queue_mgr.active_reservations()
    items.append(_item(True, "queue & reservations", f"{len(q)} queued/claimed, {len(res_active)} active reservation(s)"))

    for line in skills.status():
        items.append(_item(line.startswith("ok"), "skill " + line.split(None, 1)[1].strip()))
    items.append(_item(reaper.agent_ok() or None, f"reaper {host.periodic_task}", reaper.agent_status()))
    ssh_key = any((paths.REAL_HOME / ".ssh" / k).exists() for k in ("id_ed25519.pub", "id_ecdsa.pub"))
    items.append(_item(ssh_key or None, "ssh key for `colab ssh -- CMD`", "~/.ssh/id_ed25519.pub" if ssh_key else "none"))
    free_gb = host.disk_free(paths.RUNS) / 1e9
    items.append(_item(free_gb > 20 or None, "local disk", f"{free_gb:.0f} GB free on the volume of {paths.RUNS}"))
    min_drive_gb = float((config.load().get("storage") or {}).get("min_drive_free_gb", 50) or 0)
    if prim and min_drive_gb > 0:
        qinfo = storage.quota(prim)
        if qinfo and qinfo[0]["remaining_bytes"] is not None:
            rem_gb = qinfo[0]["remaining_bytes"] / 1e9
            items.append(_item(rem_gb >= min_drive_gb or None, "primary Drive quota",
                               f"{rem_gb:.0f} GB free (threshold {min_drive_gb:g} GB)"))

    good = all(it["ok"] is not False for it in items)
    return {
        "ok": good,
        "live": live,
        "validation": vr.to_dict(),
        "checks": items,
    }


def run(live: bool = False) -> int:
    report = check(live=live)
    for it in report["checks"]:
        mark = {"ok": "ok  ", "fail": "FAIL", "warn": "warn"}[it["status"]]
        detail = it["detail"]
        print(f"[{mark}] {it['check']}" + (f" - {detail}" if detail else ""))
    print("\n(--live also checks identities and provider-reported balances online)" if not live else "")
    return 0 if report["ok"] else 1
