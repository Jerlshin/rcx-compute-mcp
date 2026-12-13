"""`rcx doctor`: one-screen health check of the whole infrastructure."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from rcx import colabcli, accounts, config, paths, reaper, skills, storage


def _line(ok: bool | None, what: str, detail: str = "") -> bool:
    mark = {True: "ok  ", False: "FAIL", None: "warn"}[ok]
    print(f"[{mark}] {what}" + (f" - {detail}" if detail else ""))
    return ok is not False


def run(live: bool = False) -> int:
    good = True
    res = subprocess.run([str(paths.COLAB_BIN), "version"], capture_output=True, text=True)
    good &= _line(res.returncode == 0, "official Colab CLI", (res.stdout or res.stderr).strip().splitlines()[-1]
                  if (res.stdout or res.stderr) else str(paths.COLAB_BIN))
    py = paths.VENV / "bin" / "python"
    res = subprocess.run([str(py), "-c", "import rcx_keyring, keyring; print(keyring.__name__)"],
                         capture_output=True, text=True)
    good &= _line(res.returncode == 0, "per-account keychain backend importable in the CLI venv",
                  res.stderr.strip()[-200:])
    which = shutil.which("colab")
    good &= _line(which is not None and Path(which).resolve() == (paths.ROOT / "bin" / "colab").resolve(),
                  "`colab` on PATH is the research-compute guard", which or "not on PATH")
    _line(shutil.which("rcx") is not None, "`rcx` on PATH", shutil.which("rcx") or "missing")
    _line(paths.CONFIG.exists(), "config", str(paths.CONFIG))
    for name, acct in config.accounts().items():
        if not acct.email:
            good &= _line(False, f"account {name}", f"accounts.{name}.email is not set in {paths.CONFIG} "
                          "(delete the table if you don't use this account)")
            continue
        tok = accounts.has_token(name)
        v = accounts.verify(name, live=live) if tok else {"ok": False, "reason": "not signed in"}
        ok = v["ok"] if tok else None
        detail = f"{acct.email}: " + ("verified" + (" (live)" if live else " (cached)") if v["ok"] else v["reason"])
        if not tok:
            detail += f"  -> run `rcx auth login {name}` in a terminal"
        _line(ok, f"account {name}", detail)
    m = storage.local_mount(config.primary_account())
    _line(m is not None, "primary Google Drive (Drive for desktop)", str(m) if m else "not mounted")
    root = storage.local_root(config.primary_account())
    synced, why = storage.primary_storage_synced()
    _line(synced or None, "primary storage really syncing to Google Drive", why)
    from rcx import gdrive

    for r in gdrive.status(live=live):
        if not r["client"]:
            _line(None, f"Drive API access {r['account']} (automatic dataset sharing)",
                  f"not set up -> rcx drive setup {r['account']} --client-json FILE (docs/RUNBOOK.md section 5)")
            continue
        ok = (r["verified"] if live else r["token"]) and not r["error"]
        _line(ok or None, f"Drive API access {r['account']}", (r["error"] or ("verified" if r["verified"] else
              "token stored" if r["token"] else f"-> rcx drive login {r['account']}")))
    _line(not colabcli.legacy_token_present(), "no shared legacy Colab token file",
          str(colabcli.LEGACY_TOKEN) + (" EXISTS - move it away" if colabcli.legacy_token_present() else " absent"))
    _line(bool(root and root.exists()) or None, "primary storage tree", str(root) + ("" if root and root.exists()
                                                                            else "  -> rcx storage init"))
    for line in skills.status():
        _line(line.startswith("ok"), "skill " + line.split(None, 1)[1].strip())
    _line(reaper.agent_status() == "loaded" or None, "reaper LaunchAgent", reaper.agent_status())
    ssh_key = any((paths.REAL_HOME / ".ssh" / k).exists() for k in ("id_ed25519.pub", "id_ecdsa.pub"))
    _line(ssh_key or None, "ssh key for `colab ssh -- CMD`", "~/.ssh/id_ed25519.pub" if ssh_key else "none")
    st = os.statvfs(str(paths.REAL_HOME))
    free_gb = st.f_bavail * st.f_frsize / 1e9
    _line(free_gb > 20 or None, "local disk", f"{free_gb:.0f} GB free")
    min_drive_gb = float((config.load().get("storage") or {}).get("min_drive_free_gb", 50) or 0)
    if min_drive_gb > 0:
        q = storage.quota(config.primary_account())
        if q:
            rem_gb = q[0]["remaining_bytes"] / 1e9
            _line(rem_gb >= min_drive_gb or None, "primary Drive quota",
                  f"{rem_gb:.0f} GB free (threshold {min_drive_gb:g} GB)")
    print("\n(--live also checks identities and provider-reported balances online)" if not live else "")
    return 0 if good else 1
