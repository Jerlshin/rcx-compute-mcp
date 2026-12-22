"""macOS host: login Keychain, osascript dialogs, caffeinate, launchd, CloudStorage mounts, File Provider state."""

from __future__ import annotations

import os
import platform
import plistlib
import re
import subprocess
from pathlib import Path

from rcx.platform.posix import PosixHost

TASK_LABEL = "com.user.research-compute.reaper"


class MacHost(PosixHost):
    name = "macos"
    label = "macOS"
    credential_store = "macOS Keychain"
    periodic_task = "LaunchAgent"
    local_devices = ("cpu", "mps", "mlx") if platform.machine() == "arm64" else ("cpu",)

    def machine_id(self):
        try:
            out = subprocess.run(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True,
                                 text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
        return m.group(1) if m else None

    def total_ram(self):
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                      timeout=5).stdout.strip())
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return super().total_ram()

    def spawn_detached(self, argv, *, env, stdout):
        # caffeinate -i: no idle sleep while the engine lives; it exits with the engine.
        wrap = ["/usr/bin/caffeinate", "-i"] if Path("/usr/bin/caffeinate").exists() else []
        return super().spawn_detached([*wrap, *argv], env=env, stdout=stdout)

    # dialogs
    def gui_available(self):
        if os.environ.get("RCX_NO_GUI"):
            return False
        if os.environ.get("SSH_CONNECTION") and not os.environ.get("TERM_PROGRAM"):
            return False
        return Path("/usr/bin/osascript").exists()

    def confirm(self, title, text, timeout_s):
        script = ("on run argv\n"
                  " set r to display dialog (item 1 of argv) with title \"research-compute\" "
                  "buttons {\"Deny\", \"Approve\"} default button \"Deny\" cancel button \"Deny\" "
                  f"with icon caution giving up after {int(timeout_s)}\n"
                  " if gave up of r then return \"timeout\"\n"
                  " return button returned of r\nend run")
        try:
            res = subprocess.run(["/usr/bin/osascript", "-e", script, text], capture_output=True, text=True,
                                 timeout=timeout_s + 30)
        except subprocess.TimeoutExpired:
            return "timeout"
        out = (res.stdout or "").strip()
        if res.returncode == 0 and out == "Approve":
            return "approve"
        return "timeout" if out == "timeout" else "deny"

    def notify(self, title, message):
        script = 'on run argv\n display notification (item 2 of argv) with title (item 1 of argv)\nend run'
        try:
            subprocess.run(["/usr/bin/osascript", "-e", script, title, message], capture_output=True, timeout=10)
        except Exception:
            pass

    # launchd
    @property
    def _plist(self) -> Path:
        return self.real_home() / "Library" / "LaunchAgents" / f"{TASK_LABEL}.plist"

    def task_install(self, argv, *, interval_s, log, env):
        plist = self._plist
        plist.parent.mkdir(parents=True, exist_ok=True)
        with open(plist, "wb") as f:
            plistlib.dump({
                "Label": TASK_LABEL,
                "ProgramArguments": list(argv),
                "StartInterval": int(interval_s),
                "RunAtLoad": False,
                "StandardOutPath": str(log.with_name("reaper.out.log")),
                "StandardErrorPath": str(log.with_name("reaper.err.log")),
                "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"},
                "ProcessType": "Background",
                "LowPriorityIO": True,
            }, f)
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(plist)], capture_output=True)
        res = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(plist)], capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"rcx: launchctl bootstrap failed: {res.stderr.strip()}")
        return str(plist)

    def task_uninstall(self):
        if not self._plist.exists():
            return ""
        subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(self._plist)], capture_output=True)
        self._plist.unlink()
        return str(self._plist)

    def task_status(self):
        if not self._plist.exists():
            return {"installed": False, "detail": "not installed"}
        res = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{TASK_LABEL}"], capture_output=True, text=True)
        return {"installed": True, "detail": "loaded" if res.returncode == 0 else "installed but not loaded"}

    # Drive for desktop
    def drive_mounts(self, email):
        return [p for p in (self.real_home() / "Library" / "CloudStorage").glob(f"GoogleDrive-{email}/My Drive")
                if p.is_dir()]

    def drivefs_dir(self):
        return self.real_home() / "Library" / "Application Support" / "Google" / "DriveFS"

    def drive_app_running(self):
        return subprocess.run(["pgrep", "-x", "Google Drive"], capture_output=True).returncode == 0

    def file_id(self, path):
        try:
            r = subprocess.run(["xattr", "-p", "com.google.drivefs.item-id#S", str(path)], capture_output=True,
                               text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    def sync_state(self, path):
        """File Provider view of a Drive for desktop item: is it really on Google's servers?"""
        try:
            r = subprocess.run(["fileproviderctl", "evaluate", str(path)], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"known": False, "error": str(e)}
        out = r.stdout + r.stderr

        def flag(name):
            m = re.search(rf"\b{name} = (\d);", out)
            return None if not m else m.group(1) == "1"

        err = re.search(r'uploadingError = "(.*?)";', out)
        reason = re.search(r"NSLocalizedFailureReason=([^,}]+)", out)
        return {"known": flag("isUploaded") is not None, "uploaded": flag("isUploaded"),
                "uploading": flag("isUploading"), "shared": flag("isShared"),
                "error": (reason.group(1).strip() if reason else (err.group(1)[:200] if err else None))}
