"""What macOS and Linux hosts share."""

from __future__ import annotations

import fcntl
import os
import pwd
import stat
import subprocess
from pathlib import Path

from rcx.platform.base import Host, ProcessGroup


class PosixGroup(ProcessGroup):
    """The child stays in rcx's own process group, so Ctrl-C in the terminal reaches the whole job."""

    def terminate(self, grace_s: float = 5.0) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(5.0)


class PosixHost(Host):
    def real_home(self) -> Path:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)

    def restrict(self, path):
        os.chmod(path, 0o700 if os.path.isdir(path) else 0o600)

    def is_private(self, path):
        return stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0

    def lock(self, f, *, shared=False, blocking=True):
        op = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(f, op if blocking else op | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def unlock(self, f):
        fcntl.flock(f, fcntl.LOCK_UN)

    def pid_alive(self, pid):
        if not pid:
            return False
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def process_started(self, pid):
        if not self.pid_alive(pid):
            return None
        import time

        try:
            out = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True, timeout=5,
                                 env=dict(os.environ, LC_ALL="C")).stdout.strip()
            return time.mktime(time.strptime(out, "%a %b %d %H:%M:%S %Y")) if out else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    def ancestors(self, depth=8):
        chain, pid = [], os.getppid()
        for _ in range(depth):
            try:
                out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)], capture_output=True, text=True,
                                     timeout=2).stdout.strip()
            except Exception:
                break
            if not out:
                break
            ppid, _, comm = out.partition(" ")
            chain.append(os.path.basename(comm.strip()))
            if not ppid.strip().isdigit() or int(ppid) <= 1:
                break
            pid = int(ppid)
        return chain

    def spawn_detached(self, argv, *, env, stdout):
        p = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        return p.pid

    def run_group(self, argv, *, stdout, **kw):
        return PosixGroup(subprocess.Popen(list(argv), stdout=stdout, stderr=subprocess.STDOUT, **kw))

    def shell_argv(self, command, shell="auto"):
        if shell not in ("auto", "bash"):
            raise ValueError(f"local shell {shell!r} is not available on {self.name} (use auto or bash)")
        return ["/bin/bash", "-lc", command]
