"""Start a console command from a windowless task: `pythonw -m rcx.platform.hidden --log FILE [--env K=V] -- CMD...`.

Task Scheduler runs this with pythonw.exe. The command gets one hidden console that its own children share, so the
periodic reaper never flashes a window, and its output goes to the log file."""

from __future__ import annotations

import os
import subprocess
import sys


def main(argv: list[str]) -> int:
    log, env = os.devnull, dict(os.environ)
    while argv and argv[0] != "--":
        flag, value, argv = argv[0], argv[1], argv[2:]
        if flag == "--log":
            log = value
        elif flag == "--env":
            k, _, v = value.partition("=")
            env[k] = v
        else:
            return 2
    if os.path.exists(log) and log != os.devnull and os.path.getsize(log) > 5 * 1024 * 1024:
        os.replace(log, log + ".1")
    with open(log, "ab") as f:
        return subprocess.run(argv[1:], env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
