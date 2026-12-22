"""The contract every host operating system implements, plus the parts that are the same everywhere."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import IO, Any, Iterator, Sequence


class PlatformUnsupported(RuntimeError):
    """This host cannot provide the requested service; callers report it, they never substitute a weaker one."""


class Host:
    name = "unknown"               # macos | windows | linux
    label = "this host"            # used in messages
    credential_store = "OS credential store"
    periodic_task = "periodic task"
    local_devices: tuple[str, ...] = ("cpu",)

    # ---------------------------------------------------------------- identity ----
    def real_home(self) -> Path:
        """Home directory from the OS account record, never from $HOME (agents override it)."""
        raise NotImplementedError

    def pin_home(self, env: dict[str, str] | os._Environ, home: Path) -> None:
        """Make `home` the home directory for this environment (what Python's and the CLI's expanduser read)."""
        env["HOME"] = str(home)

    # ---------------------------------------------------------- virtual environment ----
    def venv_python(self, venv: Path) -> Path:
        return venv / "bin" / "python"

    def venv_script(self, venv: Path, name: str) -> Path:
        return venv / "bin" / name

    def venv_site_packages(self, venv: Path) -> list[Path]:
        return sorted(venv.glob("lib/python3*/site-packages"))

    def launcher(self, root: Path, name: str) -> Path:
        """The user-facing command file for `name` (rcx or colab)."""
        return root / "bin" / name

    def self_command(self, root: Path, venv: Path, name: str = "rcx") -> list[str]:
        """argv that starts rcx (or the guarded colab) without going through a shell."""
        return [str(self.launcher(root, name))]

    # ------------------------------------------------------------------- files ----
    def restrict(self, path: Path | str) -> None:
        """Owner-only access for an existing file or directory."""
        raise NotImplementedError

    def is_private(self, path: Path | str) -> bool:
        raise NotImplementedError

    def set_mode(self, path: Path | str, mode: int) -> None:
        """Apply a POSIX mode where it means something; on other hosts an owner-only mode maps to `restrict`."""
        os.chmod(path, mode)

    def read_bytes(self, path: Path) -> bytes:
        """Read a small file without ever standing in the way of a writer that replaces it."""
        return Path(path).read_bytes()

    def replace(self, src: Path | str, dst: Path | str) -> None:
        os.replace(src, dst)

    def lock(self, f: IO[Any] | int, *, shared: bool = False, blocking: bool = True) -> bool:
        """Whole-file advisory lock on an open file; False only when non-blocking and somebody else holds it.
        Released by `unlock`, by closing the file, or by the OS when the process dies."""
        raise NotImplementedError

    def unlock(self, f: IO[Any] | int) -> None:
        raise NotImplementedError

    def local_name(self, rel: str) -> str:
        """The relative path this host stores a runtime/Drive path under (escaped where the OS forbids the name)."""
        return rel

    def long_path(self, path: Path) -> Path:
        """`path` in a form without a length limit, for file I/O inside this process."""
        return Path(path)

    def machine_id(self) -> str | None:
        """A stable identifier of this machine's OS installation; only ever used hashed."""
        return None

    def disk_free(self, path: Path) -> int:
        """Bytes this user can still write on the volume that holds `path` (which may not exist yet)."""
        p = Path(path).absolute()
        while not p.exists() and p != p.parent:
            p = p.parent
        return shutil.disk_usage(p).free

    def file_id(self, path: Path) -> str | None:
        """Google Drive item id of a file in a Drive for desktop mount, when the host exposes it."""
        return None

    # --------------------------------------------------------------- processes ----
    def pid_alive(self, pid: int | None) -> bool:
        raise NotImplementedError

    def process_started(self, pid: int | None) -> float | None:
        """Start time of a live process (epoch seconds): with the pid it identifies one process for good."""
        return None

    def ancestors(self, depth: int = 8) -> list[str]:
        """Executable names of the parent processes, nearest first; best effort."""
        return []

    def spawn_detached(self, argv: Sequence[str], *, env: dict[str, str], stdout: IO[Any]) -> int:
        """Start a background process that outlives the caller's terminal; returns its pid."""
        raise NotImplementedError

    def run_group(self, argv: Sequence[str], *, stdout: IO[Any], **kw: Any) -> "ProcessGroup":
        """Start a child whose whole process tree can be terminated together."""
        raise NotImplementedError

    def exec_replace(self, argv: Sequence[str], env: dict[str, str]) -> int:
        """Become `argv` (never returns on POSIX); on hosts without exec, run it and return its exit code."""
        os.execve(argv[0], list(argv), env)
        return 127                                      # pragma: no cover (execve does not return)

    @contextlib.contextmanager
    def keep_awake(self) -> Iterator[bool]:
        """Hold off idle sleep while the block runs (never the display, never a power-plan change)."""
        yield False

    # ------------------------------------------------------- local job commands ----
    def shell_argv(self, command: str, shell: str = "auto") -> list[str]:
        """argv that runs a user's command string on this host."""
        raise NotImplementedError

    def join(self, argv: Sequence[str]) -> str:
        """Quote argv for this host's job shell."""
        import shlex

        return shlex.join(argv)

    def split(self, text: str) -> list[str]:
        """Split a configured command line without damaging this host's paths."""
        import shlex

        return shlex.split(text)

    # ------------------------------------------------------------------ dialogs ----
    def gui_available(self) -> bool:
        return False

    def notify(self, title: str, message: str) -> None:
        return None

    def confirm(self, title: str, text: str, timeout_s: int) -> str:
        """Approval dialog: 'approve', 'deny', 'timeout', or 'unavailable' (never treated as approval)."""
        return "unavailable"

    # ------------------------------------------------------------- periodic task ----
    def task_install(self, argv: Sequence[str], *, interval_s: int, log: Path, env: dict[str, str]) -> str:
        raise PlatformUnsupported(f"no periodic-task backend for {self.name}; run `rcx reap` from your own scheduler")

    def task_uninstall(self) -> str:
        raise PlatformUnsupported(f"no periodic-task backend for {self.name}")

    def task_status(self) -> dict[str, Any]:
        return {"installed": False, "detail": f"no periodic-task backend for {self.name}"}

    # ------------------------------------------------------ Google Drive for desktop ----
    def drive_mounts(self, email: str) -> list[Path]:
        """Folders that may be `My Drive` of `email`. The caller must still verify whose Drive it is."""
        return []

    def drivefs_dir(self) -> Path | None:
        return None

    def drive_app_running(self) -> bool | None:
        """None when this host has no Drive for desktop."""
        return None

    def sync_state(self, path: Path) -> dict[str, Any]:
        """Provider upload state of an item in a Drive for desktop mount, when the host exposes it."""
        return {"known": False}

    # ------------------------------------------------------------------ hardware ----
    def total_ram(self) -> int | None:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            return None

    def nvidia_smi(self) -> str | None:
        return shutil.which("nvidia-smi")


class ProcessGroup:
    """A child process and everything it started."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc

    def wait(self, timeout: float | None = None) -> int:
        return self.proc.wait(timeout)

    def terminate(self, grace_s: float = 5.0) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None
