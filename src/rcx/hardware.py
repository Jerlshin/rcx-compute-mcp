"""What this machine can compute on, and whether CUDA works in the Python a job will really use."""

from __future__ import annotations

import functools
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from rcx.platform import host

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@functools.lru_cache(maxsize=1)
def nvidia_gpus() -> tuple[dict[str, Any], ...]:
    """NVIDIA GPUs the installed driver reports (empty when there is none, or the driver is broken)."""
    exe = host.nvidia_smi()
    if not exe:
        return ()
    fields = "index,name,memory.total,memory.free,driver_version"
    try:
        r = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=20, creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return ()
    if r.returncode != 0:
        return ()
    out = []
    for line in r.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 5:
            continue
        out.append({"index": p[0], "name": p[1], "driver": p[4],
                    "memory_total_mb": int(p[2]) if p[2].isdigit() else None,
                    "memory_free_mb": int(p[3]) if p[3].isdigit() else None})
    return tuple(out)


def local_gpu() -> str | None:
    """The GPU target of this machine: mps on a Mac, cuda with a working NVIDIA driver, else None."""
    if host.name == "macos":
        return "mps"
    return "cuda" if "cuda" in host.local_devices and nvidia_gpus() else None


def local_devices() -> list[str]:
    return [d for d in host.local_devices if d != "cuda" or nvidia_gpus()]


def usable_gpu_gb(routing: dict) -> float:
    """GPU memory a local job may plan with. Unified memory is a user choice; VRAM is what the card has, minus what
    the desktop needs, unless [routing] local_cuda_gb sets a limit."""
    if local_gpu() != "cuda":
        return float(routing.get("local_usable_gpu_gb", 9))
    limit = float(routing.get("local_cuda_gb", 0) or 0)
    best = max((g["memory_total_mb"] or 0) for g in nvidia_gpus()) / 1024
    return limit if limit > 0 else max(0.0, round(best - 1.0, 1))


# ------------------------------------------------------------- local commands ----

def local_argv(run: dict, shell: str, env: dict[str, str]):
    """How a local run starts. macOS and Linux: `bash -lc`, as always. Windows: a command given as arguments starts
    directly (no shell re-reads it); one given as a string runs in cmd, or in the shell chosen with --local-shell."""
    argv = run.get("argv")
    try:
        if host.name != "windows" or not argv or shell != "auto":
            command = host.join(argv) if argv and host.name == "windows" and shell in ("auto", "cmd") else run["command"]
            return host.shell_argv(command, shell)
    except ValueError as e:
        raise SystemExit(f"rcx: {e}") from None
    exe = shutil.which(argv[0], path=env.get("PATH"))
    if not exe:
        raise SystemExit(f"rcx: '{argv[0]}' was not found on PATH. Activate the project's environment, or use its "
                         r"interpreter directly (e.g. .venv\Scripts\python.exe)")
    if _store_alias(exe):
        raise SystemExit(f"rcx: '{argv[0]}' is only the Microsoft Store placeholder ({exe}), not a Python. Activate the "
                         r"project's environment, or use its interpreter directly (e.g. .venv\Scripts\python.exe)")
    if exe.lower().endswith((".cmd", ".bat")):
        return host.shell_argv(host.join([exe, *argv[1:]]), "cmd")
    return [exe, *argv[1:]]


def _store_alias(exe: str) -> bool:
    """Windows ships `python.exe`/`python3.exe` entries that only open the Microsoft Store (exit code 9009)."""
    p = Path(exe)
    if "windowsapps" not in exe.lower() or not p.name.lower().startswith("python"):
        return False
    try:
        return subprocess.run([exe, "-c", "pass"], capture_output=True, timeout=30,
                              creationflags=_NO_WINDOW).returncode == 9009
    except (OSError, subprocess.TimeoutExpired):
        return False


_PYTHON = re.compile(r"^python(\d(\.\d+)?)?(w)?(\.exe)?$", re.I)
_PROBE = """
import json
r = {"ok": None, "detail": "no CUDA framework (PyTorch) in this Python; CUDA was not checked"}
try:
    import torch
    v = "PyTorch " + torch.__version__
    if torch.version.cuda is None:
        r = {"ok": False, "detail": v + " is a CPU-only build; install a CUDA build in this environment "
             "(https://pytorch.org/get-started/locally/)"}
    elif not torch.cuda.is_available():
        r = {"ok": False, "detail": v + " (CUDA " + torch.version.cuda + ") cannot use the GPU; check that the NVIDIA "
             "driver is recent enough for that CUDA version"}
    else:
        ok = float(torch.ones(64, device="cuda").sum()) == 64.0
        r = {"ok": ok, "detail": v + ", CUDA " + torch.version.cuda + " computes on " + torch.cuda.get_device_name(0)}
except ImportError:
    pass
except Exception as e:
    r = {"ok": False, "detail": "CUDA failed in this Python: " + type(e).__name__ + ": " + str(e)[:200]}
print("RCX_CUDA " + json.dumps(r))
"""


def _workload_python(run: dict, argv, env: dict[str, str]) -> list[str] | None:
    """The interpreter prefix of a job command (`python ...`, `path/python.exe ...`, `uv run ... python ...`)."""
    words = run.get("argv") or (argv if host.name == "windows" and isinstance(argv, list) else None)
    if not words:
        try:
            words = host.split(run["command"])
        except ValueError:
            return None
    if not words:
        return None
    if _PYTHON.match(re.split(r"[\\/]", words[0])[-1]):
        exe = shutil.which(words[0], path=env.get("PATH"))
        return [exe] if exe else None
    if re.split(r"[\\/]", words[0])[-1].lower() in ("uv", "uv.exe") and words[1:2] == ["run"]:
        exe = shutil.which(words[0], path=env.get("PATH"))
        return [exe, "run", "python"] if exe else None
    return None


def cuda_in_workload(run: dict, argv, cwd: Path, env: dict[str, str]) -> dict[str, Any]:
    """{'ok': True|False|None, 'detail'}: does CUDA compute in the job's own Python? None = could not be checked."""
    py = _workload_python(run, argv, env)
    if not py:
        return {"ok": None, "detail": "the command does not start with Python; CUDA was not checked"}
    try:
        r = subprocess.run([*py, "-c", _PROBE], cwd=cwd, env=env, capture_output=True, text=True, timeout=180,
                           creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": None, "detail": f"the CUDA check did not finish ({type(e).__name__})"}
    m = re.search(r"^RCX_CUDA (.*)$", r.stdout, re.M)
    if not m:
        return {"ok": None, "detail": f"the CUDA check could not run in this Python (exit {r.returncode})"}
    return json.loads(m.group(1))


def summary() -> dict[str, Any]:
    ram = host.total_ram()
    return {"os": host.name, "devices": local_devices(), "ram_gb": round(ram / 2**30, 1) if ram else None,
            "gpus": list(nvidia_gpus())}
