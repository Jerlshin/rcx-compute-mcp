"""Inspect the execution environment (runtime or laptop) and verify CUDA/PyTorch end to end."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from rcxacc import common as C


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main() -> int:
    t_import = time.time()
    import torch

    info: dict = {"host": socket.gethostname(), "platform": platform.platform(), "python": sys.version.split()[0],
                  "torch": torch.__version__, "torch_import_s": round(time.time() - t_import, 3),
                  "cpu_count": os.cpu_count(), "machine": platform.machine()}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo.read_text())
        info["cpu_model"] = m.group(1).strip() if m else None
        mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())
        info["ram_gb"] = round(int(mem.group(1)) / 1e6, 2) if mem else None
    else:
        info["cpu_model"] = sh(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["ram_gb"] = round(int(sh(["sysctl", "-n", "hw.memsize"]) or 0) / 1e9, 2)
    root = "/content" if Path("/content").exists() else str(Path.home())
    du = shutil.disk_usage(root)
    info["temp_disk"] = {"path": root, "total_gb": round(du.total / 1e9, 1), "free_gb": round(du.free / 1e9, 1)}

    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        q = shutil.disk_usage(drive)
        info["drive"] = {"mounted": True, "quota_total_bytes": q.total, "used_bytes": q.used, "free_bytes": q.free,
                         "visible_research_roots": sorted(p.name for p in drive.iterdir()
                                                          if p.name.startswith("ResearchCompute"))}
    else:
        info["drive"] = {"mounted": False}

    cuda = {"available": torch.cuda.is_available()}
    if cuda["available"]:
        t0 = time.time()
        x = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()
        cuda["first_op_s"] = round(time.time() - t0, 3)
        p = torch.cuda.get_device_properties(0)
        cuda.update({"device": p.name, "vram_gb": round(p.total_memory / 1e9, 2),
                     "capability": f"{p.major}.{p.minor}", "multiprocessors": p.multi_processor_count,
                     "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                     "bf16_supported": torch.cuda.is_bf16_supported(),
                     "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,"
                                       "power.limit,clocks.max.sm", "--format=csv,noheader"])})
        # numerical sanity: GPU matmul equals CPU matmul within fp32 tolerance
        a, b = torch.randn(512, 512, dtype=torch.float64), torch.randn(512, 512, dtype=torch.float64)
        ref = a @ b
        got = (a.float().cuda() @ b.float().cuda()).double().cpu()
        cuda["matmul_rel_err_fp32_vs_fp64"] = float((got - ref).norm() / ref.norm())
        cuda["matmul_ok"] = cuda["matmul_rel_err_fp32_vs_fp64"] < 1e-5
        del x
    info["cuda"] = cuda
    info["mps"] = {"available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    info["rcx_env"] = {k: v for k, v in os.environ.items() if k.startswith("RCX_") and "SECRET" not in k}

    out = C.dirs()["output"] / "sysinfo.json"
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("host", "torch", "cpu_count", "cpu_model", "ram_gb", "temp_disk",
                                           "drive", "cuda")}, indent=1), flush=True)
    if cuda["available"] and not cuda.get("matmul_ok"):
        print("CUDA numerical sanity check FAILED", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
