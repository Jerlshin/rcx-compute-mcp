"""Intelligent compute routing: local CPU / MPS / MLX vs Colab GPU/TPU.

Transparent rules, not magic: every decision carries its reasons. Inputs come
from explicit flags first, then from a cheap static scan of the repository
(imports and dependency manifests), then from conservative defaults.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from rcx import budget, config

CUDA_ONLY = ("bitsandbytes", "unsloth", "flash_attn", "vllm", "deepspeed", "xformers", "apex",
             "triton", "auto_gptq", "awq", "liger_kernel", "cupy", "tensorrt", "nvidia.dali")
CUDA_HINTS = re.compile(r"""\.cuda\(\)|device\s*=\s*['"]cuda|torch\.cuda\.is_available\(\)\s*,?\s*['"]?cuda""")
LOCAL_KINDS = {"test", "debug", "smoke", "lint", "format", "docs"}
DEFAULT_HOURS = {"test": 0.1, "debug": 0.25, "smoke": 0.1, "eval": 0.75, "inference": 1.0,
                 "train": 2.0, "finetune": 3.0, "sweep": 3.0, "hpo": 3.0}
GPU_ORDER_FALLBACK = ["T4", "L4", "A100", "G4", "H100"]


@dataclass
class Workload:
    command: str
    repo: str | None = None
    kind: str = "train"                  # test|debug|smoke|eval|inference|train|finetune|sweep|hpo
    target: str = "auto"                 # auto|local|cpu|mps|mlx|colab
    accelerator: str = "auto"            # auto|T4|L4|A100|G4|H100|V5E1|V6E1|CPU
    hours: float | None = None
    vram_gb: float | None = None
    ram_gb: float | None = None
    params_b: float | None = None        # model size, billions of parameters
    method: str | None = None            # full|lora|qlora|inference
    precision: str = "bf16"              # fp32|bf16|fp16|int8|int4
    needs_cuda: bool | None = None
    data_gb: float = 0.0
    ineligible: tuple[str, ...] = ()     # provider-reported ineligible accelerators for the account
    high_mem: bool = False


@dataclass
class Decision:
    target: str                          # cpu|mps|mlx|colab
    accelerator: str                     # CPU|MPS|MLX|T4|...
    high_mem: bool = False
    hours: float = 1.0
    vram_est_gb: float | None = None
    reasons: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    scan: dict = field(default_factory=dict)


def scan_repo(repo: str | None, command: str, limit: int = 3000) -> dict:
    """Static scan: which CUDA-only / MLX / framework imports exist?"""
    found = {"cuda_only": set(), "cuda_hints": 0, "mlx": False, "jax": False, "tensorflow": False,
             "torch": False}
    if not repo:
        return {k: (sorted(v) if isinstance(v, set) else v) for k, v in found.items()}
    root = Path(repo)
    texts = []
    # Declared dependencies only: lockfiles list transitive, all-platform deps (torch pulls in
    # triton on Linux), which would make every PyTorch project look CUDA-only.
    for name in ("pyproject.toml", "requirements.txt", "environment.yml", "setup.py"):
        p = root / name
        if p.exists() and p.stat().st_size < 5_000_000:
            texts.append(p.read_text(errors="ignore"))
    n = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if not d.startswith(".") and d not in ("venv", "node_modules", "__pycache__",
                                                                          "site-packages", "build", "dist")]
        for fn in fns:
            if fn.endswith((".py", ".ipynb")):
                p = Path(dp) / fn
                try:
                    if p.stat().st_size < 1_000_000:
                        texts.append(p.read_text(errors="ignore"))
                except OSError:
                    continue
                n += 1
                if n >= limit:
                    break
        if n >= limit:
            break
    texts.append(command)
    blob = "\n".join(texts)
    for lib in CUDA_ONLY:
        if re.search(rf"(^|[\s\"'=<>~!,\[])(import\s+{lib}|from\s+{lib}|{lib.replace('_', '[-_]')}\b)", blob, re.M):
            found["cuda_only"].add(lib)
    found["cuda_hints"] = len(CUDA_HINTS.findall(blob))
    found["mlx"] = bool(re.search(r"^\s*(import|from)\s+mlx\b", blob, re.M))
    found["jax"] = bool(re.search(r"^\s*(import|from)\s+jax\b", blob, re.M))
    found["tensorflow"] = bool(re.search(r"^\s*(import|from)\s+tensorflow\b", blob, re.M))
    found["torch"] = bool(re.search(r"^\s*(import|from)\s+torch\b", blob, re.M))
    return {k: (sorted(v) if isinstance(v, set) else v) for k, v in found.items()}


def estimate_vram_gb(params_b: float | None, method: str | None, precision: str) -> tuple[float | None, str]:
    if not params_b:
        return None, "no model size given (--params-b); VRAM not estimated"
    bpp = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1, "int4": 0.5}.get(precision, 2)
    m = (method or "inference").lower()
    if m == "inference":
        gb = params_b * bpp * 1.2 + 1.0
        how = f"{params_b}B x {bpp} B/param x1.2 (+KV cache/overhead)"
    elif m == "qlora":
        gb = params_b * 0.55 * 1.25 + 2.5
        how = f"{params_b}B 4-bit base + LoRA states/activations"
    elif m == "lora":
        gb = params_b * bpp * 1.25 + 2.5
        how = f"{params_b}B {precision} base + LoRA states/activations"
    else:
        gb = params_b * 16 * 1.2
        how = f"{params_b}B full fine-tune (weights+grads+Adam ~16 B/param) x1.2"
    return round(gb, 1), how


def route(w: Workload) -> Decision:
    rcfg = config.load()["routing"]
    cat = config.accelerator_catalog()
    scan = scan_repo(w.repo, w.command) if w.repo else scan_repo(None, w.command)
    vram, how = estimate_vram_gb(w.params_b, w.method, w.precision)
    if w.vram_gb:
        vram, how = w.vram_gb, "given (--vram-gb)"
    hours = w.hours if w.hours is not None else DEFAULT_HOURS.get(w.kind, 1.0)
    needs_cuda = w.needs_cuda if w.needs_cuda is not None else bool(scan["cuda_only"])
    d = Decision(target="colab", accelerator="T4", hours=hours, vram_est_gb=vram, scan=scan)
    if vram is not None:
        d.reasons.append(f"VRAM estimate {vram:g} GB ({how})")
    if scan["cuda_only"]:
        d.reasons.append(f"CUDA-only libraries detected: {', '.join(scan['cuda_only'])}")

    # 1. explicit targets
    t = w.target.lower()
    if t in ("cpu", "mps", "mlx", "local"):
        if needs_cuda:
            d.reasons.append("WARNING: local target requested but the workload looks CUDA-dependent")
        d.target = "mlx" if (t == "mlx" or (t == "local" and scan["mlx"])) else ("cpu" if t == "cpu" else "mps")
        d.accelerator = d.target.upper()
        d.reasons.append(f"target '{w.target}' requested explicitly")
        return d
    explicit_acc = w.accelerator.upper() if w.accelerator and w.accelerator.lower() != "auto" else None

    # 2. stay local when that is clearly appropriate
    if t == "auto" and not explicit_acc:
        if w.kind in LOCAL_KINDS and not needs_cuda:
            d.target = "mlx" if scan["mlx"] else ("mps" if scan["torch"] else "cpu")
            d.accelerator = d.target.upper()
            d.reasons.append(f"kind '{w.kind}' stays local (tests, debugging and quick checks never "
                             "spend compute units)")
            return d
        if scan["mlx"] and not needs_cuda:
            d.target, d.accelerator = "mlx", "MLX"
            d.reasons.append("MLX code runs only on Apple Silicon")
            return d
        fits_local = vram is not None and vram <= float(rcfg["local_usable_gpu_gb"])
        short = hours <= float(rcfg["local_max_hours"])
        if not needs_cuda and short and (fits_local or vram is None) and w.kind not in ("train", "finetune",
                                                                                         "sweep", "hpo"):
            d.target = "mps" if scan["torch"] else "cpu"
            d.accelerator = d.target.upper()
            d.reasons.append(f"short ({hours:g} h <= {rcfg['local_max_hours']} h) and fits locally")
            return d
        if not needs_cuda and fits_local and short:
            d.target = "mps" if scan["torch"] else "cpu"
            d.accelerator = d.target.upper()
            d.reasons.append("fits in local unified memory and is short")
            return d

    # 3. cloud: choose accelerator
    d.target = "colab"
    d.high_mem = w.high_mem
    if explicit_acc:
        if explicit_acc not in cat and explicit_acc != "CPU":
            raise SystemExit(f"rcx: unknown accelerator {explicit_acc}; known: {', '.join(cat)} or CPU")
        d.accelerator = explicit_acc
        d.reasons.append(f"accelerator {explicit_acc} requested explicitly")
    else:
        prefer_tpu = (scan["jax"] or scan["tensorflow"]) and not scan["torch"] and not needs_cuda
        excluded = {a.upper() for a in w.ineligible}
        candidates = [a for a, v in cat.items() if v["kind"] == ("tpu" if prefer_tpu else "gpu")
                      and a not in excluded]
        if excluded:
            d.reasons.append(f"provider reports not eligible for this account: {', '.join(sorted(excluded))}")
        need = (vram or 12.0) * 1.15
        fitting = [a for a in candidates if cat[a]["mem_gb"] >= need]
        if not fitting:
            raise SystemExit(f"rcx: no Colab accelerator has {need:.0f} GB; reduce model size, use "
                             "QLoRA/LoRA, or shard. (Largest: G4 96 GB, H100 80 GB nominal)")
        fitting.sort(key=lambda a: budget.rate_for(a).cu_per_hour)
        d.accelerator = fitting[0]
        d.alternatives = fitting[1:4]
        d.reasons.append(f"cheapest accelerator with >= {need:.0f} GB "
                         f"({'TPU: JAX/TF workload' if prefer_tpu else 'GPU'}): {d.accelerator}"
                         + (" [VRAM unknown: assumed ~12 GB; pass --params-b/--vram-gb]" if vram is None else ""))
    if w.ram_gb and w.ram_gb > 50 and d.accelerator not in ("L4", "V5E1", "V6E1"):
        d.high_mem = True
        d.reasons.append(f"{w.ram_gb:g} GB system RAM requested -> high-memory shape")
    if w.data_gb > 50:
        d.reasons.append(f"{w.data_gb:g} GB dataset: stage it on Drive once (`rcx data add`) and copy to the "
                         "runtime SSD; avoid uploading from the laptop per job")
    return d
