"""Device selection, determinism, provenance and crash-safe checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def device(pref: str = "auto") -> torch.device:
    pref = (pref or "auto").lower()
    if pref == "auto":
        pref = os.environ.get("RCX_DEVICE", "auto")
    if pref in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref in ("mps", "auto") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dirs() -> dict[str, Path]:
    """RCX contract directories; fall back to ./runs/local when run by hand."""
    base = Path(os.environ.get("RCX_RUN_DIR", "runs/local"))
    out = {k: Path(os.environ.get(f"RCX_{k.upper()}_DIR", base / v)) for k, v in
           (("output", "outputs"), ("ckpt", "checkpoints"), ("metrics", "metrics"), ("log", "logs"))}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out


def provenance() -> dict:
    prov = {"job_id": os.environ.get("RCX_JOB_ID"), "run_id": os.environ.get("RCX_RUN_ID"),
            "accelerator": os.environ.get("RCX_ACCELERATOR"), "resume_from": os.environ.get("RCX_RESUME_FROM"),
            "torch": torch.__version__, "cuda": torch.version.cuda, "time": time.time()}
    man = os.environ.get("RCX_MANIFEST")
    if man and Path(man).exists():
        m = json.loads(Path(man).read_text())
        prov["snapshot"] = {"hash": m.get("hash"), "mode": m.get("mode"), **(m.get("provenance") or {})}
    else:
        try:
            prov["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                timeout=5).stdout.strip() or None
        except Exception:
            prov["git_commit"] = None
    return prov


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------ checkpoints ----

def save_checkpoint(ckpt_dir: Path, step: int, state: dict, keep: int = 3) -> Path:
    """Atomic write (tmp + fsync + rename) with a sha256 sidecar; keeps the newest `keep`."""
    final = ckpt_dir / f"ckpt-{step:07d}.pt"
    tmp = final.with_suffix(".pt.tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    final.with_suffix(".pt.sha256").write_text(sha256_file(final) + "\n")
    for old in sorted(ckpt_dir.glob("ckpt-*.pt"))[:-keep]:
        old.unlink(missing_ok=True)
        old.with_suffix(".pt.sha256").unlink(missing_ok=True)
    return final


def load_latest(ckpt_dir: Path, map_location="cpu") -> tuple[dict | None, Path | None, list[str]]:
    """Newest checkpoint whose sha256 matches its sidecar; corrupt ones are skipped, not trusted."""
    skipped = []
    for p in sorted(ckpt_dir.glob("ckpt-*.pt"), reverse=True):
        side = p.with_suffix(".pt.sha256")
        if not side.exists() or side.read_text().strip() != sha256_file(p):
            skipped.append(f"{p.name}: checksum missing/mismatch")
            continue
        try:
            # Our own checkpoints contain RNG states (numpy tuples), so weights_only=False is required.
            return torch.load(p, map_location=map_location, weights_only=False), p, skipped
        except Exception as e:  # truncated/corrupt despite matching sidecar
            skipped.append(f"{p.name}: {e}")
    return None, None, skipped
