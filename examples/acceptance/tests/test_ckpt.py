"""Local (CPU) proof of the checkpoint contract before any cloud run."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rcxacc import common as C  # noqa: E402


def _run(tmp, *args, resume=False):
    env = dict(os.environ, RCX_RUN_DIR=str(tmp), RCX_DEVICE="cpu")
    env.pop("RCX_RESUME", None)
    if resume:
        env["RCX_RESUME"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "train.py"), *args, "--device", "cpu"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


def test_interrupt_then_resume_matches_uninterrupted_reference(tmp_path):
    assert _run(tmp_path, "--mode", "reference").returncode == 0
    r = _run(tmp_path, "--mode", "interrupt")
    assert r.returncode == 0 and "interrupted at step 100" in r.stdout
    r = _run(tmp_path, "--mode", "resume")
    assert r.returncode == 0, r.stdout + r.stderr
    check = json.loads((tmp_path / "outputs" / "resume_check.json").read_text())
    assert check["pass"] and check["did_not_restart"] and check["resumed_at"] == 100
    assert check["param_digest_equal"], check
    assert "restored model, optimizer, scheduler" in r.stdout and "batch_generator" in r.stdout


def test_resume_without_checkpoint_refuses_to_restart(tmp_path):
    r = _run(tmp_path, "--mode", "resume")
    assert r.returncode == 3 and "refusing to restart" in r.stdout


def test_corrupt_newest_checkpoint_falls_back_to_previous(tmp_path):
    d = tmp_path / "ck"
    d.mkdir()
    for step in (50, 100):
        C.save_checkpoint(d, step, {"step": step, "w": torch.ones(3) * step})
    newest = d / "ckpt-0000100.pt"
    newest.write_bytes(newest.read_bytes()[:20])  # truncated mid-write / corrupted on storage
    state, path, skipped = C.load_latest(d)
    assert state["step"] == 50 and path.name == "ckpt-0000050.pt"
    assert skipped and "ckpt-0000100.pt" in skipped[0]


def test_retention_keeps_newest_three(tmp_path):
    for step in (1, 2, 3, 4, 5):
        C.save_checkpoint(tmp_path, step, {"step": step})
    assert sorted(p.name for p in tmp_path.glob("ckpt-*.pt")) == [f"ckpt-{s:07d}.pt" for s in (3, 4, 5)]
