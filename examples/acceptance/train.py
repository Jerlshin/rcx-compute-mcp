"""Deterministic, resumable training job used by the rcx acceptance tests.

Modes
  reference   train --steps steps without interruption; save the loss trajectory and final
              parameter digest (also into the checkpoint dir, so it travels with the checkpoints)
  interrupt   train until --stop-at, write a complete training-state checkpoint, exit 0
              (the runtime is then released: this simulates losing the machine)
  resume      require a checkpoint, restore model/optimizer/scheduler/step/RNG/config, finish the
              remaining steps and compare against the reference trajectory; exit 1 on mismatch
  train       ordinary training with periodic checkpoints; resumes automatically if RCX_RESUME=1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rcxacc import common as C


class GlobalAvg(nn.Module):
    def forward(self, x):  # deterministic on CUDA (AdaptiveAvgPool2d's CUDA backward is not)
        return x.mean(dim=(2, 3))


def build(cfg: dict, dev: torch.device):
    torch.manual_seed(cfg["seed"])
    # Only ops with deterministic CUDA backward passes, so a resumed run can match bit for bit.
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        GlobalAvg(), nn.Linear(32, 10)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"])
    return model, opt, sched


def dataset(cfg: dict, data_dir: str | None):
    """Synthetic, seeded dataset; or a staged registered dataset (data.npz) if --data-dir is given."""
    if data_dir:
        f = Path(data_dir) / "data.npz"
        d = np.load(f)
        X, y = torch.from_numpy(d["X"]), torch.from_numpy(d["y"]).long()
        return X, y, {"source": str(f), "sha256": C.sha256_file(f)}
    g = torch.Generator().manual_seed(1234)
    X = torch.randn(cfg["n"], 3, 32, 32, generator=g)
    w = torch.randn(3 * 32 * 32, 10, generator=g)
    y = (X.flatten(1) @ w).argmax(1)
    digest = C.tensor_digest([X, y.float()])
    return X, y, {"source": "synthetic(seed=1234)", "sha256": digest}


def rng_state(gen: torch.Generator, dev: torch.device) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
            "batch_generator": gen.get_state()}


def set_rng_state(s: dict, gen: torch.Generator, dev: torch.device) -> list[str]:
    restored = ["python", "numpy", "torch", "batch_generator"]
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    gen.set_state(s["batch_generator"])
    if dev.type == "cuda" and s.get("cuda") is not None:
        torch.cuda.set_rng_state_all(s["cuda"])
        restored.append("cuda")
    return restored


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reference", "interrupt", "resume", "train"], default="train")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--stop-at", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default=None, help="directory with data.npz (e.g. $RCX_DATA_DIR/<name>)")
    a = ap.parse_args()

    d = C.dirs()
    cfg = {k: getattr(a, k) for k in ("steps", "stop_at", "ckpt_every", "seed", "lr", "batch", "n")}
    C.deterministic(a.seed)
    dev = C.device(a.device)
    X, y, data_prov = dataset(cfg, a.data_dir)
    model, opt, sched = build(cfg, dev)
    gen = torch.Generator().manual_seed(a.seed)
    loss_fn = nn.CrossEntropyLoss()
    start, trajectory, resumed_from = 0, [], None
    mode = a.mode
    if mode == "train" and os.environ.get("RCX_RESUME") == "1":
        mode = "resume_train"

    if mode in ("resume", "resume_train"):
        state, path, skipped = C.load_latest(d["ckpt"])
        for s in skipped:
            print(f"[ckpt] skipped {s}", flush=True)
        if state is None:
            print("[ckpt] RESUME REQUESTED BUT NO VALID CHECKPOINT - refusing to restart from step 0", flush=True)
            return 3
        if state["config"]["seed"] != cfg["seed"] or state["config"]["steps"] != cfg["steps"]:
            print(f"[ckpt] config mismatch: checkpoint {state['config']} vs now {cfg}", flush=True)
            return 4
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        restored = set_rng_state(state["rng"], gen, dev)
        start, trajectory = state["step"], list(state["trajectory"])
        resumed_from = {"checkpoint": path.name, "step": start, "restored_rng": restored,
                        "checkpoint_provenance": state["provenance"], "checkpoint_data": state["data"]}
        print(f"[ckpt] resumed from {path.name} at step {start}; restored model, optimizer, scheduler "
              f"(lr={sched.get_last_lr()[0]:.6g}), RNG {restored}", flush=True)

    end = a.stop_at if mode == "interrupt" else a.steps
    metrics = open(d["metrics"] / "metrics.jsonl", "a")
    t0 = time.time()
    model.train()
    for step in range(start, end):
        idx = torch.randperm(len(X), generator=gen)[:a.batch]
        xb, yb = X[idx].to(dev), y[idx].to(dev)
        loss = loss_fn(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        trajectory.append(lv)
        metrics.write(json.dumps({"step": step + 1, "loss": lv, "lr": sched.get_last_lr()[0], "mode": mode}) + "\n")
        if (step + 1) % 25 == 0:
            print(f"step {step + 1}/{a.steps} loss {lv:.5f} lr {sched.get_last_lr()[0]:.6g}", flush=True)
        if mode in ("train", "resume_train") and (step + 1) % a.ckpt_every == 0:
            C.save_checkpoint(d["ckpt"], step + 1, {
                "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "step": step + 1, "rng": rng_state(gen, dev), "config": cfg, "trajectory": trajectory,
                "provenance": C.provenance(), "data": data_prov})
    metrics.close()
    elapsed = time.time() - t0
    digest = C.tensor_digest(model.parameters())
    summary = {"mode": mode, "device": str(dev), "steps_done": end - start, "final_step": end,
               "final_loss": trajectory[-1] if trajectory else None, "param_digest": digest,
               "seconds": round(elapsed, 3), "config": cfg, "data": data_prov, "provenance": C.provenance(),
               "resumed_from": resumed_from}

    if mode == "reference":
        ref = {"trajectory": trajectory, "param_digest": digest, "config": cfg, "device": str(dev),
               "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None}
        (d["output"] / "reference.json").write_text(json.dumps(ref))
        (d["ckpt"] / "reference.json").write_text(json.dumps(ref))  # travels with checkpoints to Drive
    if mode == "interrupt":
        p = C.save_checkpoint(d["ckpt"], end, {
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "step": end, "rng": rng_state(gen, dev), "config": cfg, "trajectory": trajectory,
            "provenance": C.provenance(), "data": data_prov})
        summary["checkpoint"] = {"file": p.name, "sha256": C.sha256_file(p), "bytes": p.stat().st_size}
        print(f"[ckpt] interrupted at step {end}: wrote {p.name} ({p.stat().st_size} bytes)", flush=True)
    if mode == "resume":
        ref_path = d["ckpt"] / "reference.json"
        if not ref_path.exists():
            print("[check] reference.json missing from restored checkpoints", flush=True)
            return 5
        ref = json.loads(ref_path.read_text())
        rt, ct = ref["trajectory"], trajectory
        n = min(len(rt), len(ct))
        diffs = [abs(x - z) for x, z in zip(rt[:n], ct[:n])]
        check = {"reference_gpu": ref.get("gpu"), "this_gpu": torch.cuda.get_device_name(0) if dev.type == "cuda"
                 else None, "compared_steps": n, "resumed_at": start,
                 "max_abs_loss_diff_after_resume": max(diffs[start:]) if n > start else None,
                 "max_abs_loss_diff_before_resume": max(diffs[:start]) if start else None,
                 "param_digest_equal": ref["param_digest"] == digest, "did_not_restart": start > 0}
        tol = 1e-4
        check["pass"] = bool(check["did_not_restart"] and n == len(rt) and
                             (check["param_digest_equal"] or (check["max_abs_loss_diff_after_resume"] or 0) <= tol))
        summary["resume_check"] = check
        (d["output"] / "resume_check.json").write_text(json.dumps(check, indent=1))
        print(f"[check] {json.dumps(check)}", flush=True)
    (d["output"] / f"summary-{mode}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"[done] {mode}: steps {start}->{end} final loss {summary['final_loss']:.5f} digest {digest[:16]} "
          f"in {elapsed:.2f}s on {dev}", flush=True)
    return 0 if (mode != "resume" or summary["resume_check"]["pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
