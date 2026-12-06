"""Small, reproducible local-vs-cloud benchmark (PyTorch CPU/MPS/CUDA and Apple MLX).

Not a general performance claim: tiny synthetic workloads, fixed shapes, short timing windows.
Every record states backend, device, dtype/precision mode and how memory was measured.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time

import numpy as np

RESULTS: list[dict] = []


def record(**kw):
    RESULTS.append(kw)
    keys = ("backend", "device", "test", "dtype", "size", "value", "unit", "peak_mem_mb", "rel_err", "note")
    print("  " + " | ".join(f"{k}={kw[k]}" for k in keys if kw.get(k) is not None), flush=True)


# ================================================================ torch ====

def torch_suite(dev_name: str, per_test_s: float, sizes: list[int]):
    import torch
    import torch.nn as nn

    dev = torch.device(dev_name)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    def mem_reset():
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    peak_mps = [0]

    def mem_sample():
        if dev.type == "mps":
            peak_mps[0] = max(peak_mps[0], torch.mps.driver_allocated_memory())

    def mem_peak_mb():
        if dev.type == "cuda":
            return round(torch.cuda.max_memory_allocated() / 2**20, 1), "torch.cuda.max_memory_allocated"
        if dev.type == "mps":
            return round(peak_mps[0] / 2**20, 1), "max torch.mps.driver_allocated_memory (sampled)"
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss / 2**20 if platform.system() == "Darwin" else rss / 1024
        return round(rss, 1), "process peak RSS (whole process, monotonic)"

    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    # ---- matmul throughput + precision vs fp64
    a64, b64 = torch.randn(1024, 1024, dtype=torch.float64), torch.randn(1024, 1024, dtype=torch.float64)
    ref = a64 @ b64
    for dn, dt in dtypes.items():
        if dev.type == "cpu" and dn == "fp16":
            continue
        try:
            got = (a64.to(dt).to(dev) @ b64.to(dt).to(dev)).cpu().double()  # MPS has no float64
            rel = float((got - ref).norm() / ref.norm())
        except Exception as e:
            record(backend="torch", device=dev_name, test="matmul", dtype=dn, note=f"unsupported: {e}"[:120])
            continue
        for n in sizes:
            if dev.type == "cpu" and dn != "fp32" and n > 1024:
                continue
            a, b = torch.randn(n, n, device=dev, dtype=dt), torch.randn(n, n, device=dev, dtype=dt)
            for _ in range(3):
                a @ b
            sync()
            it, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < min(per_test_s / 3, 2.0):
                a @ b
                it += 1
                if it % 5 == 0:
                    sync()
            sync()
            dt_s = (time.perf_counter() - t0) / it
            record(backend="torch", device=dev_name, test="matmul", dtype=dn, size=n,
                   value=round(2 * n ** 3 / dt_s / 1e12, 3), unit="TFLOP/s", rel_err=f"{rel:.2e}",
                   note="tf32 off" if dev.type == "cuda" else None)

    # ---- training loops
    def cnn():
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 4 * 4, 10))

    class TinyLM(nn.Module):
        def __init__(self, vocab=1024, d=256, heads=4, layers=4, seq=128):
            super().__init__()
            self.emb, self.pos = nn.Embedding(vocab, d), nn.Parameter(torch.zeros(seq, d))
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.enc, self.head = nn.TransformerEncoder(layer, layers), nn.Linear(d, vocab)
            self.mask = nn.Transformer.generate_square_subsequent_mask(seq)

        def forward(self, x):
            h = self.emb(x) + self.pos
            return self.head(self.enc(h, mask=self.mask.to(x.device), is_causal=True))

    def train_bench(name, make, batch, unit, per_item):
        for mode in ("fp32", "amp"):
            torch.manual_seed(0)
            model = make().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            amp_dtype = {"cuda": torch.float16, "mps": torch.float16, "cpu": torch.bfloat16}[dev.type]
            scaler = torch.amp.GradScaler("cuda") if (mode == "amp" and dev.type == "cuda") else None
            if name == "cnn":
                x, y = torch.randn(batch, 3, 32, 32, device=dev), torch.randint(0, 10, (batch,), device=dev)
            else:
                x = torch.randint(0, 1024, (batch, 128), device=dev)
                y = torch.roll(x, -1, 1)
            mem_reset()

            def step():
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=(mode == "amp")):
                    out = model(x)
                    loss = nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]).float(), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                return loss

            try:
                for _ in range(3):
                    step()
                sync()
                it, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < per_test_s / 2 and it < 400:
                    loss = step()
                    it += 1
                    mem_sample()
                sync()
                el = time.perf_counter() - t0
            except Exception as e:
                record(backend="torch", device=dev_name, test=f"{name}-train", dtype=mode,
                       note=f"unsupported: {e}"[:120])
                continue
            mb, how = mem_peak_mb()
            record(backend="torch", device=dev_name, test=f"{name}-train", dtype=mode, size=f"batch{batch}",
                   value=round(it * per_item / el, 1), unit=unit, peak_mem_mb=mb,
                   note=f"{it} steps, final loss {loss.item():.3f}; mem={how}; amp={amp_dtype if mode == 'amp' else '-'}")

    train_bench("cnn", cnn, 128, "images/s", 128)
    train_bench("transformer", TinyLM, 32, "tokens/s", 32 * 128)


# ================================================================== mlx ====

def mlx_suite(per_test_s: float, sizes: list[int]):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    def peak_reset():
        (getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory)()

    def peak_mb():
        return round((getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory)() / 2**20, 1)

    a64 = np.random.default_rng(0).standard_normal((1024, 1024))
    b64 = np.random.default_rng(1).standard_normal((1024, 1024))
    ref = a64 @ b64
    for dn, dt in {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}.items():
        got = mx.matmul(mx.array(a64.astype(np.float32)).astype(dt), mx.array(b64.astype(np.float32)).astype(dt))
        rel = float(np.linalg.norm(np.array(got.astype(mx.float32)) - ref) / np.linalg.norm(ref))
        for n in sizes:
            a, b = mx.random.normal((n, n)).astype(dt), mx.random.normal((n, n)).astype(dt)
            for _ in range(3):
                mx.eval(a @ b)
            it, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < min(per_test_s / 3, 2.0):
                mx.eval(a @ b)
                it += 1
            dt_s = (time.perf_counter() - t0) / it
            record(backend="mlx", device="gpu(metal)", test="matmul", dtype=dn, size=n,
                   value=round(2 * n ** 3 / dt_s / 1e12, 3), unit="TFLOP/s", rel_err=f"{rel:.2e}")

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = [nn.Conv2d(3, 32, 3, padding=1), nn.Conv2d(32, 64, 3, stride=2, padding=1),
                      nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.Conv2d(128, 128, 3, stride=2, padding=1)]
            self.bn = [nn.BatchNorm(32), nn.BatchNorm(64), nn.BatchNorm(128), nn.BatchNorm(128)]
            self.fc = nn.Linear(128 * 4 * 4, 10)

        def __call__(self, x):
            for c, b in zip(self.c, self.bn):
                x = nn.relu(b(c(x)))
            return self.fc(x.reshape(x.shape[0], -1))

    class TinyLM(nn.Module):
        def __init__(self, vocab=1024, d=256, heads=4, layers=4, seq=128):
            super().__init__()
            self.emb, self.pos = nn.Embedding(vocab, d), mx.zeros((seq, d))
            self.enc = nn.TransformerEncoder(layers, d, heads, 4 * d, norm_first=True)
            self.head = nn.Linear(d, vocab)
            self.mask = nn.MultiHeadAttention.create_additive_causal_mask(seq)

        def __call__(self, x):
            return self.head(self.enc(self.emb(x) + self.pos, self.mask.astype(self.head.weight.dtype)))

    def train_bench(name, make, batch, unit, per_item):
        for mode, dt in (("fp32", mx.float32), ("bf16-pure", mx.bfloat16)):
            mx.random.seed(0)
            model = make()
            if dt != mx.float32:
                model.set_dtype(dt)
            opt = optim.AdamW(1e-3)
            if name == "cnn":
                x = mx.random.normal((batch, 32, 32, 3)).astype(dt)  # MLX convs are NHWC
                y = mx.random.randint(0, 10, (batch,))
            else:
                x = mx.random.randint(0, 1024, (batch, 128))
                y = mx.concatenate([x[:, 1:], x[:, :1]], axis=1)

            def loss_fn(m, x, y):
                out = m(x).astype(mx.float32)
                return nn.losses.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1)).mean()

            vg = nn.value_and_grad(model, loss_fn)

            def step():
                loss, g = vg(model, x, y)
                opt.update(model, g)
                mx.eval(model.parameters(), opt.state, loss)
                return loss

            try:
                for _ in range(3):
                    step()
                peak_reset()
                it, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < per_test_s / 2 and it < 400:
                    loss = step()
                    it += 1
                el = time.perf_counter() - t0
            except Exception as e:
                record(backend="mlx", device="gpu(metal)", test=f"{name}-train", dtype=mode,
                       note=f"unsupported: {e}"[:120])
                continue
            record(backend="mlx", device="gpu(metal)", test=f"{name}-train", dtype=mode, size=f"batch{batch}",
                   value=round(it * per_item / el, 1), unit=unit, peak_mem_mb=peak_mb(),
                   note=f"{it} steps, final loss {float(loss):.3f}; mem=mlx peak; bf16 = whole model in bf16, "
                        "not autocast")

    train_bench("cnn", CNN, 128, "images/s", 128)
    train_bench("transformer", TinyLM, 32, "tokens/s", 32 * 128)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="auto", help="comma list of cpu,mps,cuda,mlx or 'auto'")
    ap.add_argument("--per-test-s", type=float, default=6.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    devs = a.devices.split(",")
    if devs == ["auto"]:
        import torch

        devs = ["cuda"] if torch.cuda.is_available() else ["cpu"] + \
            (["mps"] if torch.backends.mps.is_available() else [])
        try:
            import mlx.core  # noqa: F401

            devs.append("mlx")
        except ImportError:
            pass
    t0 = time.time()
    for d in devs:
        print(f"== {d}", flush=True)
        if d == "mlx":
            mlx_suite(a.per_test_s, [1024, 2048, 4096])
        else:
            torch_suite(d, a.per_test_s, [1024, 2048] if d == "cpu" else [1024, 2048, 4096])
    import torch

    meta = {"devices": devs, "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import mlx.core as mx

        meta["mlx"] = getattr(mx, "__version__", "?")
    except ImportError:
        pass
    from rcxacc import common as C

    out = a.out or str(C.dirs()["output"] / f"bench-{'-'.join(devs)}.json")
    with open(out, "w") as f:
        json.dump({"meta": meta, "results": RESULTS}, f, indent=1)
    print(f"wrote {out} ({len(RESULTS)} records, {meta['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
