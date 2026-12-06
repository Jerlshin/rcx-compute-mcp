# rcx acceptance workload

A tiny research-style repository used to prove that research-compute works end to end:

- `sysinfo.py`: environment inspection (GPU/VRAM/CUDA/CPU/RAM/temp disk/Drive quota) and a CUDA
  numerical sanity check.
- `train.py`: a deterministic, resumable CNN trainer on synthetic data. Its checkpoints hold the model,
  optimizer, scheduler, step, RNG states (python/numpy/torch/cuda/batch sampler), config and
  provenance. Writes are atomic with sha256 sidecars, and the newest 3 are kept. Modes: reference,
  interrupt, resume, train.
- `bench.py`: matmul, CNN training, transformer training and mixed precision on PyTorch
  CPU/MPS/CUDA and Apple MLX.
- `acceptance.sh`: the single command of the cloud acceptance job. With `RCX_RESUME=1` it is the
  recovery job.

Local check (no compute units): `uv run --with pytest pytest -q tests`
