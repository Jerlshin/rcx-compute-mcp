#!/usr/bin/env bash
# One rcx job = the whole cloud acceptance run. With RCX_RESUME=1 (set by `rcx resume`) it becomes the
# checkpoint-recovery run instead. Optional: RCX_ACC_DATASET=<registered dataset staged with --data>.
set -euo pipefail
cd "$(dirname "$0")"
DATA_ARGS=()
if [ -n "${RCX_ACC_DATASET:-}" ]; then
  f="${RCX_DATA_DIR:-/nonexistent}/${RCX_ACC_DATASET}/data.npz"
  [ -f "$f" ] || { echo "registered dataset not staged: $f" >&2; exit 6; }
  DATA_ARGS=(--data-dir "$(dirname "$f")")
fi
python sysinfo.py
if [ "${RCX_RESUME:-0}" = "1" ]; then
  python train.py --mode resume ${DATA_ARGS[@]+"${DATA_ARGS[@]}"}
else
  python train.py --mode reference ${DATA_ARGS[@]+"${DATA_ARGS[@]}"}
  python train.py --mode interrupt ${DATA_ARGS[@]+"${DATA_ARGS[@]}"}
  if [ "${RCX_ACC_BENCH:-1}" = "1" ]; then python bench.py --devices auto --per-test-s "${RCX_BENCH_S:-5}"; fi
fi
