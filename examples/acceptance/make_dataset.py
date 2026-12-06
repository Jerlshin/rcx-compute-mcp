"""Write a tiny deterministic dataset (data.npz, ~1.6 MB) for testing registered-dataset staging."""
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1234)
X = rng.standard_normal((1024, 3, 32, 32)).astype(np.float32)
y = (X.reshape(1024, -1) @ rng.standard_normal((3 * 32 * 32, 10))).argmax(1).astype(np.int64)
np.savez(out / "data.npz", X=X, y=y)
print(f"wrote {out / 'data.npz'}")
