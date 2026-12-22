"""csl/lib/vexp2.csl on one PE against its twins, bit for bit, and against the exact functions; cycles.

    python3 framework/tools/sim.py micro vexp2 --node NODE --model models/inkling2_mini [--params N:1 -- --N 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F32, differ, exps_any                     # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.ref.pool_engine import sigmoid              # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--N", type=int, default=12)
a = p.parse_args()
dev, rng, bad = Device(Path(a.dir) / "out", "sim", 1), np.random.default_rng(3), 0
try:
    dev.launch("f_init")
    for n in range(8):
        x = rng.uniform(*((-140, 120), (-1, 1), (-100, 100), (-9, 9))[n // 2], a.N).astype(F32)
        dev.put("x", np.r_[0, 0, x].astype(F32), 0, 0, 1, 1)
        dev.launch("f_run", n % 2)
        y, tm = dev.get("y", 0, 0, 1, 1, a.N)[0, 0], dev.get("tm", 0, 0, 1, 1, 2, np.uint32)[0, 0].astype(int)
        e = (exps_any, sigmoid)[n % 2](x)
        t = np.exp2(np.maximum(x.astype(float), -126)) if n % 2 == 0 else 1 / (1 + np.exp(-np.maximum(x.astype(float), -80)))
        bad += differ(y, e)
        print(("exp2", "sigmoid")[n % 2], "differ", differ(y, e), "cycles", int(tm[1] - tm[0]), f"largest relative error {np.abs(y / t - 1).max():.1e}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
