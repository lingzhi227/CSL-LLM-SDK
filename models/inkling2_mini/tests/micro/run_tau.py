"""csl/tau.csl on one PE against its twin, bit for bit, and against the model's formula; cycles.

    python3 framework/tools/sim.py micro tau --node NODE --model models/inkling2_mini
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F32, U32, differ                           # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.ref.pool_engine import tau                  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); a = p.parse_args()
dev, rng, bad, N = Device(Path(a.dir) / "out", "sim", 1), np.random.default_rng(3), 0, 512
at = np.array([0, 1, 4095, 8190, 8191, 8192, 8193, 16382, 16383, 16384, 32767, 65535, 65536, 131071, 262142, 262143, 2 ** 20 - 2])
rounds = [np.r_[at, rng.integers(0, 8192, N - len(at))], np.arange(8192 - 100, 8192 - 100 + N), np.exp(rng.uniform(np.log(8192), np.log(262144), N)).astype(int), np.arange(262144 - N, 262144)]
try:
    dev.launch("f_init")
    for t in rounds:
        dev.put("t", t.astype(U32), 0, 0, 1, 1)
        dev.launch("f_run")
        y, e = dev.get("y", 0, 0, 1, 1, N)[0, 0], np.array([tau(int(v)) for v in t], F32)
        true = 1 + 0.1 * np.log(np.maximum((t + 1) / 8192, 1))
        off = np.abs(y / true - 1).max()
        bad += differ(y, e) + int(off > 1e-5)
        print("positions", int(t.min()), "..", int(t.max()), "differ", differ(y, e), "cycles each", int(dev.get("tm", 0, 0, 1, 1, 1, U32)[0, 0, 0]) / N, f"largest relative error {off:.1e}; tau {y.min():.6f} .. {y.max():.6f}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
