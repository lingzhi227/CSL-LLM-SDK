"""-tanh in f16 against numpy, bit for bit, and its cycles:  python3 framework/tools/sim.py micro tanh --node NODE --model models/inkling2_mini"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F32, differ, tanh16                        # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--rounds", type=int, default=4); p.add_argument("--trace", action="store_true")
a = p.parse_args()
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng, bad = np.random.default_rng(1), 0
try:
    dev.launch("f_init")
    for n in range(a.rounds):
        x = np.concatenate([rng.normal(0, 4 * 2. ** rng.integers(-6, 5, 93)), [0, 1e6, -1e6]]).astype(F32)
        dev.put("inp", x, 0, 0, 1, 1); dev.launch("f_run")
        o, t = dev.get("out", 0, 0, 1, 1, 96)[0, 0], dev.get("tm", 0, 0, 1, 1, 2, np.uint32)[0, 0]
        e = tanh16(x, .25)
        bad += differ(o, e)
        print("differ", differ(o, e), "cycles for 32, 96:", t, "largest error", float(np.abs(e + np.tanh(x / 4)).max()))
finally: dev.stop()
print("OK" if bad == 0 else "WRONG"); sys.exit(bad != 0)
