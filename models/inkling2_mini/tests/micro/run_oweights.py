"""csl/oweights.csl on one PE against its twin (ref/pool_engine.py chunk_weights); cycles.

    python3 framework/tools/sim.py micro oweights --node NODE --model models/inkling2_mini [--params INT8:0 -- --INT8 0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, U32, differ                      # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.ref.pool_engine import chunk_weights        # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--CM", type=int, default=64); p.add_argument("--INT8", type=int, default=1); p.add_argument("--trace", action="store_true")
a = p.parse_args()
CM, SO, bad = a.CM, 1024, 0
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(3)
try:
    dev.launch("f_init")
    fk, fv = rng.uniform(.3, 1, SO).astype(F32), np.exp(rng.uniform(-3, 6.9, SO)).astype(F32).clip(0, 1000)
    dev.put("fkv", np.r_[0, 0, fk, fv].astype(F32), 0, 0, 1, 1)
    l = np.zeros(3, F32)
    for n in range(10):
        h, j0, m = int(rng.integers(3)), CM * int(rng.integers(SO // CM)), CM if n in (0, 1, 5) else 1 if n == 2 else int(rng.integers(1, CM))
        s = np.s_[j0:j0 + m]
        fq = np.exp(rng.uniform(-2, 0, 1)).astype(F32)
        y = rng.normal(0, 8, CM) if n % 2 else rng.uniform(-95, 95, CM)
        f = np.ones(CM); f[:m] = fk[s]
        q = rng.uniform(0, 1, CM)
        arms = np.r_[y * q, y * (1 - q)].reshape(2, CM) / (f * fq)
        arms = arms.astype(F32)
        dev.put("arms", arms.reshape(-1), 0, 0, 1, 1); dev.put("ctl", np.r_[np.array([h, j0, m], U32), fq.view(U32)], 0, 0, 1, 1)
        dev.launch("f_run")
        pk, ld, tm = dev.get("p", 0, 0, 1, 1, 1 + CM // 2, U32)[0, 0], dev.get("l", 0, 0, 1, 1, 3)[0, 0], dev.get("tm", 0, 0, 1, 1, 4, U32)[0, 0].astype(int)
        yy = ((arms[0, :m] + arms[1, :m]) * fk[s]) * fq
        g, w, e = chunk_weights(yy, fv[s], CM, int8=a.INT8 == 1)
        l[h] = l[h] + e
        d = differ(pk[:1].view(F32), [g]), differ(pk[1:].view(F16)[:m], w), differ(ld, l)
        bad += sum(d)
        print(n, "head", h, "chunk", j0, m, "differ g, w, l:", d, "cycles: length", int(tm[1] - tm[0]), "join", int(tm[2] - tm[1]), "make", int(tm[3] - tm[2]))
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
