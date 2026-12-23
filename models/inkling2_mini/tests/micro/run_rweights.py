"""csl/rweights.csl on one PE against its twin (ref/pool_engine.py weights) and against exact softmax weights; cycles.

    python3 framework/tools/sim.py micro rweights --node NODE --model models/inkling2_mini [--params S:5 -- --S 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F32, U32, differ                           # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.ref.pool_engine import weights              # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--S", type=int, default=17); p.add_argument("--trace", action="store_true")
a = p.parse_args()
S, bad = a.S, 0
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(3)
try:
    dev.launch("f_init")
    for n in range(10):
        y = (rng.normal(0, 8, (3, S)) if n % 2 else rng.uniform(-95, 95, (3, S))).astype(F32)
        if n == 6: y[0] = rng.uniform(95, 100, S); y[1] = rng.uniform(-100, -90, S)                     # the ends of the window
        if n > 7: y[:, :S // 2] = rng.uniform(80, 125, (3, S // 2))                                         # cut
        hidden = np.arange(S) < (n // 2 if n != 7 else S)                                                  # (7: a page without a visible slot)
        fq, fk, fv = np.exp(rng.uniform(-2, 0, 3)).astype(F32), np.exp(rng.uniform(-1, 1, S)).astype(F32), np.exp(rng.uniform(-3, 7, S) if n > 3 else rng.uniform(-1, 1, S)).astype(F32).clip(0, 1000)
        b = rng.normal(0, 2, (3, S)).astype(F32)
        t = (y - b) / (fk * fq[:, None])
        p = rng.uniform(0, 1, (2, 3, S))
        arms = np.stack([np.stack([t * p[0], np.where(hidden, -4000, b * p[1])], 1), np.stack([t * (1 - p[0]), np.where(hidden, -4000, b * (1 - p[1]))], 1)], 1).astype(F32)               # [h][arm][T | B][j]
        dev.put("fac", np.r_[fq, fk, fv].astype(F32), 0, 0, 1, 1); dev.put("arms", arms.reshape(-1), 0, 0, 1, 1)
        dev.launch("f_run", int(n > 7))
        wh = 1 + (S + 1) // 2
        pk, l, tm = dev.get("p", 0, 0, 1, 1, 3 * wh, U32)[0, 0].reshape(3, wh), dev.get("l", 0, 0, 1, 1, 3)[0, 0], dev.get("tm", 0, 0, 1, 1, 5, U32)[0, 0].astype(int)
        yy = (arms[:, 0, 0] + arms[:, 1, 0]) * (fk * fq[:, None]).astype(F32) + (arms[:, 0, 1] + arms[:, 1, 1])
        g, w, el = weights(yy[None], fv[None], cut=n > 7)
        d = differ(pk[:, 0].copy().view(F32), g[0]), differ(pk[:, 1:].copy().view(np.float16)[:, :S], w[0]), differ(l, el[0])
        bad += sum(d)
        if sum(d): print(pk[:, 0].copy().view(F32), g[0], l, el[0], pk[:, 1:].copy().view(np.float16)[0, :4], w[0][0, :4])
        ex = np.exp2(np.clip(yy.astype(float), -110, 100 if n > 7 else None)); ex = ex / ex.sum(1, keepdims=True) * fv
        err = np.abs(w[0].astype(float) * g[0][:, None] / el[0][:, None].astype(float) - ex).max() / ex.max()
        print(n, "differ g, w, l:", d, "cycles: factors", int(tm[1] - tm[0]), "join", int(tm[3] - tm[2]), "make", int(tm[4] - tm[3]), f"largest error of a weight {err:.1e}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
