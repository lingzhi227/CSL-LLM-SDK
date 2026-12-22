"""The pool's numbers at the ends of their range: one attention step of a global layer with 131,072 filled positions in the twin (ref/pool_engine.py, bit-exact with the PEs), against float64.

    python3 models/muse/tests/check_range.py [--t 131071] [--v 100]        (a few minutes, one KV group, no simulator)

Several worlds, one after the other: every score at the largest possible value (+63.2: key and query parallel), every score at the smallest (-63.2), half and half, one position at the top and all others at
the bottom and the other way round, the top score with a few hundred positions just below, ordinary scores. |V| up to --v. What is printed: the error of the result, the range of k, of l and of the
f32 sums (2^127 is the end of the format).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen.pool import PROD, PoolPlan                              # noqa: E402
from models.muse.gen.shape import Pool                                       # noqa: E402
from models.muse.plan import fill_plan                                       # noqa: E402
from models.muse.ref import pool_engine as ref                               # noqa: E402

F32, F16 = np.float32, np.float16
p = argparse.ArgumentParser()
p.add_argument("--t", type=int, default=131071); p.add_argument("--rows", type=int, default=2); p.add_argument("--v", type=float, default=100.0); p.add_argument("--seed", type=int, default=1)
a = p.parse_args()
rng = np.random.default_rng(a.seed)
NS, NH, HD = 8, 16, 128
c = fill_plan.Cost(a.rows)
segs = fill_plan.plan(c, Pool(a.rows).positions)[0]
fill = ref.Fill("g", segs, Pool(a.rows).ring, 2048)
T = a.t + 1
unit = lambda v: v / np.sqrt((v * v).mean(-1, keepdims=True))


def run(name, sign, noise=0.0):
    """sign [T]: the position's key is sign * the query's direction (+1, -1) or, where 0, random; noise: added before normalising"""
    u = unit(rng.normal(0, 1, (1, HD)))
    k = np.where(sign[:, None] != 0, sign[:, None] * u, rng.normal(0, 1, (T, HD)))
    if noise: k = k + noise * rng.normal(0, 1, (T, HD))
    K = unit(k).astype(F16).reshape(T, NS, 16)
    V = (a.v * rng.uniform(-1, 1, (T, NS, 16))).astype(F16)
    scale = np.exp(rng.uniform(np.log(.2), np.log(20), NH))                    # the raw queries' sizes
    q = (u[0][:, None] * scale[None]).astype(F16).reshape(NS, 16, NH)
    ssq = np.stack([(q[:, 8 * h:8 * h + 8].astype(F32) ** 2).sum(1) for h in (0, 1)], 1)
    ssk = (K[-1].astype(F32) ** 2).sum(1)
    info = {}
    Kt = K.copy()
    o, l = ref.step(plan, fill, 0, "g", a.t, q, ssq, Kt, V, ssk, info)
    x, y = ref.exact(fill, "g", a.t, q, Kt, V, 3.87)
    err = np.abs(o - x).max() / a.v                                            # of the values' size: |o| itself may be small because values cancel
    bad = int((~np.isfinite(o)).sum())
    print(f"{name:52} y {y.min():6.1f} .. {y.max():5.1f}, k {info['k_min']:3} .. {info['k_max']:2}, l 2^{np.log2(l.min()):.1f} .. 2^{np.log2(l.max()):.1f}, largest f32 sum 2^{np.log2(info['acc_all'] + 1e-30):.1f} (chunk 2^{np.log2(info['acc_chunk'] + 1e-30):.1f}); "
          f"|o| up to {np.abs(x).max():8.3g}, error {err:.1e} of the largest |V|, {bad} not finite", flush=True)
    return err, bad


plan = PoolPlan(PROD, a.rows, 377, "CS3", None, 755)
print(f"t = {a.t:,}, {len(segs)} segments, {fill.SF} slots, |V| up to {a.v}")
one = np.ones(T)
bad = []
bad.append(run("all scores at the top", one))
bad.append(run("all scores at the bottom", -one))
s = -one.copy(); s[T // 3] = 1; bad.append(run("one at the top, all others at the bottom", s))
s = one.copy(); s[T // 3] = -1; bad.append(run("one at the bottom, all others at the top", s))
s = one.copy(); s[::2] = -1; bad.append(run("half top, half bottom", s))
s = np.zeros(T); bad.append(run("random keys", s))
s = np.zeros(T); s[T // 2:T // 2 + 300] = 1; bad.append(run("300 near the top, the others random", s, .3))
s = np.zeros(T); s[-1] = 1; bad.append(run("the newest at the top, the others random", s))
s = -one.copy(); s[-1] = 0; bad.append(run("the newest random, all others at the bottom", s))
print("OK" if all(b == 0 and e < 5e-3 for e, b in bad) else "LOOK AT IT")
