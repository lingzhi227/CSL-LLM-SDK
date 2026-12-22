"""The whole twin of a region (cells, mid, band, pool, norms) against the published formulas in float64, over several positions, window and global layers.   python3 models/muse/tests/check_chain.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                                          # noqa: E402
from models.muse.gen.shape import Shape                                                   # noqa: E402
from models.muse.gen.wafer import WaferPlan                                               # noqa: E402
from models.muse.ref import attention as at, pool_engine as pe, region_engine as ref, rope                        # noqa: E402
from models.muse.tests.make_inputs import random_layers                                   # noqa: E402
T = int(sys.argv[1]) if len(sys.argv) > 1 else 6
s = Shape(H=8, W=28, nh=2, ns=2, spare=1); L = random_layers(s, 4, 7)
w = WaferPlan(s, [4, 1], [6400, 2400], head=20, emb=(4, 150), look=None, rows=[2, 2], PG=16, model="SIM")
pool, z, fill = w.pools[0], pack.Scales(), pe.Fill("wwwg", [(0, 1, 0, 6, 2), (0, 2, 0, 12, 6)], (2, 12, 2), 40)
ca = at.Caches(s, 4, T); rng = np.random.default_rng(2)
h = [rng.normal(0, 1.5, (8, 32)).astype(np.float32) for _ in range(T)]
outs = [ref.run_region(w.regions[0], L, x, z, lambda l, sm, r, t=t: at.attend(s, pool, fill, l, t, sm, r, ca, z))[0] for t, x in enumerate(h)]
hd, nh, kvg = 16 * s.ns, s.groups * s.nh, s.groups
K, V, worst = [[] for _ in L], [[] for _ in L], 0.0
rms = lambda a: np.sqrt((a ** 2).mean(-1, keepdims=True) + 1e-5)
for t, x in enumerate(h):
    hh = x.reshape(-1).astype(float)
    for l, Y in enumerate(L):
        xx = hh * Y.n_in / rms(hh)
        q, k, v, ag = ((m.f32() @ xx).reshape(-1, hd) for m in (Y.q, Y.k, Y.v, Y.ag))
        q, k = q / rms(q) * 3.87 * (128 / hd) ** .5, k / rms(k)
        if not Y.is_global:
            th = t * rope.INV_FREQ[np.arange(hd // 2) * (128 // hd)].astype(float)
            rot = lambda a: np.concatenate([a[:, :hd // 2] * np.cos(th) - a[:, hd // 2:] * np.sin(th), a[:, hd // 2:] * np.cos(th) + a[:, :hd // 2] * np.sin(th)], 1)
            q, k = rot(q), rot(k)
        K[l].append(k); V[l].append(v)
        o = np.zeros((nh, hd))
        for i in range(nh):
            g = i // s.nh; sc = np.array([kk[g] @ q[i] for kk in K[l]]) / np.sqrt(hd); p = np.exp(sc - sc.max()); p /= p.sum(); o[i] = sum(a * b[g] for a, b in zip(p, V[l]))
        y = Y.o.f32() @ (o / (1 + np.exp(-ag))).reshape(-1)
        hh = hh + y * Y.n_pa / np.sqrt((y ** 2).mean() + 1e-8)
        xx = hh * Y.n_ff / rms(hh); gg = Y.gate.f32() @ xx; y = Y.down.f32() @ (gg / (1 + np.exp(-gg)) * (Y.up.f32() @ xx)); hh = hh + y * Y.n_pf / np.sqrt((y ** 2).mean() + 1e-8)
    e = np.linalg.norm(outs[t].reshape(-1) - hh) / np.linalg.norm(hh); worst = max(worst, e)
    print(f"position {t}: relative error {e:.1e}")
assert worst < 3e-2
