#!/usr/bin/env cs_python
"""One KV head of the window pool in the simulator: bit-exact against ref/pool_engine.py, and how far the result is from the same attention in float64.

    cs_python models/gemma4/tests/test_pool.py --dir build/p --passes 30          positions 0 .. 29;  --back 12:5 goes back at pass 12 by 5 positions, as after wrong guesses
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.pool import GW, SC, SLICES, U_OF, USED, test_pools           # noqa: E402
from models.gemma4.host.device import Device, log                                    # noqa: E402
from models.gemma4.ref import pool_engine as ref                                     # noqa: E402
from models.gemma4.ref import rope                                                   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--passes", type=int, default=30); p.add_argument("--start", type=int, default=0)
p.add_argument("--back", default="", help="pass:positions, ..")
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
tap = j.get("tap")
_, plan, _, _, _ = test_pools(j)
NL, P, S = plan.NL, plan.P, plan.S
U32, F32, F16 = np.uint32, np.float32, np.float16
rng = np.random.default_rng(5)
INV = rope.inv_freq(False)
WQK = np.array([0.1249, 0.1253], F32)[:NL]
back = dict(tuple(int(x) for x in q.split(":")) for q in a.back.split(",") if q)
most = a.start + a.passes + 1
cache = [dict(K=np.zeros((most, 16, 16), F16), V=np.zeros((most, 16, 16), F16), fk=np.ones(most, F32), fv=np.ones(most, F32)) for _ in range(NL)]
hist = [dict(k=np.zeros((most, 256)), v=np.zeros((most, 256))) for _ in range(NL)]
cols = [U_OF[s] for s in range(SLICES)]


def make_sums(t, l):
    """Sums of a token: q, k, v with a scale of their own, as the folded norms leave them, and some likeness between q and earlier k"""
    q, k, v = rng.normal(0, 1, (2, 256)), rng.normal(0, 1, 256), rng.normal(0, 1, 256)
    if t: q[0] += 1.5 * hist[l]["k"][rng.integers(0, t)] / 3
    sc = np.exp(rng.uniform(-1, 3, 3))
    q, k, v = q * sc[0], k * sc[1], v * sc[2]
    x = np.zeros((16, 4, 16), F32)
    for s in range(16): x[s, :2], x[s, 2], x[s, 3] = q[:, ref.DIMS[s]], k[ref.DIMS[s]], v[ref.DIMS[s]]
    for s in range(16): hist[l]["k"][t, ref.DIMS[s]], hist[l]["v"][t, ref.DIMS[s]] = x[s, 2], x[s, 3]
    return x.reshape(16, 64)


dev = Device(d / "out", "sim", a.threads)
res, bad, worst = [], 0, 0.0
try:
    c = np.zeros((GW, 12 + NL), F32)
    for s in range(SLICES): c[U_OF[s], :8] = INV[8 * s:8 * s + 8]
    c[:, 12:] = WQK
    dev.put("c32", c, 0, 1, GW, 1)
    dev.put("ctl", np.tile(np.arange(P, dtype=U32)[:, None, None], (1, USED, 1)), 0, 2, USED, P)
    dev.launch("f_init", 0)
    t = a.start
    for n in range(a.passes):
        if n in back: t -= back[n]; log(f"back to position {t}")
        sums = np.stack([make_sums(t, l) for l in range(NL)])                          # [NL, 16, 64]
        vin = np.zeros((GW, NL, 65), U32)
        vin[:, :, 0] = t
        for s in range(SLICES): vin[U_OF[s], :, 1:] = sums[:, s].view(U32)
        dev.put("vin", vin.reshape(GW, -1), 0, 0, GW, 1)
        dev.launch("f_run")
        if tap: train = dev.get("sv", GW, 1 + P, 1, 1, 16 * SLICES + 3, U32)[0, 0]
        out = dev.get("vout", 0, 0, GW, 1, 16 * NL, F16)[0].reshape(GW, NL, 32)
        st = dev.get("stats", 0, 0, GW, 1, 2 * NL, U32)[0].astype(np.int64).reshape(GW, NL, 2)
        for l in range(NL):
            pk = [ref.band_in(sums[l, s], t, s, INV) for s in range(SLICES)]
            o, L = ref.step(plan, t, np.stack([x[0] for x in pk]), np.stack([x[1] for x in pk]), cache[l], WQK[l])
            want = np.zeros((GW, 32), F16)
            for s in range(SLICES): want[U_OF[s]] = o[:, ref.DIMS[s]].reshape(2, 2, 4, 2).transpose(2, 0, 1, 3).reshape(32)          # [h][part][k][c'] -> [k][h][part][c']
            m = int((out[:, l].view(np.uint16) != want.view(np.uint16)).sum())
            if tap:                                                                    # the last page row's words, from the west to the east: slices 0 .. 7, factors, slices 8 .. 15
                w = np.concatenate([np.r_[cache[l]["K"][t, s], cache[l]["V"][t, s]].view(U32) if u != SC else np.r_[np.array([t], U32), np.array([cache[l]["fk"][t], cache[l]["fv"][t]], F32).view(U32)]
                                    for u in range(USED) for s in [u if u < SC else u - 1]])
                wrong = int((train != w).sum()); m += wrong
                if wrong: log(f"train at {t}: {wrong} of {len(w)} words differ, first at {int(np.flatnonzero(train != w)[0])}")
            if m and bad == 0:                                                         # the first mismatch: where, by how much
                q = np.stack([out[U_OF[s_], l].reshape(4, 2, 2, 2).transpose(1, 2, 0, 3).reshape(2, 16) for s_ in range(SLICES)], 1)          # [head][slice][16]
                e_ = np.stack([o[:, ref.DIMS[s_]] for s_ in range(SLICES)], 1)
                print("differ per head and slice", (q != e_).sum(2).tolist(), "ratios", np.unique(np.round((q / e_)[q != e_].astype(float), 4))[:10], "device l", [dev.get("dbg", plan.gx[0] + SC, plan.y0 + 1 + r, 1, 1, 2)[0, 0].tolist() for r in range(plan.P)], "twin", L.tolist(), flush=True)
            ex = ref.exact(sums[l], t, hist[l]["k"][:t], hist[l]["v"][:t], float(WQK[l]), INV, plan.WIN)
            err = float(np.abs(o - ex).max() / np.abs(ex).max())
            worst = max(worst, err); bad += m
            res.append(dict(t=t, layer=l, mismatches=m, error=err, cycles=int(np.median(st[cols, l, 1] - st[cols, l, 0]))))
            if m or n % 10 == 0 or n == a.passes - 1: log(json.dumps(res[-1]))
        t += 1
finally:
    dev.stop()
(d / "result.json").write_text(json.dumps(dict(exact=bad == 0, worst_relative_error=worst, steps=res), indent=1) + "\n")
print(json.dumps(dict(exact=bad == 0, mismatches=bad, steps=len(res), worst_relative_error=worst, cycles=res[-1]["cycles"])))
