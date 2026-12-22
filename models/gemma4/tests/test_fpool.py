#!/usr/bin/env cs_python
"""One KV head of the full-attention pool in the simulator: bit-exact against ref/fpool_engine.py, and how far the result is from the same attention in float64.

    cs_python models/gemma4/tests/test_fpool.py --dir build/p --start 0 --passes 12 [--back 6:3]          --start T: positions 0 .. T - 1 are loaded first
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.pool import FC, FD, FROT, FSL, FU_OF, FUSED, test_pools          # noqa: E402
from models.gemma4.host.device import Device, log                                       # noqa: E402
from models.gemma4.ref import fpool_engine as ref                                       # noqa: E402
from models.gemma4.ref import rope                                                      # noqa: E402
from models.gemma4.ref.region_engine import rsqrt                                       # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--passes", type=int, default=12); p.add_argument("--start", type=int, default=0)
p.add_argument("--back", default="", help="pass:positions, .."); p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
tap = j.get("tap")
_, _, plan, RW, _ = test_pools(j)
P, S = plan.P, plan.S
U32, F32, F16 = np.uint32, np.float32, np.float16
rng = np.random.default_rng(7)
INV, WQK = rope.inv_freq(True), F32(0.0627)
back = dict(tuple(int(x) for x in q.split(":")) for q in a.back.split(",") if q)
most = a.start + a.passes + 1
assert most <= plan.positions
cache, hist = ref.empty(most), np.zeros((most, 512))
FC_OF = {FU_OF[s]: s for s in range(FSL)}


def make_sums(t):
    q, k = rng.normal(0, 1, (8, 512)), rng.normal(0, 1, 512)
    if t: q[:3] += 1.2 * hist[rng.integers(0, t)] / np.sqrt((hist[:t] ** 2).mean() + 1e-9)
    q, k = q * np.exp(rng.uniform(-1, 3)), k * np.exp(rng.uniform(-1, 3))
    q, k = q.astype(F32), k.astype(F32)
    hist[t] = k
    x = np.zeros((FSL, 96), F32)
    for s in range(FSL): x[s, :64], x[s, 64:72], x[s, 72:80] = q[:, ref.KDIMS[s]].reshape(-1), k[ref.KDIMS[s]], k[ref.VDIMS[s]]
    x[:, 80:] = rng.normal(0, 1, (FSL, 16))
    return x, q, k


dev = Device(d / "out", "sim", a.threads)
res, bad, worst = [], 0, 0.0
try:
    c = np.zeros((RW, 13), F32)
    for s in range(FROT): c[FU_OF[s], 8:12] = INV[4 * s:4 * s + 4]
    c[:, 12] = WQK
    dev.put("c32", c, 0, 1, RW, 1)
    dev.put("ctl", np.tile(np.arange(P, dtype=U32)[:, None, None], (1, FUSED, 1)), 0, 2, FUSED, P)
    for t in range(a.start):                                                          # the cache as the steps before would have left it
        x, _, _ = make_sums(t)
        b = [ref.band_in(x[s], t, s, INV) for s in range(FSL)]
        cache["K"][t] = np.stack([v[1] for v in b]); cache["V"][t] = np.where((np.arange(FSL) < FROT)[:, None], np.stack([v[2] for v in b]), cache["K"][t])
        cache["fk"][t] = rsqrt(F32(F32(F32((hist[t] ** 2).sum()) * F32(1 / 512)) + F32(1e-12)))
    if a.start:
        kv = np.zeros((P, FUSED, 2 * S * FD), F16); fk = np.zeros((P, S), F32)
        for t in range(a.start):
            r, j = t % P, t // P
            fk[r, j] = cache["fk"][t]
            for s in range(FSL):
                kv[r, FU_OF[s], j:S * FD:S] = cache["K"][t, s]
                kv[r, FU_OF[s], (S + j) * FD:(S + j) * FD + FD] = cache["V"][t, s]
        dev.put("w", kv[:, :FC], 0, 2, FC, P)
        dev.put("w", kv[:, FC + 1:], FC + 1, 2, FUSED - FC - 1, P)
        dev.put("c32", fk, FC, 2, 1, P)
    dev.launch("f_init", 0)
    t = a.start
    for n in range(a.passes):
        if n in back: t -= back[n]; log(f"back to position {t}")
        x, q, k = make_sums(t)
        vin = np.zeros((RW, 97), U32)
        vin[:, 0] = t
        for s in range(FSL): vin[FU_OF[s], 1:] = x[s].view(U32)
        dev.put("vin", vin, 0, 0, RW, 1)
        dev.launch("f_run")
        if tap: train = dev.get("sv", RW, 1 + P, 1, 1, 8 * FSL + 2, U32)[0, 0]
        out = dev.get("vout", 0, 0, RW, 1, 32, F16)[0]
        st = dev.get("stats", 0, 0, RW, 1, 2, U32)[0].astype(np.int64)
        o, L = ref.step(plan, t, [ref.band_in(x[s], t, s, INV) for s in range(FSL)], cache, WQK)
        want = np.zeros((RW, 64), F16)
        for s in range(FSL): want[FU_OF[s]] = ref.packet(o, s)
        m = int((out.view(np.uint16) != want.view(np.uint16)).sum())
        if tap:                                                                        # the last page row's words, from the west to the east
            w = np.concatenate([np.r_[cache["K"][t, s], cache["V"][t, s]].view(U32) if u != FC else np.r_[np.array([t], U32), np.array([cache["fk"][t]], F32).view(U32)]
                                for u in range(FUSED) for s in [u if u < FC else u - 1]])
            wrong = int((train != w).sum()); m += wrong
            if wrong: log(f"train at {t}: {wrong} of {len(w)} words differ, first at {int(np.flatnonzero(train != w)[0])}")
        ex = ref.exact(q.astype(np.float64), k.astype(np.float64), t, hist[:t], float(WQK), INV)
        err = float(np.abs(o - ex).max() / np.abs(ex).max())
        if m and not bad:                                                              # the first mismatch: which heads and slices, by how much
            g, e = (np.stack([y[FU_OF[s]].reshape(2, 4, 4, 2).transpose(0, 2, 1, 3).reshape(8, 8) for s in range(FSL)], 1).astype(np.float64) for y in (out.reshape(RW, 64), want))          # [head][slice][dim]
            lg = np.stack([dev.get("dbg", FC, 2 + r, 1, 1, 8)[0, 0] for r in range(P)])
            log(f"per head {np.abs(g - e).max((1, 2)) / np.abs(e).max((1, 2))}\nper slice {np.abs(g - e).max((0, 2)) / np.abs(e).max((0, 2))}\nl of the pages (the first: of all)\n{lg}\ntwin {L}")
        worst = max(worst, err); bad += m
        cols = [FU_OF[s] for s in range(FSL)]
        res.append(dict(t=t, mismatches=m, error=err, cycles=int(np.median(st[cols, 1] - st[cols, 0]))))
        log(json.dumps(res[-1]))
        t += 1
finally:
    dev.stop()
(d / "result.json").write_text(json.dumps(dict(exact=bad == 0, worst_relative_error=worst, steps=res), indent=1) + "\n")
print(json.dumps(dict(exact=bad == 0, mismatches=bad, steps=len(res), worst_relative_error=worst, cycles=res[-1]["cycles"])))
