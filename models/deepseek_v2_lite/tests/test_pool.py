#!/usr/bin/env cs_python
"""Attention band and KV pool, simulator: bit-exact against ref/pool_engine.py, accuracy against float64, cycles.

    cs_python models/deepseek_v2_lite/tests/test_pool.py --dir build/pool-t --t0 0,1,40,133 --steps 2        (from the repo root)
Every start position t0 loads a random history of t0 positions, then runs `steps` passes at t0, t0 + 1, ..
--junk: before the first one it remembers the position, runs 3 passes of junk and goes back to it (f_init); before every later one it runs
2 passes of junk and lets the pass itself go back 2 positions. The results must not change.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.gen import pool as G                           # noqa: E402
from models.deepseek_v2_lite.gen.shape import D, GU, NH, QU                 # noqa: E402
from models.deepseek_v2_lite.ref import pool_engine as ref, rope            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--t0", default="0,40,133")
p.add_argument("--steps", type=int, default=2)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--seed", type=int, default=5)
p.add_argument("--junk", action="store_true")
p.add_argument("--kb", type=int, metavar="SPREAD", help="upload random biases, KB +- SPREAD per layer and head, also so low and so high that pages reach the borders")
p.add_argument("--trace", action="store_true")
a = p.parse_args()
d = Path(a.dir)
plan = G.plan_from_json(json.loads((d / "plan.json").read_text()))
s, R, NL, SF, PW = plan.shape, plan.R, plan.NL, plan.SF, plan.PW
nl, nr, GR = s.nl, s.nr, plan.W // GU
F32, F16, U32 = np.float32, np.float16, np.uint32
xs = sorted(plan.col(g, u) for g in range(plan.W // GU) for u in range(GU))
T0 = time.monotonic()
log = lambda m: print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)

from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402  pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
rt = SdkRuntime(str(d / "out"), get_platform(None, SimfabConfig(num_threads=a.threads, suppress_trace=not a.trace, dump_core=False), SdkTarget.WSE3))
rt.load(); rt.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)


def put(sym, data, x, y, w, h):
    v = np.ascontiguousarray(data).reshape(h, w, -1).view(U32)
    rt.memcpy_h2d(rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **kw)


def init(op):
    """f_init and a fence: launch() does not wait for the PEs, and the data of the next pass does not wait for the memcpy commands. A band PE is busy for 10,000 cycles with
    its angles; without the read a pass overtook f_init(2) there (the wrong position was remembered)."""
    rt.launch("f_init", np.int16(op), nonblock=False)
    for x0 in (xs[0], plan.XC + 1 + plan.margin):
        get("ctl", x0, 1, plan.W // 2, 1, 1, U32)
    get("ctl", 0, 2, PW, s.PR * R, 1, U32)                                  # and the pool: a cache PE that still had the old position stalled its page


def get(sym, x, y, w, h, n, dtype=F32):
    b = np.zeros(w * h * n, U32)
    rt.memcpy_d2h(b, rt.get_id(sym), x, y, w, h, n, **kw)
    return b.view(dtype).reshape(h, w, -1)


rng = np.random.default_rng(a.seed)
cols = [(g, u, plan.col(g, u)) for g in range(GR) for u in range(GU)]
y_of = lambda k, r: 1 + plan.y_of(k, r)                                     # the feeders are row 0
fac = rng.uniform(.5, 1.5, (NL, GR, GU)).astype(F32)
res = dict(shape=[nl, nr], R=R, NL=NL, segs=plan.segs, SF=SF, runs=[])
try:
    c32 = np.zeros((PW, 8 + NL), F32)
    for g, u, x in cols:
        if plan.band_kind(g, u) == 1:
            i = s.pair(g, u); c32[x, 0] = rope.INV_FREQ[i] if i < 32 else 0
        if plan.band_kind(g, u) == 3:
            for j in range(7):
                i = 7 * (g - nl) + j; c32[x, j] = rope.INV_FREQ[i] if i < 32 else 0
        c32[x, 8:] = fac[:, g, u]
    for g, u, x in cols:
        put("c32", c32[x], x, 1, 1, 1) if False else None
    for x0 in (xs[0], plan.XC + 1 + plan.margin):                           # both halves (the stream column's PE has no such symbol)
        put("c32", c32[x0:x0 + plan.W // 2], x0, 1, plan.W // 2, 1)
    kb = np.full((NL, NH), G.KB)
    if a.kb:
        kb = kb + rng.integers(-a.kb, a.kb + 1, (NL, NH))
        for k in range(R):
            put("nkb", np.tile(-kb.astype(F32).ravel(), (PW, 1)), 0, y_of(k, s.S_ROW), PW, 1)
    lq = [x for g, u, x in cols if plan.band_kind(g, u) == 0][0]            # a band PE that sees l
    for t0 in (int(v) for v in a.t0.split(",")):
        T = t0 + a.steps
        spread = rng.uniform(.3, 1.0, (NL, 1, 1))
        N = (rng.normal(0, 1, (NL, T, D * nl)) * spread).astype(F16)
        K = (rng.normal(0, 1, (NL, T, nr, D)) * spread[..., None]).astype(F16)
        # ---- history into the pages ----
        kv = np.zeros((R, s.slices, PW, NL, SF, D), F16)
        if t0:
            r, col, sl = ref.place(plan, np.arange(t0))
            for g in range(s.slices):
                v = N[:, :t0, D * g:D * g + D] if g < nl else K[:, :t0, g - nl]
                kv[r, g, col, :, sl] = v.transpose(1, 0, 2)
        ctl = lambda k: np.stack([np.full(PW, t0), (k << 16) | np.arange(PW)], 1).astype(U32)
        for k in range(R):
            for g in range(s.slices):
                put("kv", kv[k, g].reshape(PW, -1), 0, y_of(k, s.row(g)), PW, 1)
                put("ctl", ctl(k), 0, y_of(k, s.row(g)), PW, 1)
            put("ctl", ctl(k), 0, y_of(k, s.S_ROW), PW, 1)
        for x0 in (xs[0], plan.XC + 1 + plan.margin):
            put("ctl", np.tile(np.array([t0, 0], U32), (plan.W // 2, 1)), x0, 1, plan.W // 2, 1)
        init(0)
        log(f"t0 = {t0}: history loaded")
        for n in range(a.steps):
            t = t0 + n
            sums = (rng.normal(0, 1, (NL, GR, GU, 32)) * .6).astype(F32)
            if n % 2 == 1 and t0 > 0:                                        # every other step looks at one old position (peaked weights)
                for g in range(nl):
                    for u in range(QU):
                        for i in (0, 1):
                            sums[:, g, u, 16 * i:16 * i + 16] += 1.5 * N[:, t0 // 2, D * g + 2 * u + i, None].astype(F32)
            r = F32(rng.uniform(.5, 1.5))
            vin = np.zeros((PW, NL, 34), F32)

            def feed(v):
                for x0 in (xs[0], plan.XC + 1 + plan.margin):
                    put("vin", v[x0:x0 + plan.W // 2], x0, 0, plan.W // 2, 1)
                rt.launch("f_run", nonblock=False)
                return np.concatenate([get("vout", x0, 0, plan.W // 2, 1, 16 * NL, F16)[0] for x0 in (xs[0], plan.XC + 1 + plan.margin)]).reshape(GR, GU, NL, 32)
            if a.junk:
                if n == 0:
                    init(2)
                vin[:, :, 0] = 1
                for _ in range(3 if n == 0 else 2):
                    vin[:, :, 1:33] = rng.normal(0, 1, (PW, NL, 32))
                    feed(vin)
                if n == 0:
                    init(3)
            vin[:, :, 0] = r
            for g, u, x in cols:
                vin[x, :, 1:33] = sums[:, g, u]
            vin[:, :, 33] = np.full((PW, NL), 2 if a.junk and n else 0, U32).view(F32)
            out = feed(vin)
            st = get("stats", xs[0], 0, 1, 1, 2 * NL, U32)[0, 0].astype(np.int64)
            lmax, linv = np.zeros((NL, NH), F32), np.zeros((NL, NH), F32)
            rec = dict(t=t, bad_o=0, bad_zero=0, max_rel_err=0.0, y_max=-99.0, cycles=[], rows=ref.active_rows(plan, t))
            for l in range(NL):
                q = np.zeros((s.slices, D, NH), F16)
                craw = np.zeros(D * nl, F16)
                for g in range(s.slices):
                    for u in range(GU):
                        v = ref.band_in(plan, g, u, sums[l, g, u], r, fac[l, g, u], t)
                        if u < QU: q[g, 2 * u:2 * u + 2] = v.reshape(2, NH)
                        elif g < nl: craw[D * g:D * g + D] = v
                        else: K[l, t, g - nl] = v
                o, lt = ref.step(plan, t, q, N[l], K[l], craw, kb[l])
                lmax[l], linv[l] = lt, ref.reciprocal(lt)
                o64, y = ref.exact(t, q, N[l], K[l])
                got = out[:nl, :QU, l].reshape(nl, D, NH)
                rec["bad_o"] += int((got.view(np.uint16) != o.view(np.uint16)).sum())
                rest = out[:, :, l].copy(); rest[:nl, :QU] = 0
                rec["bad_zero"] += int((rest != 0).sum())
                rec["y_max"] = round(max(rec["y_max"], float(y.max())), 1)
                rec["max_rel_err"] = max(rec["max_rel_err"], float(np.abs(o - o64).max() / np.abs(o64).max()))
                if rec["bad_o"] and "where" not in rec:                      # which slices, dims and heads, and by how much
                    bad = got.view(np.uint16) != o.view(np.uint16)
                    rec["where"] = dict(layer=l, per_slice=bad.sum((1, 2)).tolist(), per_head=bad.sum((0, 1)).tolist(),
                                        max_ulp=int(np.abs(got.view(np.int16).astype(int) - o.view(np.int16).astype(int)).max()), rel=float(np.abs(got - o).max() / np.abs(o).max()))
                rec["cycles"].append(int(st[2 * l + 1] - st[2 * l]))
            seg = {x: get("dbg", x, 1, 1, 1, 32)[0, 0] for _, _, x in cols[:GU * s.slices]} if rec["bad_o"] else {}      # what the band PEs sent in the last step
            if seg:
                rec["bad_band"] = [(g, u, int((ref.band_in(plan, g, u, sums[NL - 1, g, u], r, fac[NL - 1, g, u], t).astype(F32) != seg[x][:32 if u < QU else 14]).sum()))
                                   for g, u, x in cols[:GU * s.slices]]
                for g, u, x in cols[:GU * s.slices]:                            # a wrong PE: which position does its output belong to?
                    if plan.band_kind(g, u) == 3:
                        dev = seg[x][:14]
                        rec["t_like"] = [(g, u, tt) for tt in range(max(0, t - 8), t + 9) if (ref.band_in(plan, g, u, sums[NL - 1, g, u], r, fac[NL - 1, g, u], tt).astype(F32) == dev).all()]
                        rec["dev"], rec["emu"] = [round(float(v), 4) for v in dev], [round(float(v), 4) for v in ref.band_in(plan, g, u, sums[NL - 1, g, u], r, fac[NL - 1, g, u], t)]
                k_, p_, j_ = (int(v) for v in ref.place(plan, t))
                rec["newest"] = [int((get("kv", p_, y_of(k_, s.row(g)), 1, 1, NL * SF * D // 2, F16)[0, 0].reshape(NL, SF, D)[NL - 1, j_] !=
                                      (N[NL - 1, t, D * g:D * g + D] if g < nl else K[NL - 1, t, g - nl])).sum()) for g in range(s.slices)]
            if not a.junk:                                                  # (junk passes are seen too)
                w = get("seen", lq, 1, 1, 1, 2 * NL * NH)[0, 0].reshape(NL, 2, NH)
                rec["bad_seen"] = int((w[:, 0] != lmax).sum() + (w[:, 1] != linv).sum())
                rec["l_log2"] = [round(float(np.log2(lmax.min())), 1), round(float(np.log2(lmax.max())), 1)]
                put("seen", np.zeros((1, 2 * NL * NH), F32), lq, 1, 1, 1)
            page = int(ref.place(plan, t)[1])
            pg = get("stats", page, y_of(0, 0), 1, s.PR, 8, U32)[:, 0].astype(np.int64)
            bd = get("stats", xs[0], 1, 1, 1, 8, U32)[0, 0].astype(np.int64)
            rec["stages"] = dict(cache=[int(v) for v in np.diff(pg[0, :4])], softmax=[int(v) for v in np.diff(pg[s.S_ROW, :3])], band=[int(v) for v in np.diff(bd[:4])], l_bad=int(bd[4]))
            log(json.dumps(rec))
            res["runs"].append(rec)
finally:
    rt.stop()
res["exact"] = all(x["bad_zero"] == 0 and x["bad_o"] == 0 and x.get("bad_seen", 0) == 0 for x in res["runs"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
