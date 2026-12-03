#!/usr/bin/env cs_python
"""Attention band and KV pool of one group, simulator: bit-exact against ref/pool_engine.py, accuracy against float64, cycles.

    cs_python models/gptoss20b/tests/test_pool.py --dir build/pool-r6 --t0 0,1,40,133,500 --steps 2        (from the repo root)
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
from models.gptoss20b.gen import pool as G                           # noqa: E402
from models.gptoss20b.ref import pool_engine as ref, rope            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--t0", default="0,40,133,500")
p.add_argument("--steps", type=int, default=2)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--seed", type=int, default=5)
p.add_argument("--junk", action="store_true")
p.add_argument("--trace", action="store_true")
a = p.parse_args()
d = Path(a.dir)
plan = G.plan_from_json(json.loads((d / "plan.json").read_text()))
R, NL, SF, GW, NH, D = plan.R, plan.NL, plan.SF, G.GW, G.NH, G.D
F32, F16, U32 = np.float32, np.float16, np.uint32
T0 = time.monotonic()
log = lambda m: print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)

from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402  pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
rt = SdkRuntime(str(d / "out"), get_platform(None, SimfabConfig(num_threads=a.threads, suppress_trace=not a.trace, dump_core=False),
                                             SdkTarget.WSE3))
rt.load(); rt.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)


def put(sym, data, x, y, w, h):
    v = np.ascontiguousarray(data).reshape(h, w, -1)
    v = v.view(U32)
    rt.memcpy_h2d(rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **kw)


def get(sym, x, y, w, h, n, dtype=F32):
    b = np.zeros(w * h * n, U32)
    rt.memcpy_d2h(b, rt.get_id(sym), x, y, w, h, n, **kw)
    return b.view(dtype).reshape(h, w, -1)


rng = np.random.default_rng(a.seed)
full = [k == "f" for k in plan.kinds]
# constants: bias and factor of the band, sinks. Magnitudes such that the largest score is 10 - 35 nats above the sink, as in the
# model (E1: at most 33); the exponent range of the pool's common scale ends at about 49 nats (gen/pool.py PS, KB)
bias = rng.normal(0, .5, (NL, GW, 16)).astype(F32)
fac = np.ldexp(F32(1), rng.integers(-1, 1, NL)).astype(F32)
sinks = rng.normal(0, 2, (NL, NH)).astype(F32)
roles = [G.band_role(u) for u in range(GW)]
last = 2 + 5 * R
res = dict(R=R, kinds=plan.kinds, segs=plan.segs, SF=SF, runs=[])
try:
    c32 = np.zeros((GW, 8 + NL * 17), F32)
    for u, ro in enumerate(roles):
        c32[u, :8] = rope.INV_FREQ[8 * ro["slice"]:8 * ro["slice"] + 8]
        for l in range(NL):
            c32[u, 8 + 17 * l] = fac[l]
            c32[u, 9 + 17 * l:25 + 17 * l] = bias[l, u]
    put("c32", c32, 0, 1, GW, 1)
    for k in range(R):
        put("c32", np.tile((-8 * sinks).astype(F32).reshape(1, -1), (GW, 1)), 0, 2 + 5 * k + G.S_ROW, GW, 1)
    for t0 in (int(v) for v in a.t0.split(",")):
        T = t0 + a.steps
        spread = rng.uniform(.5, 2.5, (NL, 1, 1))
        K = (rng.normal(0, 1, (NL, T, 64)) * spread).astype(F16)
        V = rng.normal(0, 2, (NL, T, 64)).astype(F16)
        # ---- history into the pages ----
        kv = np.zeros((R, 4, GW, plan.LF * 2 * SF * D + (NL - plan.LF) * 2 * D), F16)
        fi = wi = 0
        for l in range(NL):
            at, slots = (fi * 2 * SF * D, SF) if full[l] else (plan.LF * 2 * SF * D + wi * 2 * D, 1)
            for u in range(0 if full[l] else max(0, t0 - G.WIN), t0):
                r, col, s = (int(v) for v in ref.place(plan, u, full[l]))
                for c in range(4):
                    kv[r, c, col, at + s * D:at + s * D + D] = K[l, u, ref.DIMS[c]]
                    kv[r, c, col, at + (slots + s) * D:at + (slots + s) * D + D] = V[l, u, ref.DIMS[c]]
            fi += full[l]; wi += not full[l]
        for r in range(R):
            for c in range(4):
                y = 2 + 5 * r + G.ROW_OF[c]
                put("w", kv[r, c], 0, y, GW, 1)
                put("ctl", np.stack([np.full(GW, t0), (r << 16) | np.arange(GW)], 1).astype(U32), 0, y, GW, 1)
        put("ctl", np.tile(np.array([t0, 0], U32), (GW, 1)), 0, 1, GW, 1)
        rt.launch("f_init", np.int16(0), nonblock=False)
        log(f"t0 = {t0}: history loaded")
        for n in range(a.steps):
            t = t0 + n
            sums = (rng.normal(0, 1, (NL, GW, 16)) * 1.5).astype(F32)
            if n % 2 == 1 and t0 > 0:                                # every other step looks at one old position (peaked weights)
                for u, ro in enumerate(roles):
                    if ro["kind"] == 0:
                        sums[:, u] += 4 * K[:, t0 // 2, ref.DIMS[ro["slice"]]].astype(F32)
            r = F32(rng.uniform(.5, 1.5))
            vin = np.zeros((GW, NL, 18), F32)
            if a.junk:
                if n == 0:
                    rt.launch("f_init", np.int16(2), nonblock=False)
                vin[:, :, 0] = 1
                for _ in range(3 if n == 0 else 2):
                    vin[:, :, 1:17] = rng.normal(0, 2, (GW, NL, 16))
                    put("vin", vin, 0, 0, GW, 1)
                    rt.launch("f_run", nonblock=False)
                    get("vout", 0, 0, GW, 1, 8 * NL, F16)
                if n == 0:
                    rt.launch("f_init", np.int16(3), nonblock=False)
            vin[:, :, 0] = r
            vin[:, :, 1:17] = sums.transpose(1, 0, 2)
            vin[:, :, 17] = np.full((GW, NL), 2 if a.junk and n else 0, U32).view(F32)
            put("vin", vin, 0, 0, GW, 1)
            rt.launch("f_run", nonblock=False)
            out = get("vout", 0, 0, GW, 1, 8 * NL, F16).reshape(GW, NL, 16)
            st = get("stats", 0, 0, GW, 1, 2 * NL, U32)[0].astype(np.int64)
            seg = get("dbg", 0, 1, GW, 1, 16)[0]
            rec = dict(t=t, bad_segments=0, bad_o=0, max_rel_err=0.0, cycles=[], rows=[])
            for l in range(NL):
                q = np.zeros((NH, 64), F16)
                for u, ro in enumerate(roles):
                    if ro["kind"] == 3:
                        continue
                    x = ref.band_in(sums[l, u], r, fac[l], bias[l, u], t, ro["kind"], ro["slice"])
                    if l == NL - 1:
                        rec["bad_segments"] += int((x.astype(F32) != seg[u]).sum())
                    dims = ref.DIMS[ro["slice"]]
                    if ro["kind"] == 0: q[ro["head"], dims] = x
                    if ro["kind"] == 1: K[l, t, dims] = x
                    if ro["kind"] == 2: V[l, t, dims] = x
                o, lt = ref.step(plan, t, full[l], q, K[l], V[l], sinks[l])
                o64 = ref.exact(t, full[l], q, K[l], V[l], sinks[l])
                got = np.zeros((NH, 64), F16)
                for u, ro in enumerate(roles):
                    if ro["kind"] == 0:
                        got[ro["head"], ref.DIMS[ro["slice"]]] = out[u, l]
                    else:
                        rec["bad_o"] += int((out[u, l] != 0).sum())
                rec["bad_o"] += int((got.view(np.uint16) != o.view(np.uint16)).sum())
                top = float((q.astype(np.float64) @ K[l, :t + 1].astype(np.float64).T / 8 - sinks[l][:, None]).max())
                rec["score_minus_sink_max"] = round(max(rec.get("score_minus_sink_max", -99.0), top), 1)
                rec["max_rel_err"] = max(rec["max_rel_err"], float(np.abs(o - o64).max() / np.abs(o64).max()))
                q0 = [u for u, ro in enumerate(roles) if ro["kind"] == 0]
                rec["cycles"].append(int(np.median(st[q0, 2 * l + 1] - st[q0, 2 * l])))
                rec["rows"].append(ref.active_rows(plan, t, full[l]))
            # the last layer's stages on one page (column 0 of page row 0) and in the band: differences of a PE's own time stamps
            pg, bd = get("stats", 0, 2, 1, 5, 8, U32)[:, 0].astype(np.int64), get("stats", 0, 1, 1, 1, 8, U32)[0, 0].astype(np.int64)
            rec["stages"] = dict(cache=[int(v) for v in np.diff(pg[0, :4])], softmax=[int(v) for v in np.diff(pg[2, :3])], band=[int(v) for v in np.diff(bd[:4])])
            log(json.dumps(rec))
            res["runs"].append(rec)
finally:
    rt.stop()
res["exact"] = all(x["bad_segments"] == 0 and x["bad_o"] == 0 for x in res["runs"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
