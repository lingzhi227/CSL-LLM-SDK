#!/usr/bin/env cs_python
"""One KV head's band, ring and old pool in the simulator, with feeders in the place of the mid PEs: bit for bit against ref/pool_engine.py, and the cycles of a step.

    python3 framework/tools/sim.py run pool-w --build "models.inkling2_mini.gen.pool --R 2 --S 3 --win 20 --full 0 --passes 1" --test "models/inkling2_mini/tests/test_pool.py --waves 60" --seconds 1800

--waves: positions come in waves of --wave; a wave's positions go through pass 0, then through pass 1, .. (as in a region of looped layers).  --back 12:3,20:5: before wave 12 go back by 3 positions, and on with other data.
--start: the first position; what came before it is not there (the twin knows), with --fill the slots hold random keys, values and factors.  --pause: cycles between a step's factors and its sums (in a region: the cells' products).  --skew: up to so many cycles more, another number in every column and launch: nothing may depend on who is first.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.arith import F16, F32, U32                                  # noqa: E402
from models.inkling2_mini.host.device import Device, log                                   # noqa: E402
from framework.gen.emit import runs                                       # noqa: E402
from models.inkling2_mini.gen.pool import BASES, GROUP, role, test_pool   # noqa: E402
from models.inkling2_mini.gen.pool_data import uploads                    # noqa: E402
from models.inkling2_mini.ref.pool_engine import Head                     # noqa: E402
from models.inkling2_mini.tests import make_pool                          # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--waves", type=int, default=20); p.add_argument("--wave", type=int, default=1); p.add_argument("--start", type=int, default=0); p.add_argument("--back", default="")
p.add_argument("--pause", type=int, default=400); p.add_argument("--skew", type=int, default=0); p.add_argument("--threads", type=int, default=6); p.add_argument("--trace", action="store_true"); p.add_argument("--stages", action="store_true"); p.add_argument("--fill", action="store_true")
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
pool = test_pool(j)
N, LA = j["steps"] // pool.LA * pool.LA, pool.LA
rng = np.random.default_rng(5)
layers = [make_pool.layer(rng, f) for f in pool.full]
inp = make_pool.Inputs(layers)
twin = Head(pool, layers, inp.ka)
steps = make_pool.schedule(pool.passes, LA, a.start, a.waves, a.wave, dict(tuple(int(x) for x in q.split(":")) for q in a.back.split(",") if q))
bases = [inp.step(n % LA)[1:] for n in range(BASES)]                       # (r, sums); every step takes one of them, of its layer, times a factor of its own
xs = np.array(pool.dx)
feeders = [(0, pool.RW)] if not j["gap"] else [(0, j["gap"]), (j["gap"] + 1, pool.RW)]          # (a column without a role holds nothing)
cols = [np.searchsorted(xs, np.arange(q, r)) for q, r in feeders]
dev = Device(d / "out", "sim", a.threads, a.trace)
bad, cycles, sums_a, sums_b = 0, [], np.zeros(GROUP, U32), np.zeros(GROUP, U32)


def control(n):
    v = np.full((GROUP, 2), n, U32)
    v[:, 1] = a.pause + (np.random.default_rng(len(cycles)).integers(0, a.skew, GROUP) if a.skew else 0)
    put("ctl", v)
def put(sym, v):
    """v [column][words] onto the feeders"""
    for (q, r), u in zip(feeders, cols): dev.put(sym, np.ascontiguousarray(v[u]), q, 0, r - q, 1)
def get(sym, n, dtype=U32): return np.concatenate([dev.get(sym, q, 0, r - q, 1, n, dtype)[0] for q, r in feeders])


try:
    if a.fill:
        for q, s in ((twin.K, 2), (twin.V, 2)): q[:] = rng.normal(0, s, q.shape).astype(F16)
        for q in (twin.fk, twin.fv): q[:] = rng.uniform(.3, 1, q.shape).astype(F32)
        if pool.L:                                                             # the old pool holds everything up to the position before --start, the slots behind it other things
            for q, s in ((twin.oK, 2), (twin.oV, 2)): q[:] = rng.normal(0, s, q.shape).astype(F16)
            for q in (twin.ofk, twin.ofv): q[:] = rng.uniform(.3, 1, q.shape).astype(F32)
            for c in range(4): dev.put("c32", np.concatenate([np.zeros((pool.L, 2), F32), *(q[:, c::4].transpose(1, 0, 2).reshape(pool.L, -1) for q in (twin.ofk, twin.ofv))], 1)[:, None], int(xs[16 + c]), 2 + pool.R, 1, pool.L)
            for a0, b0 in runs([int(xs[u]) for u in range(GROUP) if role(u)[0] is not None]):
                o = []
                for x in range(a0, b0):
                    s, c = role(int(np.searchsorted(xs, x)))
                    k, v = twin.oK[:, s, c::4], twin.oV[:, s, c::4]                                    # [pass][line][slot][dim];  K per chunk [dim][slot]
                    o.append(np.concatenate([k.reshape(pool.passes, pool.L, -1, pool.CM, 16).swapaxes(3, 4).swapaxes(0, 1).reshape(pool.L, -1), v.swapaxes(0, 1).reshape(pool.L, -1)], 1))
                dev.put("w", np.stack(o, 1), a0, 2 + pool.R, b0 - a0, pool.L)
        for c in range(4): dev.put("c32", np.stack([twin.fk[:, c::4], twin.fv[:, c::4]], 2).transpose(1, 0, 2, 3).reshape(pool.R, 1, -1), int(xs[16 + c]), 2, 1, pool.R)
    for sym, x, y, w, h, data in uploads(pool, layers, inp.ka):
        v = np.ascontiguousarray(data)
        if sym == "w" and a.fill:                                              # [line][column][..]: the tables, then per application K[dim][slot], V[slot][dim]
            u = [int(np.searchsorted(xs, q)) for q in range(x, x + w)]
            k = np.stack([np.concatenate([twin.K[:, role(q)[0], role(q)[1]::4].transpose(1, 0, 3, 2).reshape(pool.R, -1, 16 * pool.S), twin.V[:, role(q)[0], role(q)[1]::4].transpose(1, 0, 2, 3).reshape(pool.R, -1, 16 * pool.S)], 2).reshape(pool.R, -1) for q in u], 1)
            v = np.concatenate([v, k.view(np.uint16)], -1)
        if v.dtype.itemsize == 2 and v.shape[-1] % 2: v = np.concatenate([v, np.zeros((*v.shape[:-1], 1), v.dtype)], -1)
        dev.put(sym, np.ascontiguousarray(v), x, y, w, h)
    put("vin", np.stack([np.concatenate([np.broadcast_to(r.view(U32), (GROUP, 3)), s.view(U32)], 1) for r, s in bases], 1).reshape(GROUP, -1))
    dev.launch("f_init", 0)
    log(f"loaded; {len(steps)} steps")
    for n0 in range(0, len(steps), N):
        part = steps[n0:n0 + N]
        plan, want = np.zeros((N, 3), U32), np.zeros((GROUP, N, 12), F16)
        for n, (t, ps, l) in enumerate(part):
            b, f = int(rng.integers(BASES // LA)) * LA + l, F32(rng.uniform(.5, 2))
            plan[n] = t | ps << 20 | 1 << 22, b, np.array(f).view(U32)
            want[:, n], rec = twin.step(ps * LA + l if pool.passes > 1 else l, l, t, bases[b][0], bases[b][1] * f)
        if n0 == 0 or len(part) < N or a.skew: control(len(part))
        put("plan", np.broadcast_to(plan.reshape(1, -1), (GROUP, 3 * N)))
        dev.launch("f_run")
        st = get("stats", 4)
        for w in want[:, :len(part)].reshape(GROUP, -1).view(U32).T: sums_a = sums_a + w; sums_b = sums_b + sums_a
        wrong = np.where((st[:, 0] != sums_a) | (st[:, 1] != sums_b))[0]
        cyc = st[[u for u in range(GROUP) if role(u)[0] is not None], 2:].astype(np.int64)
        cycles.append(int(np.median(cyc[:, 0])))
        if len(wrong):                                                         # look closer: the first wrong step, and where
            out = get("vout", 6 * N, F16).reshape(GROUP, N, 12)
            m = (out.view(np.uint16) != want.view(np.uint16)).sum(-1)[:, :len(part)]                                 # [column][step]
            n = int(np.argmax(m.any(0)))
            bad += int(m.sum())
            print(json.dumps(dict(wrong_columns=wrong.tolist(), step=n0 + n, position_pass_layer=part[n], values_per_column=m[:, n].tolist(), wrong_steps=np.where(m.any(0))[0].tolist()[:40], got=out[0, n].tolist(), want=want[0, n].tolist())), flush=True)
            soft = [dev.get("dbg", int(xs[16 + c]), 2 + r, 1, 1, 3)[0, 0] for r in range(pool.R) for c in range(4)]
            if pool.L and twin.last["old_l"]: print("old pool, l at the tree's root: device", [dev.get("dbg", int(xs[16 + c]), 2 + pool.R, 1, 1, 3)[0, 0].tolist() for c in range(4)], "twin", [v.tolist() for v in twin.last["old_l"]])
            print("l of the last step, per page: device", np.round(soft, 4).tolist(), "twin", np.round(rec["l"], 4).tolist(), flush=True)
            break
        log(f"steps {n0} .. {n0 + len(part) - 1}, last position {part[-1][0]}: exact; cycles of the last step {cycles[-1]}, of the longest {int(cyc[:, 1].max())}")
    if a.stages:                                                              # time stamps of the last step, per program, relative to the PE's first stamp (every counter has its own start)
        for name, x, y, k in (("head PE s 0", 0, 1, 6), ("head PE s 3", 12, 1, 6), ("slice s 3, c 3", 15, 1, 6), ("softmax c 0", 16, 1, 6), ("cache s 3, line 0", 12, 2, 7), ("cache s 3, last line", 12, 1 + pool.R, 7), ("softmax, line 0", 16, 2, 6)) + ((("old cache s 3, line 0", 12, 2 + pool.R, 5), ("old softmax, line 0", 16, 2 + pool.R, 4)) if pool.L else ()):
            s = dev.get("stats", int(xs[x]), y, 1, 1, 8, U32)[0, 0].astype(np.int64)
            log(f"{name}: {((s[:k] - s[0]) % 2 ** 32).tolist()}")
finally: dev.stop()
res = dict(exact=bad == 0, wrong_values=bad, steps=len(steps), largest_position=max(t for t, _, _ in steps), ring=pool.P * pool.S, window=pool.win, S=pool.S, R=pool.R, applications=LA * pool.passes, old=(4 * pool.L, pool.SP, pool.CM) if pool.L else None, cycles=cycles[-1])
(d / "result.json").write_text(json.dumps(res) + "\n")
print(("EXACT " if bad == 0 else "DIFFERENT ") + json.dumps(res))
sys.exit(bad != 0)
