#!/usr/bin/env cs_python
"""Attention band and KV pool without a region, simulator: bit-exact against ref/pool_engine.py, accuracy against float64, cycles.

    cs_python models/muse/tests/test_pool.py --dir build/p --kinds wgwg --segs 0:1:0:3:2,0:2:0:6:40 --ring 2:6:3 --win 30 --t0 0,1,40,133 --steps 2        (from the repository root; tools/sim.sh)
The program (gen/pool.py) does not depend on --kinds, --segs, --ring, --win: they are data.
Every start position t0 loads a random history of t0 positions, then runs `steps` passes at t0, t0 + 1, ..
--junk J: before the first pass it remembers the position, runs J passes of junk and goes back to it (f_init); before every later one it runs J passes of junk and lets the pass itself go back J positions. The
results must not change.
--walk B: the passes do not simply follow each other: one in four is told to go back by 1 .. B positions, whose values it and the passes after it overwrite.
--empty --fills 3: the wafer's fill order at long contexts, with a history of zeros.
--low: from time to time a query points away from everything, so that all scores are near -63.2.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import pool as G                                       # noqa: E402
from models.muse.host.device import Device, log                             # noqa: E402
from models.muse.ref import pool_engine as ref, rope                        # noqa: E402

nums = lambda s: [tuple(int(v) for v in x.split(":")) for x in s.split(",")]
p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--kinds", default="wg")
p.add_argument("--segs", default="0:1:0:3:2,0:2:0:6:40")
p.add_argument("--ring", default="2:6:3")
p.add_argument("--win", type=int, default=30)
p.add_argument("--t0", default="0,40,133")
p.add_argument("--steps", type=int, default=2)
p.add_argument("--junk", type=int, default=0)
p.add_argument("--walk", type=int, default=0, metavar="B", help="one pass in four goes back by up to B positions before it starts; every pass is checked")
p.add_argument("--low", action="store_true")
p.add_argument("--kv", action="store_true", help="also read the owner pages' stored key and value after the last step (slow: thousands of words from single PEs; the later steps use them anyway)")
p.add_argument("--empty", action="store_true", help="the history is zeros and is not uploaded (nor are zeros: the arrays start so): for times at long contexts and large shapes. Use one t0 per position, in rising order")
p.add_argument("--fills", type=int, default=0, metavar="ROWS", help="the wafer's fill order for so many page rows (plan/fill_plan.py) instead of --segs, --ring, --win")
p.add_argument("--raw", help="write the PEs' time stamps of every step here (.npz): band row, and of the rows of slices 0, ns - 1 and the softmax PEs")
p.add_argument("--brief", action="store_true", help="long runs: the counters of all PEs are read after the last step only, no time stamps")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--seed", type=int, default=5)
p.add_argument("--trace", action="store_true")
a = p.parse_args()
assert not (a.junk and a.walk)
d = Path(a.dir)
J = json.loads((d / "plan.json").read_text())
plan, flip = G.plan_from_json(J), J["flip"]
s, R, PG, NH, NS, GR = plan.shape, plan.R, plan.PG, plan.nh, plan.ns, plan.groups
QC, NL, HD, D = s.qcols, len(a.kinds), 16 * NS, 16
if a.fills:
    from models.muse.plan.fill_plan import fills
    f = fills((a.fills,))[a.fills]
    fill = ref.Fill(a.kinds, f["segs"], f["ring"], f["win"])
    a.win = fill.win
else: fill = ref.Fill(a.kinds, nums(a.segs), nums(a.ring)[0], a.win)
assert "w" not in a.kinds or a.junk <= fill.RING - fill.win + 1, "the ring has lost what the pass after so much junk needs: at most RING - win + 1 passes"
assert fill.words <= plan.kvw and fill.rows <= R and fill.ranks <= PG and -(-fill.SF // ref.CM) <= plan.mc, (fill.words, plan.kvw, fill.rows, fill.ranks)
F32, F16, U32 = np.float32, np.float16, np.uint32
H = 1 + plan.height
Y = lambda y: H - 1 - y if flip else y                                      # y = 0 feeders, 1 band row, 2 .. the pool, whatever the orientation
y_of = lambda k, r: 1 + plan.y_of(k, r)
qk = 3.87 * (128 / HD) ** .5
dev = Device(d / "out", "sim", a.threads, a.trace)
rng = np.random.default_rng(a.seed)
BW = QC + 2
blocks = [(g, c, plan.band_x(g, c, 0)) for g, c in plan.slices]             # the PEs with symbols on the band row and above: BW columns from x on


def whole(sym, g, data):
    """data [pool rows, PG, words] to all pool PEs of group g, in one transfer: that is what several host channels can share"""
    dev.put(sym, data[::-1] if flip else data, g * PG, min(Y(2), Y(H - 1)), PG, H - 2)


def init(op):
    """f_init and a fence: launch() does not wait for the PEs, and the data of the next pass does not wait for the memcpy commands: read one word back from every PE that has a position."""
    dev.launch("f_init", op)
    for _, _, x in blocks: dev.get("ctl", x, Y(1), BW, 1, 1, U32)
    for g in range(GR): dev.get("ctl", g * PG, min(Y(2), Y(H - 1)), PG, H - 2, 1, U32)


inv_q = lambda c, e: rope.INV_FREQ[(8 * c + 4 * e + np.arange(4)) * (128 // HD)]               # a small head takes frequencies from the whole range
inv_k = lambda c: rope.INV_FREQ[(8 * c + np.arange(8)) * (128 // HD)]
fac = rng.uniform(.5, 1.5, (NL, GR, NS, 3)).astype(F32)                     # c[layer] of the q, k and v columns
raw, past = {}, []
res = dict(shape=J["shape"], R=R, PG=PG, kinds=a.kinds, segs=fill.segs, ring=fill.ring, win=a.win, junk=a.junk, flip=flip, runs=[])
try:
    for g, c, x in blocks:
        c32 = np.zeros((BW, 8 + G.NLM), F32)
        for u in range(QC): c32[u, :4] = inv_q(c, u & 1)
        c32[QC, :8] = inv_k(c)
        for u in range(BW): c32[u, 8:8 + NL] = fac[:, g, c, 0 if u < QC else u - QC + 1]
        dev.put("c32", c32, x, Y(1), BW, 1)
        dev.put("nl", np.full((BW, 1), NL, U32), x, Y(0), BW, 1)
    mask = int(fill.conf()[1])
    conf = np.ascontiguousarray(fill.conf()).view(U32)                      # the same for every PE: one column of them goes to the simulator, the rows pass it on
    for g in range(GR): dev.rt.memcpy_h2d_rowbcast(dev.rt.get_id("conf"), np.tile(conf, H - 2), g * PG, min(Y(2), Y(H - 1)), PG, H - 2, len(conf), **dev.kw)
    for t0 in (int(v) for v in a.t0.split(",")):
        T = t0 + a.steps
        if a.empty:                                                        # zeros, and what earlier passes of this run have left in the pages
            K, V = np.zeros((NL, GR, T, NS, D), F16), np.zeros((NL, GR, T, NS, D), F16)
            for u, kk, vv in past:
                for l, kind in enumerate(a.kinds):
                    w = u if kind == "g" else t0 - 1 - (t0 - 1 - u) % fill.RING                      # a ring's entry now stands for a later position
                    if 0 <= w < t0: K[l, :, w], V[l, :, w] = kk[l], vv[l]
        else:
            K = rng.normal(0, 1, (NL, GR, T, NS, D))
            K = (K / np.sqrt((K * K).mean((3, 4), keepdims=True))).astype(F16)
            V = (rng.normal(0, 1, (NL, GR, T, NS, D)) * rng.uniform(.5, 4, (NL, GR, 1, 1, 1))).astype(F16)
        kv = np.zeros((GR, R, PG, NS, 1 if a.empty else plan.kvw), F16)    # history into the pages
        for l, kind in enumerate(a.kinds):
            if not t0 or a.empty: break
            ka, va, sl = fill.layer_at(l)
            u = np.arange(0 if kind == "g" else max(0, t0 - fill.RING), t0)
            r, q, j = fill.place(u, kind)
            for g in range(GR):
                x = np.array([plan.rank[g].index(i) for i in range(fill.ranks)])[q]
                for i in range(D):
                    kv[g, r, x, :, ka + fill.key_at(l, j, i)] = K[l, g, u, :, i]
                    kv[g, r, x, :, va + j * D + i] = V[l, g, u, :, i]
        for g in range(GR):
            for k in range(R):
                for c in range(NS):
                    x = np.nonzero(kv[g, k, :, c].any(1))[0]                # (the columns between the first and the last page with something in it)
                    if len(x): dev.put("kv", kv[g, k, x[0]:x[-1] + 1, c], g * PG + int(x[0]), Y(y_of(k, plan.row_of(c))), int(x[-1] - x[0]) + 1, 1)
            whole("ctl", g, np.stack([np.stack([np.full(PG, t0), (y // plan.PR << 16) | np.array(plan.rank[g])], 1) for y in range(H - 2)]).astype(U32))
        for g, c, x in blocks: dev.put("ctl", np.stack([np.full(BW, t0), np.arange(BW) | NL << 8 | mask << 16], 1).astype(U32), x, Y(1), BW, 1)
        init(0)
        log(f"t0 = {t0}: history loaded")

        def feed(v):
            """v [GR, NS, BW, NL, 18] words -> [GR, NS, QC, NL, 8] f16"""
            for g, c, x in blocks: dev.put("vin", v[g, c], x, Y(0), BW, 1)
            dev.launch("f_run")
            o = np.zeros((GR, NS, QC, NL, 8), F16)
            for g, c, x in blocks: o[g, c] = dev.get("vout", x, Y(0), QC, 1, 4 * NL, F16)[0].reshape(QC, NL, 8)
            return o

        def record(sums, r, tag):
            v = np.zeros((GR, NS, BW, NL, 18), F32)
            v[..., 0] = r; v[..., 2:] = sums
            v = v.view(U32); v[..., 1] = tag
            return v
        t, top = t0 - 1, t0 - 1                                             # the last position, the highest one so far
        for n in range(a.steps):
            back = 0
            if a.walk and rng.random() < .25:                               # (a window layer's ring keeps what may be needed again as long as nobody goes more than RING - win behind the highest position)
                low = max(0, top - (fill.RING - fill.win) + 1)
                back = int(rng.integers(0, max(0, min(a.walk, t + 1 - low)) + 1))
            t += 1 - back
            top = max(top, t)
            sums = rng.normal(0, 1, (GR, NS, BW, NL, 16)).astype(F32)       # as the mid PEs have them: q in the order of Shape.q_dims, k of Shape.k_dims
            for l in range(NL):
                for g in range(GR):
                    if t > 0 and (n + l) % 2 == 1 and not a.empty:                           # every other step looks at one old position: a score near the largest possible, peaked weights
                        old = max(0, t - 1 - int(rng.integers(0, min(t, a.win - 2) + 1)))
                        for h in range(NH):
                            for c in range(NS):
                                for e in range(2):
                                    z = K[l, g, old, c, 8 * e:8 * e + 8].astype(F32) * (-1 if a.low and h % 2 else 1)
                                    if a.kinds[l] == "w":                  # (undo the rotation the band will apply)
                                        co, si = rope.cos_sin(t, inv_q(c, e))
                                        z = np.concatenate([z[:4] * co + z[4:] * si, z[4:] * co - z[:4] * si])
                                    sums[g, c, 2 * h + e, l, :8] = 2 * z + .05 * (h % 3) * sums[g, c, 2 * h + e, l, :8]
            r = F32(rng.uniform(.5, 1.5))
            if a.junk:
                if n == 0: init(2)
                for i in range(a.junk): feed(record(rng.normal(0, 1, sums.shape).astype(F32), F32(1), t + i))
                if n == 0: init(3)
            out = feed(record(sums, r, t | (((a.junk if n else 0) + back) << 18) | int(rng.integers(0, 256)) << 24))
            rec = dict(t=t, back=back, bad_o=0, bad_kv=0, max_rel_err=0.0, y=[99.0, -99.0], cycles=[])
            info, mem = {}, {}
            for l, kind in enumerate(a.kinds):
                inv = (lambda f: f) if kind == "w" else (lambda f: None)
                for g in range(GR):
                    q, ssq, ssk = np.zeros((NS, D, NH), F16), np.zeros((NS, 2, NH), F32), np.zeros(NS, F32)
                    for c in range(NS):
                        f = fac[l, g, c]
                        for u in range(QC): q[c, 8 * (u & 1):8 * (u & 1) + 8, u >> 1], ssq[c, u & 1, u >> 1] = ref.band_in("q", sums[g, c, u, l, :8], r, f[0], t, inv(inv_q(c, u & 1)))
                        K[l, g, t, c], ssk[c] = ref.band_in("k", sums[g, c, QC, l], r, f[1], t, inv(inv_k(c)))
                        V[l, g, t, c] = ref.band_in("v", sums[g, c, QC + 1, l], r, f[2], t)[0]
                    o, lt = ref.step(plan, fill, g, kind, t, q, ssq, K[l, g], V[l, g], ssk, info)
                    ex, y = ref.exact(fill, kind, t, q, K[l, g], V[l, g], qk)
                    got = out[g, :, :, l].reshape(NS, NH, 16).transpose(0, 2, 1)
                    bad = got.view(np.uint16) != o.view(np.uint16)
                    rec["bad_o"] += int(bad.sum())
                    if bad.any() and "where" not in rec:
                        rec["where"] = dict(layer=l, kind=kind, group=g, per_slice=bad.sum((1, 2)).tolist(), per_head=bad.sum((0, 1)).tolist(), per_dim=bad.sum((0, 2)).tolist(), rel=float(np.abs(got.astype(float) - o).max() / np.abs(o).max()))
                    rec["y"] = [round(min(rec["y"][0], float(y.max(0).min())), 1), round(max(rec["y"][1], float(y.max())), 1)]
                    rec["max_rel_err"] = max(rec["max_rel_err"], float(np.abs(o - ex).max() / np.abs(ex).max()))
                    # what the owner page has stored
                    rr, rk_, j = (int(v) for v in fill.place(t, kind))
                    ka, va, sl = fill.layer_at(l)
                    if a.kv and n == a.steps - 1:
                        if (g, rr, rk_) not in mem: mem[g, rr, rk_] = np.stack([dev.get("kv", g * PG + plan.rank[g].index(rk_), Y(y_of(rr, plan.row_of(c))), 1, 1, plan.kvw // 2, F16)[0, 0] for c in range(NS)])
                        col = mem[g, rr, rk_]
                        rec["bad_kv"] += int((col[:, ka + np.array([int(fill.key_at(l, j, i)) for i in range(D)])].view(np.uint16) != K[l, g, t].view(np.uint16)).sum() + (col[:, va + j * D:va + j * D + D].view(np.uint16) != V[l, g, t].view(np.uint16)).sum())
            st = np.stack([dev.get("stats", x, Y(0), QC, 1, 2 * NL, U32)[0].astype(np.int64) for _, _, x in blocks])
            rec["cycles"] = [int(v) for v in np.max(st[..., 1::2] - st[..., ::2], (0, 1))]
            rec["rows"] = [fill.active(t, kind) for kind in a.kinds]
            rec["slots"] = [int((fill.table(t, kind)[0] >= 0).sum(2).max()) for kind in a.kinds]
            if not a.brief or n == a.steps - 1:
                count = lambda sym_x, y, w, h, i: int(dev.get("stats", sym_x, y, w, h, 8, U32)[..., i].sum())
                rec["l_bad"] = sum(count(x, Y(1), QC, 1, 4) for _, _, x in blocks)
                rec["t_bad"] = sum(count(x, Y(1), BW, 1, 5) for _, _, x in blocks) + sum(count(g * PG, min(Y(2), Y(H - 1)), PG, H - 2, 4) for g in range(GR))
            rec.update(k=[info["k_min"], info["k_max"]])
            if not a.brief:
                x0 = plan.page_x(0, 0)
                pg = [dev.get("stats", x0, Y(y_of(0, r)), 1, 1, 8, U32)[0, 0].astype(np.int64) for r in (0, plan.S_ROW)]
                bd = dev.get("stats", blocks[0][2], Y(1), 1, 1, 8, U32)[0, 0].astype(np.int64)
                rec["stages"] = dict(cache=[int(v) for v in np.diff(pg[0][:4])], softmax=[int(v) for v in np.diff(pg[1][:4])], band=[int(v) for v in np.diff(bd[:4])])
            if a.raw:                                                       # (TSC of every PE: they do not start together)
                rows = {"c0": plan.row_of(0), "c7": plan.row_of(NS - 1), "s": plan.S_ROW}
                raw[f"{t}"] = np.stack([dev.get("stats", x, Y(1), BW, 1, 8, U32)[0] for _, _, x in blocks])
                for k in range(R):
                    for q, r in rows.items(): raw[f"{t}/{k}/{q}"] = np.concatenate([dev.get("stats", g * PG, Y(y_of(k, r)), PG, 1, 8, U32)[0] for g in range(GR)])
                np.savez(a.raw, **raw)
            if a.empty: past.append((t, K[:, :, t].copy(), V[:, :, t].copy()))
            log(json.dumps(rec))
            res["runs"].append(rec)
finally: dev.stop()
res["exact"] = all(not any(x.get(k) for k in ("bad_o", "bad_kv", "t_bad", "l_bad")) for x in res["runs"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(dict(exact=res["exact"], runs=len(res["runs"]), bad=[[x["t"], *(x.get(k) for k in ("bad_o", "bad_kv", "t_bad", "l_bad"))] for x in res["runs"] if any(x.get(k) for k in ("bad_o", "bad_kv", "t_bad", "l_bad"))])))
sys.exit(not res["exact"])
