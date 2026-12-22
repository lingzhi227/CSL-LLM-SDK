#!/usr/bin/env cs_python
"""A region (MLP and attention blocks, KV pool), simulator or CS-3: bit-exact against ref/region_engine.py, cycles per block.

Simulator (repo root), a corner of real layers (tests/make_inputs.py), random hidden vectors and, with attention blocks, a random history at every --t0:
    cs_python models/deepseek_v2_lite/tests/test_region.py --dir build/am --inputs build/in-am.pkl --t0 0,40 --passes 2
CS-3 (framework/tools/alcf_job.py adds --mode hw --artifact), whole layers of the checkpoint:
    test_region.py --dir hw/deepseek_v2_lite-region1 --model MODEL --layer0 7 --real region1.npz --packed PACKED --t0 0,1000 --passes 3 --time-at 8000,32000,64000,131000,163000
--real: the hidden vectors and the pool's content of a real text (tests/export_region.py). --packed: the weights in the region's layout
(host/packed.py --region-plan), otherwise they are packed here. --time-at: cycles only, at positions beyond the text (its cache rows repeat).

Every pass reports, against the emulator: h after the last block; the first attention block's x and total, the first MLP block's r, ids, weights, sums and
packets; per attention layer the latents and rotary keys that the pages stored for this position (the first wrong one tells the first wrong layer).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.gen.region import CFG, X, plan_from_json             # noqa: E402
from models.deepseek_v2_lite.host import packed                                   # noqa: E402
from models.deepseek_v2_lite.host.device import Device, Region, log               # noqa: E402
from models.deepseek_v2_lite.ref import pool_engine, region_engine as ref         # noqa: E402
from models.deepseek_v2_lite.tests import make_inputs                             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--inputs", help="pickle of tests/make_inputs.py")
p.add_argument("--model", help="or: the checkpoint, with --layer0")
p.add_argument("--layer0", type=int, default=0)
p.add_argument("--real", help="npz of tests/export_region.py")
p.add_argument("--packed", help="directory of host/packed.py --region-plan")
p.add_argument("--t0", default="0", help="start positions, comma separated")
p.add_argument("--passes", type=int, default=2, help="positions from each start position on")
p.add_argument("--time-at", default="", help="more start positions, cycles only")
p.add_argument("--time-passes", type=int, default=2)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--scale", type=float, default=1.0, help="standard deviation of the random hidden vector")
p.add_argument("--no-ref", action="store_true", help="cycles only")
p.add_argument("--threads", type=int, default=8)
p.add_argument("--trace", action="store_true")
p.add_argument("--mode", choices=["sim", "hw"], default="sim")
p.add_argument("--artifact")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
need_ref = not a.no_ref and bool(a.t0)
blocks = None
if a.inputs:
    blocks = make_inputs.read(a.inputs)
elif need_ref or not a.packed:
    from models.deepseek_v2_lite.ref.checkpoint import Checkpoint
    blocks = packed.region_blocks(Checkpoint(a.model), plan, a.layer0)
    log(f"{len(blocks)} blocks read")
assert blocks is None or len(blocks) == plan.NB and all(b.H == plan.H for b in blocks)
attn = [b for b in blocks or () if isinstance(b, ref.AttnLayer)]
Z = np.load(a.real) if a.real else None
Z = {k: Z[k] for k in Z.files} if Z else None
assert Z is None or int(Z["first"]) == a.layer0
rng = np.random.default_rng(a.seed)
U32, F32 = np.uint32, np.float32
first_m = plan.blocks.find("m")


def history(t0, T):
    """The pool's content before position t0, one Cache per attention layer: the text's, or random (about normalised)."""
    s, n = plan.shape, min(t0, 1 << 30)
    if Z is not None:
        row = np.arange(n) % len(Z["tokens"])
        return [ref.Cache(plan, T, Z["N"][l][row], Z["K"][l][row]) for l in range(plan.NL)]
    return [ref.Cache(plan, T, rng.normal(0, .8, (n, ref.D * s.nl)).astype(np.float16), rng.normal(0, .8, (n, s.nr, ref.D)).astype(np.float16))
            for _ in range(plan.NL)]


def hidden(t):
    h = np.zeros(X * plan.H, F32)
    h[:plan.hidden] = Z["h"][t % len(Z["tokens"])] if Z is not None else rng.normal(0, a.scale, plan.hidden)
    return h


def differ(u, v):
    u, v = np.ascontiguousarray(u).astype(F32), np.ascontiguousarray(v).astype(F32)
    return int((u.view(U32) != v.view(U32)).sum())


def steps(s, i):
    """Cycles between successive stamps of the PEs' own clocks: [median, smallest, largest]."""
    s = s.reshape(-1, s.shape[-1]).astype(np.int64)
    v = [(s[:, y] - s[:, x]) & 0xFFFFFFFF for x, y in zip(i, i[1:])]
    return [[int(np.median(x)), int(x.min()), int(x.max())] for x in v]


def cycles(rg, t):
    st = rg.get_stream("stats", 8 + plan.NB, U32)
    c = steps(np.concatenate([st[:, :1], st[:, 8:]], 1), range(plan.NB + 1))
    out = dict(pass_total=sum(v[0] for v in c), blocks={f"{k}{b}": c[b] for b, k in enumerate(plan.blocks)})
    if plan.LM:
        mid = rg.get_row("stats", 8, plan.YC, U32)
        out["last_mlp"] = dict(router_ids_weights=steps(rg.get("stats", plan.XC, plan.YC, 1, 1, 8, U32), range(3)),
                               mid_factors=steps(mid, (2, 3))[0], mid_activations=steps(mid, (0, 1))[0])
        if plan.blocks[-1] == "m" and a.mode == "sim":
            out["last_mlp"]["cell_shared_wait_selected_reduce_b"] = steps(rg.get_cells("stats", 8), range(6))
    if plan.NL:
        q, s = plan.pool, plan.shape
        lat = [8 * g + u for g in range(s.nl) for u in range(ref.QU)]                  # mid and band PEs with queries of latents
        band = rg.get_row("stats", 8, plan.RH, U32)
        pg = lambda k, r: rg.get("stats", 0, plan.RH + q.y_of(k, r), q.PW, 1, 8, U32)
        out["last_attention"] = dict(mid_to_band_and_back=steps(rg.get_row("stats", 8, plan.YC, U32)[lat], (4, 5))[0], band=steps(band[lat], range(4)),
                                     cache_first_row=steps(pg(0, 0), range(4)), softmax_first_row=steps(pg(0, s.S_ROW), range(3)), l_out_of_range=int(band[:, 4].sum()))
    return out


def pages(rg, t):
    """What the pages hold for position t: N [layers, 14 nl], K [layers, nr, 14]."""
    q, s = plan.pool, plan.shape
    row, col, sl = (int(v) for v in pool_engine.place(q, t))
    v = []
    for g in range(s.slices):
        w = rg.get("kv", col, plan.RH + q.y_of(row, s.row(g)), 1, 1, q.NL * q.SF * ref.D // 2, np.float16)[0, 0]
        v.append(w.reshape(q.NL, q.SF, ref.D)[:, sl])
    v = np.stack(v, 1)
    return v[:, :s.nl].reshape(q.NL, -1), v[:, s.nl:]


def check(rg, t, h, h_dev, caches):
    e, recs = ref.run_region(plan, blocks, h, ref.bands(plan, attn, caches, t) if attn else ())
    bad = dict(h=differ(h_dev, e))
    if plan.prof:                                                                  # the steps in between (dbg) exist only in a build with time stamps
        dbg = rg.get_stream("dbg", 2 * X)
        bad.update(x=differ(dbg[:, X:], recs[0]["x"]), total=differ(dbg[:, :X], recs[0]["total"]))
    if plan.LM and plan.prof:
        mid = rg.get_row("dbg", 96, plan.YC)
        m = recs[first_m]
        rr = rg.get("dbg", plan.XC, plan.YC, 1, 1, 9)[0, 0]
        idb = [int(v) for v in rr[1:3].view(np.uint8)[:6]]
        bad.update(r=differ(rr[:1], [m["r"]]), p=differ(rr[3:9], m["p"]), ids=int(idb != [int(v) for v in m["ids"]]),
                   sums=differ(mid[:, :64], m["sums"]), packet=differ(mid[:, 64:], m["packet"]))
    if attn:
        N, K = pages(rg, t)
        bad.update(latents_per_layer=[differ(N[l], c.N[t]) for l, c in enumerate(caches)], keys_per_layer=[differ(K[l], c.K[t]) for l, c in enumerate(caches)])
    return bad, e


dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace)
res = dict(W=plan.W, H=plan.H, blocks=plan.blocks, R=plan.R, layer0=a.layer0, passes=[])


def save():
    bad = [v for q in res["passes"] for v in q.get("mismatches", {}).values()]
    res["exact"] = all(not any(v) if isinstance(v, list) else v == 0 for v in bad) if bad else None
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n")


try:
    rg = Region(dev, plan, blocks or [])
    if a.packed:
        packed.upload(rg, packed.Packed(a.packed, packed.region_key(plan, a.layer0)).region(0), log)
    else:
        rg.load()
    todo = [(int(t0), n, not a.no_ref) for t0 in a.t0.split(",") if t0 for n in range(a.passes)]
    todo += [(int(t0), n, False) for t0 in a.time_at.split(",") if t0 for n in range(a.time_passes)]
    for t0, n, with_ref in todo:
        t = t0 + n
        if n == 0:
            caches = history(t0, t0 + max(a.passes, a.time_passes))
            rg.set_position(t0, caches)
            log(f"position {t0} set")
        h = hidden(t)
        rg.put_stream("h", np.pad(h.reshape(plan.H, X), ((0, 0), (0, 1))))
        dev.launch("f_run")
        h_dev = rg.get_stream("h", X).reshape(-1)
        rec = dict(t=t, cycles=cycles(rg, t))
        log(json.dumps(rec))
        if with_ref:
            rec["mismatches"], e = check(rg, t, h, h_dev, caches)
            log(json.dumps(dict(t=t, mismatches=rec["mismatches"])))
        if Z is not None and t < len(Z["tokens"]):                                       # how far from the exact model with the exact weights?
            g, hin = Z["h_after"][t], Z["h"][t]
            rel = lambda v: round(float(np.linalg.norm(v[:2048] - g) / np.linalg.norm(g)), 5)
            rec["distance_from_golden"] = dict(wafer=rel(h_dev), no_blocks_at_all=rel(hin))
            if with_ref:
                rec["distance_from_golden"]["emulator"] = rel(e)
            log(json.dumps(rec["distance_from_golden"]))
        res["passes"].append(rec)
        save()
finally:
    dev.stop()
save()
print(json.dumps(res, indent=1))
