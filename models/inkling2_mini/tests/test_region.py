#!/usr/bin/env cs_python
"""A region alone: bit for bit against ref/region_engine.py, cycles per block and per stage. With attention blocks: stubs instead of the band.

Simulator, small shapes, random layers:
    python3 framework/tools/sim.py run r1 --build "models.inkling2_mini.gen.region --W 36 --H 16 --blocks am --ex 16 --gates" --test "models/inkling2_mini/tests/test_region.py --ctl 1,1 --visits 0:0,0:1,1:2" --seconds 1800

CS-3, production size, the checkpoint's layers (framework/tools/alcf_job.py adds --mode hw --artifact):
    ... --test "models/inkling2_mini/tests/test_region.py --dir hw/inkling2_mini-region --model MODEL_DIR --layers 6,7 --visits 0:0,0:1,1:1 --stages"

--ctl: control word per block (csl/stream.csl); --visits: position:pass of every visit, an s behind it: the tag asks for a snapshot, a b: go back to it (docs/pool.md, the way back; --no-back leaves that bit out: the visits after it must then differ); --old-fill: random keys, values and factors in all slots of the old pool, so that a visit at a far position has a full one;
--old-check: after every visit, what the old pool has kept of it
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.arith import F32, differ                                    # noqa: E402
from models.inkling2_mini.host.device import Device, log                                   # noqa: E402
from models.inkling2_mini.gen.region import plan_from_json                # noqa: E402
from models.inkling2_mini.host.engine import BACK, SNAPSHOT               # noqa: E402
from models.inkling2_mini.host.region import RegionOnDevice               # noqa: E402
from models.inkling2_mini.ref import region_engine as ref                 # noqa: E402
from models.inkling2_mini.tests import make_region                        # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--ctl", default=""); p.add_argument("--visits", default="0:0"); p.add_argument("--threads", type=int, default=6); p.add_argument("--trace", action="store_true"); p.add_argument("--stages", action="store_true")
p.add_argument("--mode", choices=["sim", "hw"], default="sim"); p.add_argument("--artifact"); p.add_argument("--model"); p.add_argument("--layers", default="6,7"); p.add_argument("--old-fill", action="store_true"); p.add_argument("--old-check", action="store_true"); p.add_argument("--no-ref", action="store_true", help="cycles only"); p.add_argument("--no-back", action="store_true")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
if a.model:
    from models.inkling2_mini.gen import real
    from models.inkling2_mini.ref.checkpoint import Checkpoint
    ck, layers = Checkpoint(a.model), [int(v) for v in a.layers.split(",")]
    log("reading the layers")
    pairs = [(real.corner(real.attention(ck, l), plan), real.corner(real.experts(ck, l), plan), real.scales(l), real.control(l)) for l in layers]
    blocks, scs, ctl, n = [], [], [], dict(a=0, m=0)
    for b in plan.blocks:
        L = pairs[n[b]]; n[b] += 1
        blocks.append(L[0] if b == "a" else L[1]); scs.append(replace(L[2], att=2. ** 6) if b == "a" and not plan.pool else L[2]); ctl.append(L[3][0 if b == "a" else 1])          # (the stub sends sums back as they are: they have to stay inside f16)
else:
    blocks, scs = make_region.make(plan)
    ctl = [1] * plan.NB
if a.ctl: ctl = [int(v, 0) for v in a.ctl.split(",")]
rng = np.random.default_rng(11)
last = rng.normal(0, 1, plan.D).astype(F32) if ctl[-1] & 128 else None
dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace)
res, hists = [], {}
band = ref.Band(plan, blocks, scs) if plan.pool else ref.stub_band
kept = {}


def state(ps, new=None):
    """what the twin's convolutions and ring hold of pass ps: a copy of all of it, or `new` in its place"""
    sites, apps = [ps * plan.NB + b for b in range(plan.NB)], slice(ps * band.LA, (ps + 1) * band.LA)
    if new is None: return [dict(hists.get(i, {})) for i in sites], [[x[apps].copy() for x in (h.raw, h.K, h.V, h.fk, h.fv)] for h in band.heads]
    for i, d in zip(sites, new[0]): hists[i] = dict(d)
    for h, xs in zip(band.heads, new[1]):
        for x, y in zip((h.raw, h.K, h.V, h.fk, h.fv), xs): x[apps] = y


def cycles(ends, begin):
    """per block, median over the stream PEs (the first block contains the launch's way to them)"""
    d32 = lambda x: int(np.median(x & 0xFFFFFFFF))
    return dict(total=d32(ends[:, -1] - begin), **{f"{k}{b}": d32(ends[:, b] - (begin if b == 0 else ends[:, b - 1])) for b, k in enumerate(plan.blocks)})


def stages(rg, st):
    """cycles between the time stamps of one PE, median over the PEs of a role, last expert and last attention block (csl/*.csl `stats`)"""
    d32 = lambda q, x, y: int(np.median((q[..., x].astype(np.int64) - q[..., y].astype(np.int64)) & 0xFFFFFFFF))
    cell, mid, root = rg.get_cells("stats", 10), rg.get_line("stats", 8, plan.YC, np.uint32), rg.get("stats", plan.XC, plan.YC, 1, 1, 8, np.uint32)
    rt = [j for j in range(plan.W) if plan.side(j)]
    o, nb = {}, 8 + plan.NB - 1
    prev = nb - 1 if plan.NB > 1 else 0
    o["stream, last block: start to record"] = d32(st, 1, prev); o["record to ids"] = d32(st, 3, 1); o["record to totals"] = d32(st, 4, 1); o["totals to end"] = d32(st, nb, 4); o["root: sums to records"] = d32(root, 1, 0)
    if plan.LM:
        o |= {"root: records to scores": d32(root, 2, 1), "root: scores to ids": d32(root, 3, 2), "root: ids to p": d32(root, 4, 3), "cell: P to x": d32(cell, 1, 0), "cell: x to ids": d32(cell, 2, 1), "cell: ids to sums": d32(cell, 3, 2),
              "cell: sums to activations in": d32(cell, 4, 3), "cell: B": d32(cell, 5, 4), "mid: scores out to p in": d32(mid[rt], 1, 0), "mid: p in to sums in": d32(mid, 2, 1), "mid: sums in to activations out": d32(mid, 3, 2)}
    if plan.LA: o |= {"cell, attention: A": d32(cell, 7, 6), "sums to o in": d32(cell, 8, 7), "B of o": d32(cell, 9, 8), "mid: first arm in to o from the band": d32(mid, 5, 4)}
    return o


try:
    rg = RegionOnDevice(dev, plan)
    rg.load(blocks, scs, ctl, last=last)
    if a.old_fill:
        for h in band.heads: h.fill_old(rng)
        rg.load_old(band.heads)
    dev.launch("f_init", 0)
    log("loaded")
    for v in a.visits.split(","):
        pos, ps = (int(t) for t in v.rstrip("sb").split(":"))
        S, G, tag = make_region.bundle(plan, rng, 2, ps, pos)
        if v[-1] == "s": kept[ps] = state(ps); tag |= SNAPSHOT
        if v[-1] == "b": state(ps, kept[ps]); tag |= 0 if a.no_back else BACK
        rg.put_bundle(S, G, tag)
        dev.launch("f_run")
        Sd, Gd, td = rg.get_bundle()
        st = rg.get_stream("stats", 8 + plan.NB, np.uint32).astype(np.int64)
        ends, begin = st[:, 8:8 + plan.NB], st[:, 0]
        if a.stages: log("stages " + json.dumps(stages(rg, st)))
        if a.no_ref:
            rec = dict(visit=v, cycles=cycles(ends, begin), mismatches={}); log(json.dumps(rec)); res.append(rec)
            continue
        e, Ge, te, recs = ref.visit(plan, blocks, scs, ctl, S, tag, G, hists, band, last)
        bad = dict(S=differ(Sd, e), G=differ(Gd, Ge), tag=int(td != te))
        r, L = recs[-1], blocks[-1]
        rd = rg.get("dbg", plan.XC, plan.YC, 1, 1, 50)[0, 0]
        n = len(r["C"])
        bad.update(C=differ(rd[:8 * n].reshape(n, 8)[:, :6], r["C"][:, :6]), ru=differ(rd[30:30 + n], r["ru"]), rx=differ(rd[36:37], [r["rx"]]))
        if plan.gates and ps: bad.update(M=differ(rd[24:24 + 2 * len(r["M"])], r["M"].reshape(-1)), rm=differ(rd[33:33 + len(r["rm"])], r["rm"]))
        sd = rg.get_stream("dbg", 64)
        bad.update(x=differ(sd[:, :16 * len(r["x"])], r["x"].transpose(1, 0, 2).reshape(plan.H, -1).astype(F32)), total=differ(sd[:, 48:], r["total"]))
        if plan.blocks[-1] == "m":
            md = rg.get_line("dbg", 101, plan.YC)
            js = [j for j in range(plan.W) if plan.side(j)]
            bad.update(ids=int((rd[37:39].view(np.uint8) != r["ids"]).sum()), p=differ(rd[39:47], r["p"]), score=differ(md[js, 96:100], np.stack([r["score"][plan.router_experts(j):][:4] for j in js])),
                       sums=differ(md[:, :64], r["sums"]), act=differ(md[:, 64:96], r["act"].reshape(plan.W, 32).astype(F32)))
            if "z" in r: bad["z"] = differ(md[:, 100], r["z"])
        if a.old_check: log(f"kept by the old pool, what differs: {json.dumps(rg.old_differs(band.heads, pos, ps))[:3000]}")
        rec = dict(visit=v, cycles=cycles(ends, begin), mismatches=bad)
        log(json.dumps(rec)); res.append(rec)
finally: dev.stop()
ok = all(v == 0 for r in res for v in r["mismatches"].values())
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print("EXACT" if ok else "DIFFERENT")
sys.exit(not ok)
