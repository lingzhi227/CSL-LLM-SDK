#!/usr/bin/env python3
"""A full-size region on the CS-3 (framework/tools/alcf_job.py adds --mode hw --artifact): bit-exact against the twin's results of tests/export_region.py, cycles per block and per stage.

    --dir hw/gemma4-region --data DIR [--free 200]          --free: after the compared positions, so many more passes on the last input, for the timing of a full window
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.region import plan_from_json                    # noqa: E402
from models.gemma4.host.device import Device, Region, log              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--data", required=True); p.add_argument("--cells", help="the weights from this file (default: data.npz)"); p.add_argument("--free", type=int, default=0)
p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
E = np.load(Path(a.data) / "expect.npz")
U32, F32 = np.uint32, np.float32
same = lambda u, v: int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())
dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads)
res = dict(passes=[])


def run(h):
    rg.put_stream("h", h.reshape(plan.H, 16))
    dev.launch("f_run")
    h_dev = rg.get_stream("h", 16).reshape(-1)
    st = rg.get_stream("stats", 8 + plan.NB, U32).astype(np.int64)
    ends, start = st[:, 8:8 + plan.NB], st[:, 0]
    dt = lambda x, y: int(np.median((x - y) & 0xFFFFFFFF))
    return h_dev, dict(pass_total=dt(ends[:, -1], start), per_block={f"{k}{b}": dt(ends[:, b], start if b == 0 else ends[:, b - 1]) for b, k in enumerate(plan.blocks)})


def stages(rg):
    """Cycles between the time stamps of one PE, median over the PEs of a role: the last feed-forward and the last attention block (csl/*.csl, `stats`)"""
    s = rg.stage_stamps()
    dt = lambda q, x, y: int(np.median((q[..., x].astype(np.int64) - q[..., y].astype(np.int64)) & 0xFFFFFFFF))
    c, sm, md, ro = s["cell"], s["stream"], s["mid"], s["router"]
    nb = 8 + plan.NB
    last = lambda k: max(b for b, q in enumerate(plan.blocks) if q == k)
    ff, at = last("m"), last("w")
    o = {"m: stream: start to r_pa in": dt(sm, 1, 8 + ff - 1), "m: router: first sums in to r_pa out": dt(ro, 1, 0), "m: router: first sums in to router's sums in": dt(ro, 2, 0),
         "m: router: router's sums in to first ids out": dt(ro, 3, 2), "m: router: first ids out to p out": dt(ro, 4, 3), "m: stream: r_pa in to first ids in": dt(sm, 2, 1),
         "m: cell: first ids in to A done": dt(c, 2, 1), "m: cell: last activations in to B done": dt(c, 4, 3), "m: mid: last sums in to packet out": dt(md, 4, 0),
         "m: stream: first ids in to totals in": dt(sm, 3, 2), "m: stream: totals in to factors in": dt(sm, 4, 3), "m: router: post sums in to factors out": dt(ro, 6, 5), "m: stream: factors in to end": dt(sm, 8 + ff, 4),
         "w: stream: start to totals in": dt(sm, 5, 8 + at - 1) if at else 0, "w: stream: totals in to end": dt(sm, 8 + at, 5), "w: cell: x in to A done": dt(c, 6, 5), "w: cell: A done to activations in": dt(c, 7, 6),
         "w: mid: to band to back": dt(md, 6, 5)}
    if "band" in s:
        b, ca, so = s["band"][s["slice_cols"]], s["cache"], s["softmax"]
        o.update({"w: band: sums in to result up": dt(b, 1, 0), "w: cache: packet in to scores done": dt(ca, 1, 0), "w: cache: scores done to weights in": dt(ca, 2, 1), "w: cache: weights in to sums done": dt(ca, 3, 2),
                  "w: softmax: factors in to scores in": dt(so, 1, 0), "w: softmax: scores in to weights out": dt(so, 2, 1)})
    return o


try:
    rg = Region(dev, plan)
    rg.load(np.load(a.cells or Path(a.data) / "data.npz"))
    rg.set_position(0)
    for t in range(len(E["h_in"])):
        h, cyc = run(E["h_in"][t])
        g = E["h_exact"][t]
        rec = dict(t=t, cycles=cyc, h_mismatches=same(h, E["h_out"][t]), from_exact=float(np.linalg.norm(h - g) / np.linalg.norm(g)))
        if rec["h_mismatches"]:
            tot = rg.get_stream("dbg", 32); rr = dev.get("dbg", plan.XC, plan.YC, 1, 1, 14)[0, 0]
            rec.update(total_mismatches=same(tot, E["total"][t]), ids=[int(v) for v in rr[2:4].view(np.uint8)], ids_twin=[int(v) for v in E["ids"][t]])
        res["passes"].append(rec)
        log(json.dumps(rec))
    for n in range(a.free):
        _, cyc = run(E["h_in"][-1])
        if n in (0, a.free - 1): log(json.dumps(dict(free=n, cycles=cyc))); res[f"free{n}"] = cyc
    res["stages"] = stages(rg)
    log(json.dumps(res["stages"]))
finally:
    dev.stop()
res["exact"] = all(r["h_mismatches"] == 0 for r in res["passes"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(dict(exact=res["exact"], passes=len(res["passes"]), last=res["passes"][-1]["cycles"], stages=res["stages"])))
