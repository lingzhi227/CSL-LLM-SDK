#!/usr/bin/env cs_python
"""A region, simulator or CS-3: bit-exact against ref/region_engine.py, cycles per block.

    cs_python models/gemma4/tests/test_region.py --dir build/moe-32x16 --inputs build/in-32x16.npz --passes 2          (repository root)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.region import plan_from_json                # noqa: E402
from models.gemma4.host.device import Device, Region, log          # noqa: E402
from models.gemma4.ref import region_engine as ref                 # noqa: E402
from models.gemma4.tests.make_inputs import read_blocks            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--inputs", required=True, help=".npz of tests/make_inputs.py")
p.add_argument("--passes", type=int, default=2, help="positions 0 .. passes - 1")
p.add_argument("--no-ref", action="store_true", help="cycles only")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--trace", action="store_true")
p.add_argument("--mode", choices=["sim", "hw"], default="sim")
p.add_argument("--artifact")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
blocks = read_blocks(a.inputs)
assert len(blocks) == plan.NB
rng = np.random.default_rng(11)
U32, F32 = np.uint32, np.float32


def differ(u, v): return int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())


dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace)
res = dict(W=plan.W, H=plan.H, blocks=plan.blocks, passes=[])
try:
    rg = Region(dev, plan, blocks)
    rg.load()
    rg.set_position(0)
    caches = ref.empty_caches(blocks, a.passes)
    for t in range(a.passes):
        h = rng.normal(0, 2.0, 16 * plan.H).astype(F32)
        rg.put_stream("h", h.reshape(plan.H, 16))
        log(f"pass {t}")
        dev.launch("f_run")
        h_dev = rg.get_stream("h", 16).reshape(-1)
        st = rg.get_stream("stats", 8 + plan.NB, U32).astype(np.int64)
        ends, start = st[:, 8:8 + plan.NB], st[:, 0]
        rec = dict(t=t, cycles=dict(pass_total=int(np.median(ends[:, -1] - start)),
                                    per_block={f"{k}{b}": int(np.median(ends[:, b] - (start if b == 0 else ends[:, b - 1]))) for b, k in enumerate(plan.blocks)}))
        log(json.dumps(rec))
        if not a.no_ref:
            e, recs = ref.run_region(plan, blocks, h, t, caches)
            m = recs[-1]                                                     # the last feed-forward block's records
            total = rg.get_stream("dbg", 32)
            mid = rg.get_row("dbg", 144, plan.YC)
            rr = dev.get("dbg", plan.XC, plan.YC, 1, 1, 14)[0, 0]
            z = dev.get("z", plan.XC, plan.YC, 1, 1, 128)[0, 0]
            ids = rr[2:4].view(np.uint8)
            fill = np.ones((plan.W, 3, 4, 8), bool); fill[:, 0, 3] = False          # the filler slice's sums are not compared: nobody uses them
            f = fill.reshape(plan.W, 96)
            rec["mismatches"] = dict(z=differ(z, m["z"]), ids=int((ids != m["ids"]).sum()), r_pa=differ(rr[:1], [m["r_pa"]]), r=differ(rr[1:2], [m["r"]]), p=differ(rr[4:12], m["p"]),
                                     sums=differ(mid[:, :96][f] / 1, (m["sums"] * m["r"])[f]), act=differ(mid[:, 96:], m["act"]), total=differ(total, m["total"]),
                                     c=differ(rr[12:14], [m["cu"], m["cv"]]), h=differ(h_dev, e))
            log(json.dumps(rec["mismatches"]))
        res["passes"].append(rec)
    s = rg.stage_stamps()
    d32 = lambda x, y: int(np.median((x.astype(np.int64) - y.astype(np.int64)) & 0xFFFFFFFF))
    c, sm, md, ro = s["cell"], s["stream"], s["mid"], s["router"].astype(np.int64)
    res["stages"] = dict(cell_A_after_ids=d32(c[..., 2], c[..., 1]), cell_B=d32(c[..., 4], c[..., 3]), stream_to_rpa=d32(sm[:, 1], sm[:, 8 + plan.NB - 2] if plan.NB > 1 else sm[:, 0]),
                         stream_rpa_to_ids=d32(sm[:, 2], sm[:, 1]), stream_ids_to_totals=d32(sm[:, 3], sm[:, 2]), stream_totals_to_factors=d32(sm[:, 4], sm[:, 3]),
                         mid_sums_to_packet=d32(md[:, 4], md[:, 0]), router_sums_to_ids=int((ro[3] - ro[2]) & 0xFFFFFFFF), router_rpa=int((ro[1] - ro[0]) & 0xFFFFFFFF),
                         router_first_sums_to_gathered=int((ro[2] - ro[0]) & 0xFFFFFFFF), router_ids_to_p=int((ro[4] - ro[3]) & 0xFFFFFFFF), router_post=int((ro[6] - ro[5]) & 0xFFFFFFFF))
finally:
    dev.stop()
res["exact"] = None if a.no_ref else all(v == 0 for q in res["passes"] for v in q["mismatches"].values())
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
