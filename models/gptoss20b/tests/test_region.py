#!/usr/bin/env cs_python
"""A region (MoE and attention blocks, KV pool), simulator or CS-3: bit-exact against ref/region_engine.py, cycles per block.

    cs_python models/gptoss20b/tests/test_region.py --dir build/wmfm-48x16 --inputs build/in-48x16.pkl --t0 0 --passes 2   (repo root)
    CS-3 (framework/tools/alcf_job.py adds --mode hw --artifact): --dir hw/region --model MODEL --layer0 0 --t0 0,1000
Every --t0 starts at that position, then runs --passes positions. With --real (tests/export_region.py, region 0 = layers 0..5 of
the model) the cache and the inputs are a real transcript's; beyond its length its rows repeat. Without it the cache and the
hidden vector are random, which is meant for small shapes: at full size random inputs leave the score range of real text.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gptoss20b.gen import pack                                # noqa: E402
from models.gptoss20b.gen.region import plan_from_json               # noqa: E402
from models.gptoss20b.host.device import Device, Region, log         # noqa: E402
from models.gptoss20b.ref import region_engine as ref                # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--inputs", help="pickle of tests/make_inputs.py")
p.add_argument("--model", help="or: the checkpoint, with --layer0")
p.add_argument("--layer0", type=int, default=0)
p.add_argument("--real", help="npz of tests/export_region.py")
p.add_argument("--t0", default="0")
p.add_argument("--passes", type=int, default=2)
p.add_argument("--no-ref", action="store_true", help="cycles only")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--trace", action="store_true")
p.add_argument("--mode", choices=["sim", "hw"], default="sim")
p.add_argument("--artifact")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
if a.inputs:
    blocks = [getattr(pack, n)(**v) for n, v in pickle.loads(Path(a.inputs).read_bytes())]
else:
    from models.gptoss20b.ref.checkpoint import Checkpoint
    from models.gptoss20b.tests.make_inputs import load_blocks
    blocks = load_blocks(Checkpoint(a.model), plan.blocks, a.layer0, plan.W, plan.H)
    log(f"{len(blocks)} blocks read")
assert len(blocks) == plan.NB
attn = [b for b in blocks if isinstance(b, pack.AttnLayer)]
Z = np.load(a.real) if a.real else None
rng = np.random.default_rng(11)
U32, F32 = np.uint32, np.float32
first_m = plan.blocks.find("m")


def differ(u, v):
    return int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())


dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace)
res = dict(W=plan.W, H=plan.H, blocks=plan.blocks, R=plan.R, passes=[])
try:
    rg = Region(dev, plan, blocks)
    rg.load()
    for t0 in (int(v) for v in a.t0.split(",")):
        T = t0 + a.passes
        if Z is not None:
            row = np.arange(T) % len(Z["tokens"])
            cache = [(Z["K"][l][row].copy(), Z["V"][l][row].copy()) for l in range(len(attn))]
            inputs = [Z["embed"][row[t]].astype(F32) for t in range(t0, T)]
        else:
            cache = [((rng.normal(0, 1.5, (T, L.groups, 64))).astype(np.float16), rng.normal(0, 2, (T, L.groups, 64)).astype(np.float16))
                     for L in attn]
            inputs = [rng.normal(0, 4.0, 8 * plan.H).astype(F32) for _ in range(a.passes)]
        rg.set_position(t0, cache)
        log(f"position {t0} set")
        for t in range(t0, T):
            h = inputs[t - t0]
            rg.put_stream("h", h.reshape(plan.H, 8))
            dev.launch("f_run")
            h_dev = rg.get_stream("h", 8).reshape(-1)
            dbg, st = rg.get_stream("dbg", 16), rg.get_stream("stats", 8 + plan.NB, U32)
            mid = rg.get_row("dbg", 96, plan.YC)
            ms = rg.get_row("stats", 8, plan.YC, U32).astype(np.int64)
            ends = st[:, 8:8 + plan.NB].astype(np.int64)
            start = st[:, 0].astype(np.int64)
            rec = dict(t=t, cycles=dict(pass_total=int(np.median(ends[:, -1] - start)),
                                        per_block={f"{k}{b}": int(np.median(ends[:, b] - (start if b == 0 else ends[:, b - 1])))
                                                   for b, k in enumerate(plan.blocks)}))
            if attn:
                q = [j for j, (kind, _) in enumerate(attn[0].roles(plan.W)) if kind == 0]
                rec["cycles"]["pool_round_trip_last"] = int(np.median(ms[q, 5] - ms[q, 4]))
            log(json.dumps(rec))
            if not a.no_ref:
                e, recs = ref.run_region(plan, blocks, h, t, cache)
                m = recs[first_m] if first_m >= 0 else None
                rec["mismatches"] = dict(x=differ(dbg[:, 8:], recs[0]["x"]), total=differ(dbg[:, :8], recs[0]["total"]), h=differ(h_dev, e))
                if m:
                    rr = dev.get("dbg", plan.XC, plan.YC, 1, 1, 6)[0, 0]
                    idw = int(rr[1:2].view(U32)[0])
                    rec["mismatches"].update(r=differ(rr[:1], [m["r"]]), p=differ(rr[2:6], m["p"]),
                                             ids=int([(idw >> (8 * k)) & 255 for k in range(4)] != [int(v) for v in m["ids"]]),
                                             sums=differ(mid[:, :64], m["sums"]), packet=differ(mid[:, 64:], m["packet"]))
                log(json.dumps(rec["mismatches"]))
            if Z is not None and t < len(Z["tokens"]):                  # the real text: how far from the exact model?
                g = Z["h_golden"][t]
                rel = lambda v: round(float(np.linalg.norm(v - g) / np.linalg.norm(g)), 5)
                rec["distance_from_golden"] = dict(wafer=rel(h_dev), torch_engine=rel(Z["h_engine"][t]), official=rel(Z["h_official"][t]))
                log(json.dumps(rec["distance_from_golden"]))
            res["passes"].append(rec)
finally:
    dev.stop()
res["exact"] = None if a.no_ref else all(v == 0 for q in res["passes"] for v in q["mismatches"].values())
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
