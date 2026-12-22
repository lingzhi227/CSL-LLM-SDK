#!/usr/bin/env cs_python
"""A small wafer in the simulator: the hidden vector goes through all regions, bit-exact against the twins one after the other, also with the next position fed while the last is under way.

    cs_python models/gemma4/tests/test_wafer.py --dir build/p --inputs in/ring.npz --passes 3
The inputs hold the blocks of all regions in order (tests/make_inputs.py --blocks wmwmwmwm).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.wafer import plan_from_json                 # noqa: E402
from models.gemma4.host.device import Device, Wafer, log           # noqa: E402
from models.gemma4.ref import region_engine as ref                 # noqa: E402
from models.gemma4.tests.make_inputs import read_blocks            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--inputs", required=True); p.add_argument("--passes", type=int, default=3); p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
blocks, at = read_blocks(a.inputs), 0
per = []
for q in plan.regions: per.append(blocks[at:at + q.NB]); at += q.NB
assert at == len(blocks)
U32, F32 = np.uint32, np.float32
rng = np.random.default_rng(3)
caches = [ref.empty_caches(b, a.passes) for b in per]
dev = Device(d / "out", "sim", a.threads)
res = []
try:
    w = Wafer(dev, plan)
    w.load(lambda r: per[r])
    w.set_position(0)
    for t in range(a.passes):
        h = rng.normal(0, 2.0, 16 * plan.H).astype(F32)
        out, cyc = w.run(h)
        e = h
        for q, b, c in zip(plan.regions, per, caches): e, _ = ref.run_region(q, b, e, t, c)
        m = int((out.view(U32) != e.view(U32)).sum())
        res.append(dict(t=t, mismatches=m, cycles=cyc))
        log(json.dumps(res[-1]))
finally:
    dev.stop()
print(json.dumps(dict(exact=all(r["mismatches"] == 0 for r in res), passes=res)))
