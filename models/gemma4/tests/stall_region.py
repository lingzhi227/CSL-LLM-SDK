#!/usr/bin/env cs_python
"""Where does a region stand still? Simulator only: runs --good passes, starts one more without waiting for it, lets it run for --sleep seconds (the simulator notices a deadlock after about 120,000 cycles), and prints the state variables of
every role, grouped by value.

    cs_python models/gemma4/tests/stall_region.py --dir build/mm-32x16 --inputs build/in/in-32x16e16.npz --good 1 --sleep 20
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.region import plan_from_json                # noqa: E402
from models.gemma4.host.device import Device, Region, log          # noqa: E402
from models.gemma4.tests.make_inputs import read_blocks            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--inputs", required=True)
p.add_argument("--good", type=int, default=1); p.add_argument("--sleep", type=float, default=20); p.add_argument("--threads", type=int, default=16)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
dev = Device(d / "out", "sim", a.threads)
rg = Region(dev, plan, read_blocks(a.inputs))
rg.load()
dev.launch("f_init", 0)
rng = np.random.default_rng(11)
for t in range(a.good + 1):
    rg.put_stream("h", rng.normal(0, 2.0, 16 * plan.H).astype(np.float32).reshape(plan.H, 16))
    dev.launch("f_run")
    if t < a.good: log(f"pass {t}: h[0] {rg.get_stream('h', 16)[0, :2]}")
log(f"pass {a.good} launched, waiting {a.sleep} s")
time.sleep(a.sleep)
try: dev.stop()                                                      # returns when the simulator has given up (about 120,000 cycles without movement)
except Exception as e: log(f"stop: {e}")                             # pylint: disable=broad-except
from cerebras.sdk.debug.debug_util import debug_util                 # pylint: disable=import-error,no-name-in-module
u = debug_util(str(d / "out"))
ROLES = dict(router=([(plan.XC, plan.YC)], dict(b="u2", m="u2", sums="u2", sides="u2", have_r="u2", r_ready="u2", r_out="u2", r_busy="u2", q_ready="u2", q_out="u2", q_busy="u2", **{"rc.credit": "i4", "stats": "u4"})),
             stream=([(plan.XC, y) for y in plan.cell_y], dict(b="u2", recs="u2", rows="u2", rows_out="u2", row_busy="u2", sums_busy="u2", sums_held="u2", ended="u2", at_m="u2", **{"rc.credit": "i4"})),
             mid=([(x, plan.YC) for x in plan.cell_x], dict(b="u2", have_r="u2", have_p="u2", have_sums="u2", have_other="u2", act_ready="u2", act_out="u2", ga_busy="u2", ended="u2", **{"rc.credit": "i4"})),
             cell=([(x, y) for x in plan.cell_x for y in plan.cell_y], dict(b="u2", part="u2", at_m="u2", lm="u2", rt_busy="u2", held="u2", **{"rc.credit": "i4"})))
for role, (pes, syms) in ROLES.items():
    state = collections.defaultdict(list)
    for x, y in pes:
        v = []
        for s, ty in syms.items():
            try: v.append(int(np.ravel(u.get_symbol(x + 4, y + 1, s, np.dtype(ty)))[0]))
            except Exception as e: v.append(str(e)[:20])              # pylint: disable=broad-except
        state[tuple(v)].append((x, y))
    print(role, list(syms))
    for v, q in sorted(state.items(), key=lambda kv: -len(kv[1])): print("   ", v, len(q), "PEs, e.g.", q[:4])
sys.stdout.flush()
import os                                                            # pylint: disable=wrong-import-position
os._exit(0)
