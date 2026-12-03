#!/usr/bin/env cs_python
"""Closed token loop on one region that holds a whole (small) model: the wafer generates by itself, the host only starts the turn
and polls the log. Token ids against the emulator's greedy generation, cycles per token from the driver's TSC stamps.

    cs_python models/gptoss20b/tests/test_loop.py --dir build/loop-48x16 --inputs build/in-loop.pkl --prompt 5,17,900,3 --new 6
"""
import argparse
import json
import pickle
import sys
import time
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
p.add_argument("--inputs", required=True)
p.add_argument("--prompt", default="5,17,900,3")
p.add_argument("--new", type=int, default=6)
p.add_argument("--turns", type=int, default=2, help="each from position 0 (the reset between conversations)")
p.add_argument("--threads", type=int, default=16)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
blocks = [getattr(pack, n)(**v) for n, v in pickle.loads(Path(a.inputs).read_bytes())]
dev = Device(d / "out", "sim", a.threads)
res = dict(blocks=plan.blocks, turns=[])
try:
    rg = Region(dev, plan, blocks)
    rg.load()
    for k in range(a.turns):
        prompt = [(int(v) + 7 * k) % (plan.W * plan.vc) for v in a.prompt.split(",")]
        want, gaps = ref.generate(plan, blocks, prompt, a.new)
        rg.set_position(0)
        rg.start_turn(prompt, a.new)
        for _ in range(400):
            n_res, n_gen, done, t0, *_ = rg.poll()
            if done:
                break
            time.sleep(0.05)
        got, tsc = rg.tokens(0, a.new)
        step = np.diff(tsc) & 0xFFFFFFFF
        rec = dict(prompt=prompt, device=got, emulator=want, results=n_res, done=done, smallest_gap=min(gaps),
                   cycles_per_token=[int(v) for v in step], first_token_cycles=int((tsc[0] - t0) & 0xFFFFFFFF))
        log(json.dumps(rec))
        res["turns"].append(rec)
finally:
    dev.stop()
res["exact"] = all(t["device"] == t["emulator"] for t in res["turns"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
