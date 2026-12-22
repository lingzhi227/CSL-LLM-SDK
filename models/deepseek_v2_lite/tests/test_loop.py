#!/usr/bin/env cs_python
"""Closed token loop on one region that holds a whole (small) model: the wafer generates by itself, the host only starts the turn
and polls the log. Token ids against the emulator's greedy generation, cycles per token from the driver's TSC stamps. Two conversations (f_init 0, 1);
--back: the second one's prompt again, with the position before its last token remembered (2) and gone back to (3).

    cs_python models/deepseek_v2_lite/tests/test_loop.py --dir build/loop --inputs build/in-loop.pkl --prompt 5,17,90,3 --new 6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.gen.region import plan_from_json                # noqa: E402
from models.deepseek_v2_lite.host.device import Device, Region, log          # noqa: E402
from models.deepseek_v2_lite.ref import region_engine as ref                 # noqa: E402
from models.deepseek_v2_lite.tests import make_inputs                        # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--inputs", required=True)
p.add_argument("--prompt", default="5,17,90,3")
p.add_argument("--new", type=int, default=6)
p.add_argument("--back", action="store_true", help="also remember a position and go back to it (f_init 2, 3)")
p.add_argument("--poll", type=float, default=0.5)
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
blocks = make_inputs.read(a.inputs)
V = blocks[0].w.shape[0]
dev = Device(d / "out", "sim", a.threads)
res = dict(blocks=plan.blocks, turns=[])
memo = {}


def want(prompt):
    k = tuple(prompt)
    if k not in memo:
        memo[k] = ref.generate([plan], [blocks], list(prompt), a.new)
    return memo[k]


def turn(prompt, max_new):
    """Run a turn to its end; token ids, stamps, cycles to the first one."""
    rg.start_turn(prompt, max_new)
    while True:
        n_res, n_gen, done, t0, *_ = rg.poll()
        if done:
            break
        time.sleep(a.poll)
    got, tsc = rg.tokens(0, n_gen)
    return got, [int(v) for v in np.diff(tsc) & 0xFFFFFFFF], int((tsc[0] - t0) & 0xFFFFFFFF)


def run(case, prompt, fed=0):
    """One turn whose first `fed` prompt tokens are in already."""
    got, step, first = turn(prompt[fed:], a.new)
    e, gaps = want(prompt)
    rec = dict(case=case, prompt=prompt, device=got, emulator=e, smallest_gap=min(gaps), cycles_per_token=step, first_token_cycles=first)
    log(json.dumps(rec))
    res["turns"].append(rec)


P0 = [int(v) % V for v in a.prompt.split(",")]
P1 = [(v + 7) % V for v in P0]
try:
    rg = Region(dev, plan, blocks)
    rg.load()
    rg.set_position(0)
    run("first conversation", P0)
    rg.init(1)
    run("second conversation", P1)
    if a.back:
        rg.init(1)
        turn(P1[:-1], 1)                                              # a turn of one token, which is dropped: the prompt is fed
        rg.init(2)
        run("remembered", P1, len(P1) - 1)
        rg.init(3)
        run("gone back", P1, len(P1) - 1)
        rg.init(3)
        run("gone back, another continuation", P1[:-1] + P0[:2], len(P1) - 1)
finally:
    dev.stop()
res["exact"] = all(t["device"] == t["emulator"] for t in res["turns"])
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
