#!/usr/bin/env cs_python
"""A small wafer with the closed token loop in the simulator: feed-forward regions and the vocabulary strip, tokens against the twins.

    python3 framework/tools/sim.py run loop --node NODE --seconds 1500 --build "models.gemma4.gen.wafer --W 32 --H 8 --ex 8 --path 00w,01w,02w --blocks w=m --strip 8 --model SIM" \\
        --test "models/gemma4/tests/test_loop.py --inputs in/loop-32x8m.npz --new 4"
The inputs hold the blocks of all regions in order and the corner of the embedding (tests/make_inputs.py --blocks mmm --table 208).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.wafer import plan_from_json                 # noqa: E402
from models.gemma4.host.device import Device, Wafer, log           # noqa: E402
from models.gemma4.ref import region_engine as ref, strip_engine   # noqa: E402
from models.gemma4.tests.make_inputs import read_blocks            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--inputs", required=True); p.add_argument("--new", type=int, default=4); p.add_argument("--threads", type=int, default=16)
p.add_argument("--guesses", type=int, default=3)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
z = np.load(a.inputs)
blocks, at, per = read_blocks(a.inputs), 0, []
for q in plan.regions: per.append(blocks[at:at + q.NB]); at += q.NB
table, norm = z["table"][:plan.strip.tokens].copy(), z["norm"]
assert table.shape == (plan.strip.tokens, 16 * plan.H), "a larger corner of the embedding is needed"
table[-3:] = table[0]                                                # as if the vocabulary ended there


class Twin:
    def __init__(self): self.caches, self.t = [ref.empty_caches(b, 64) for b in per], 0

    def next(self, token):
        h = strip_engine.embed(table, token)
        for q, b, c in zip(plan.regions, per, self.caches): h, _ = ref.run_region(q, b, h, self.t, c)
        self.t += 1
        return h, strip_engine.next_token(plan.strip, table, strip_engine.head_input(h, norm))


dev = Device(d / "out", "sim", a.threads)
ok, out = True, []
try:
    w = Wafer(dev, plan)
    w.load(lambda r: per[r])
    w.load_strip(lambda lo, hi: table[lo:hi], norm)
    dev.launch("f_init", 0)
    w.strip.counters()                                                  # uploads run in the background: the first read waits for them
    tw = Twin()
    for prompt, guesses in (([17, 4], 0), ([25], a.guesses)):
        want, x = [], None
        for t in prompt: h, x = tw.next(t)
        want.append(int(x))
        while len(want) < a.new: h, x = tw.next(want[-1]); want.append(int(x))
        w.strip.start_turn(prompt, a.new, (), guesses)
        t0 = time.time()
        while not (c := w.strip.counters())[2]:
            if time.time() - t0 > 1800: log(f"no end: {c.tolist()}"); sys.exit(1)
            time.sleep(0.2)
        g = w.strip.read_log(int(c[1]))
        got = [int(v) for v in g[:, 0]]
        r = dict(prompt=prompt, guesses=guesses, want=want, got=got, fed_guesses=int(c[4]), right=int(c[5]), cycles=np.diff(g[:, 1].astype(np.int64)).tolist())
        if guesses == 0: r["hidden_differs"] = int((w.hidden()[-1].view(np.uint32) != h.view(np.uint32)).sum())
        ok &= got == want and r.get("hidden_differs", 0) == 0
        out.append(r); log(json.dumps(r))
finally: dev.stop()
print(json.dumps(dict(exact=bool(ok), turns=out)))
sys.exit(not ok)
