#!/usr/bin/env cs_python
"""Cycles of the vocabulary strip's PEs at their production size, 172 tokens x 48 values of both tables, in the simulator. The tables stay zero (to write them would take longer than everything else, and cycles do not depend on them),
so every answer is token 0. Differences are taken on one PE each: the PEs' clocks do not start together.

    python3 framework/tools/sim.py run voc-c --build "models.inkling2_mini.gen.vocab --nt 172 --height 60 --yd 30 --look 4:6:2" --test "models/inkling2_mini/tests/time_vocab.py" --seconds 3000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                 # noqa: E402
from models.inkling2_mini.gen.vocab import from_json                    # noqa: E402
from models.inkling2_mini.host import engine                            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=4); p.add_argument("--new", type=int, default=3); p.add_argument("--limit", type=float, default=2000)
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
v, ye = from_json(j["plan"]), j["echo"]
U32 = np.uint32
dev = Device(d / "out", "sim", a.threads)
try:
    s = engine.Strip(dev, v)
    s.load(None, None, np.ones(v.hidden), 1.0, v.tokens)
    c = np.zeros((v.H + 1, 3), U32); c[v.YC, 2] = 1
    dev.put("ctl", c[::v.entry.step], 0, ye, v.H + 1, 1)
    dev.launch("f_init", 0)
    log("loaded")
    o = {}
    for gm in (0, 7):
        s.start_turn([0], a.new if gm == 0 else 11, 0 if gm == 0 else a.new, (engine.NONE,) * 2, guesses=gm)
        c = s.wait(.2, a.limit)
        g = s.read_log(int(c[engine.NEW]))
        o[f"tokens, {gm} guesses"] = dict(first=int(g[0, 3]) - int(c[engine.START]), between=np.diff(g[:, 3].astype(np.int64)).tolist(), waves=int(c[engine.WAVES]), guesses=int(c[engine.GUESSES]), right=int(c[engine.RIGHT]), same=not g[:, 0].any())
        log(json.dumps(o))
    t = np.concatenate([dev.get("stats", v.x0, y, v.TC, n, 6, U32) for y, n in engine.runs(v.rows)]).astype(np.int64)
    k = np.concatenate([dev.get("stats", v.XP, y, 1, n, 5, U32)[:, 0] for y, n in engine.runs(v.rows)]).astype(np.int64)
    span = lambda x: [int(x.min()), int(x.max())]
    o["table PE: head packet in to sums made"] = span(t[..., 1] - t[..., 0])
    o["table PE: token in to its values gone"] = span(t[..., 3] - t[..., 2])
    o["pick PE: sums in to own best"] = span(k[:, 1] - k[:, 0])
    near = [v.rows.index(v.yd - 1), v.rows.index(v.yd + 1)]
    o["pick PE next to the driver: own best to sent, after the whole arm"] = [int(k[i, 2] - k[i, 1]) for i in near]
    o["rows per arm"] = [v.arm_len(0), v.arm_len(1)]
finally: dev.stop()
print(json.dumps(o, indent=1))
