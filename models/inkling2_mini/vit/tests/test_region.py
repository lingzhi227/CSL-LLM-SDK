#!/usr/bin/env cs_python
"""The encoder region alone, bit for bit against the twin, simulator, any weights, several images one after the other:

    python3 framework/tools/sim.py run enc-a --build "models.inkling2_mini.vit.gen" --test "models/inkling2_mini/vit/tests/test_region.py --images 1x1,2x1" --seconds 1200       images: rows x columns of tiles
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                 # noqa: E402
from models.inkling2_mini.vit import host, pack, shape                                       # noqa: E402
from models.inkling2_mini.vit.tests import Picture                                           # noqa: E402
from models.inkling2_mini.vit.twin import Twin                                               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--images", default="1x1,2x1"); p.add_argument("--threads", type=int, default=4); p.add_argument("--pause", type=float, default=.001); p.add_argument("--limit", type=float, default=600); p.add_argument("--trace", action="store_true"); p.add_argument("--core", action="store_true", help="write corefile.cs1 at the end (vit/tests/state.py reads it)")
a = p.parse_args()
d = Path(a.dir)
s = shape.named(json.loads((d / "plan.json").read_text())["shape"])
w = pack.random_weights(s)
twin, rng, ok = Twin(s, pack.packed(s, w, .5)), np.random.default_rng(1), True
dev = Device(d / "out", "sim", a.threads, a.trace, a.core)
try:
    e = host.OnDevice(dev, s); e.pause = a.pause
    e.load(w, .5)
    dev.launch("f_init", 0)
    log("loaded")
    for q in a.images.split(","):
        r, c = (int(v) for v in q.split("x"))
        x = Picture(s, r, c, rng)
        x.start(e)
        got, want = e.result(a.limit), x.twin(twin)
        bad = int((got != want).sum())
        ok &= bad == 0
        log(json.dumps(dict(image=q, tiles=r * c, values=got.size, differ=bad, largest_difference=float(np.abs(got.astype(np.float64) - want).max()), largest_value=float(np.abs(want).max()), cycles=e.cycles)))
finally:
    if a.core: dev.rt.dump_core("corefile.cs1")
    dev.stop()
print("EXACT" if ok else "DIFFERENT")
sys.exit(not ok)
