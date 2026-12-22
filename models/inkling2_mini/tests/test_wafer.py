#!/usr/bin/env cs_python
"""Regions, hand-offs, loop and junction of gen/wafer.py without the vocabulary: the host gives embeddings in waves and takes the bundles behind the last region, bit for bit against the twin.

Small, random layers, simulator or CS-3 (framework/tools/alcf_job.py adds --mode hw --artifact):
    python3 framework/tools/sim.py run w1 --build "models.inkling2_mini.gen.wafer --small --W 36 --H 8 --blocks m" --test "models/inkling2_mini/tests/test_wafer.py --waves 1,3,2" --seconds 3600
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.arith import F32, differ                                    # noqa: E402
from models.inkling2_mini.host.device import Device, log                                   # noqa: E402
from models.inkling2_mini.gen.wafer import plan_from_json                 # noqa: E402
from models.inkling2_mini.host.wafer import WaferOnDevice                 # noqa: E402
from models.inkling2_mini.tests.small_wafer import SmallWafer             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--waves", default="1,3"); p.add_argument("--threads", type=int, default=8); p.add_argument("--mode", choices=["sim", "hw"], default="sim"); p.add_argument("--artifact")
p.add_argument("--trace", action="store_true"); p.add_argument("--no-ref", action="store_true"); p.add_argument("--polls", type=int, default=3000)
a = p.parse_args()
d = Path(a.dir)
w = plan_from_json(json.loads((d / "plan.json").read_text()))
m, rng = SmallWafer(w), np.random.default_rng(5)
dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace)
wf, ok, pos, t0 = WaferOnDevice(dev, w), True, 0, None
try:
    m.load(wf.regions)
    wf.start()
    log("loaded")
    for n in (int(v) for v in a.waves.split(",")):
        h = rng.normal(0, 1, (n, w.p0.D)).astype(F32)
        got = wf.wave(h, pos, a.polls)
        if got is None: sys.exit("STALL")
        if not a.no_ref:
            bad = [differ(got[i], S) + int((wf.tags[:, i] != tag).sum()) for i, (S, tag) in enumerate(m.wave(h, pos))]
            ok &= not any(bad)
            log(f"wave of {n} at position {pos}: differing values {bad}")
        log(f"cycles between the positions {[(b - a) & 0xFFFFFFFF for a, b in zip(wf.times, wf.times[1:])]}")
        pos += n
finally: dev.stop()
print("EXACT" if ok else "DIFFERENT")
sys.exit(not ok)
