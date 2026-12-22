#!/usr/bin/env python3
"""The hidden vector behind every region at chosen positions, read from the wafer: where does a difference from golden begin?

    python models/muse/tests/probe_hidden.py --artifact A --dir hw/muse --data DIR --prompts prompts.json --at math:97,json:126 --around 1 --out probe.npz
For generated token k of a text (0-based, as in out.json) the wafer reads prompt + the wafer's or golden's first k tokens; the last position fed is the one that makes token k, and the stream PEs of every region keep
its h after their last layer until something else comes. probe.npz: names, k, positions, token, logit, h [cases, regions, 6656] f32 (after layers 10, 21, 32, 43, 51; not multiplied by anything).
Every case is run twice; `same` says whether both runs gave the same bits.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.shape import REGIONS, is_global                     # noqa: E402
from models.muse.gen.wafer import plan_from_json                         # noqa: E402
from models.muse.host.device import Device, log                          # noqa: E402
from models.muse.host.engine import FILL, Engine                         # noqa: E402
from models.muse.host.loader import Packed, load_region                  # noqa: E402
from models.muse.host.pool import configure                              # noqa: E402
from models.muse.ref.pool_engine import Fill                             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--artifact", required=True); p.add_argument("--mode", default="hw"); p.add_argument("--dir", required=True); p.add_argument("--data", required=True); p.add_argument("--prompts", required=True)
p.add_argument("--at", required=True); p.add_argument("--around", type=int, default=1); p.add_argument("--out", default="probe.npz")
a = p.parse_args()
w, z = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text())), pack.Scales()
packed, jobs = Packed(a.data, z), {j["name"]: j for j in json.loads(Path(a.prompts).read_text())}
cases = []
for q in a.at.split(","):
    n, k = q.split(":")
    cases += [(n, k2) for k2 in range(int(k) - a.around, int(k) + a.around + 1) if (n, k2) not in cases]
dev = Device(a.artifact, a.mode)
try:
    e = Engine(dev, w)
    for r, rg in enumerate(e.regions):
        load_region(rg, packed, r)
        f = json.loads(FILL.read_text())[str(w.rows[r])]
        configure(rg, w.pools[r], Fill("".join("g" if is_global(l) else "w" for l in range(*REGIONS[r][:2])), f["segs"], f["ring"], f["win"]), z)
    e.load_embedding(np.load(packed.d / "emb.npy", mmap_mode="r"))
    e.init(0)
    res = dict(names=[], k=[], position=[], token=[], logit=[], same=[], h=[])
    for n, k in cases:
        text, got = jobs[n]["tokens"] + jobs[n]["golden"][:k], []
        for _ in range(2):
            e.init(1)
            toks, logit, _, cnt = e.turn(text, 1, guesses=0)
            got.append((toks[0], float(logit[0]), np.stack([rg.get_stream("h", 34)[:, :32].reshape(-1) for rg in e.regions])))
        same = got[0][:2] == got[1][:2] and np.array_equal(got[0][2].view(np.uint32), got[1][2].view(np.uint32))
        for key, v in dict(names=n, k=k, position=len(text) - 1, token=got[0][0], logit=got[0][1], same=same, h=got[0][2]).items(): res[key].append(v)
        log(f"{n} token {k} (position {len(text) - 1}): {got[0][0]}, golden {jobs[n]['golden'][k]}, logit {got[0][1]:.1f}, twice the same: {same}, |h| max per region {np.abs(got[0][2]).max(1).round(1).tolist()}")
        np.savez(a.out, **{key: np.array(v) for key, v in res.items()})
    print("DONE", len(cases), "cases; twice the same:", all(res["same"]))
finally:
    dev.stop()
