#!/usr/bin/env python3
"""The whole drafter alone on the CS-3 with the real weights, feeders in the place of the target (gen/draft.py --prod --debug): bit-exact against the twin's answers of tests/export_draft.py, then the cycles of a pass for
every block length and number of context positions, and where they go.

    python3 models/muse/gen/draft.py --prod --debug --slots 43 --out hw/muse-draft
    python models/muse/tests/run_draft.py --artifact A --dir hw/muse-draft --packed DIR(tools/pack_draft.py) --expect expect.npz --out result.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen.draft import Alone, plan_from_json                  # noqa: E402
from models.muse.host.device import Device, log                          # noqa: E402
from models.muse.tests.draft_device import Drive                         # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--artifact", required=True); p.add_argument("--mode", default="hw"); p.add_argument("--dir", required=True, help="the layout directory (plan.json)"); p.add_argument("--packed", required=True)
p.add_argument("--expect", required=True); p.add_argument("--out", default="result.json")
p.add_argument("--timing", default="3:2,3:3,3:4,3:5,3:6,1:6,2:6,4:6,5:6,6:6", help="passes without a comparison, C:P, behind the others: every one three times")
a = p.parse_args()
plan = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
top = Alone(plan)
x = np.load(a.expect)
E, h, passes = x["E"], x["h"], x["passes"].tolist()
up = np.load(Path(a.packed) / "draft.npz")
assert np.array_equal(up["ids"], x["ids"]), "packed and expected for different short lists"
words = np.load(Path(a.packed) / "draft.npy", mmap_mode="r")
dev = Device(a.artifact, a.mode)
res = dict(passes=[], timing={})
ok = False
try:
    run = Drive(dev, plan, top)
    run.on.load(words, up)
    dev.launch("f_init", 0)
    P0 = 0
    for k, (C, P) in enumerate(passes):
        P0 += C
        run.feed(P0 + 1, E, h)
        got, t = run.command(C, P, P0)
        rec = dict(C=C, P=P, P0=P0)
        if P:
            want = x[f"{k}/tokens"]
            rec.update(tokens=[got.tolist(), want.tolist()], cycles=run.steps(t), mismatches=dict(tokens=int((got != want).sum())))
            rec["mismatches"].update(run.compare(C, P, {n.split("/")[1]: x[n] for n in x.files if n.startswith(f"{k}/")}))
        log(json.dumps(rec))
        res["passes"].append(rec)
    ok = all(v == 0 for q in res["passes"] for v in q.get("mismatches", {}).values())
    res["exact"] = ok
    for name in a.timing.split(","):
        C, P = (int(v) for v in name.split(":"))
        ts = []
        for _ in range(3):
            P0 += C
            run.feed(P0 + 1, E, h)
            ts.append(run.steps(run.command(C, P, P0)[1]))
        res["timing"][name] = sorted(ts, key=lambda t: t["total"])[1]
        log(f"context {C}, block {P}: " + json.dumps(res["timing"][name]))
        if name in ("3:6", "3:4"): res[f"profile {name}"] = run.profile(); log(json.dumps(res[f"profile {name}"]))
finally:
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    dev.stop()
print("EXACT" if ok else "WRONG", json.dumps({k: v["total"] for k, v in res["timing"].items()}))
sys.exit(not ok)
