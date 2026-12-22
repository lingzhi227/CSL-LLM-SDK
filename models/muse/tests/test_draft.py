#!/usr/bin/env cs_python
"""The drafter alone on a small shape with random weights: simulator against the twin, bit for bit, and the cycles of its steps (gen/draft.py Alone; docs/drafter.md section 5).

    sh models/muse/tools/sim.sh NODE d0 1800 "draft --debug --channels 10" "models/muse/tests/test_draft.py --rounds 4"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import draft_pack as dp                       # noqa: E402
from models.muse.gen.draft import Alone, plan_from_json            # noqa: E402
from models.muse.host.device import Device, log                    # noqa: E402
from models.muse.ref.draft_engine import Engine                    # noqa: E402
from models.muse.tests.check_draft import features, random_model, rounds         # noqa: E402
from models.muse.tests.draft_device import Drive, record           # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--rounds", type=int, default=3); p.add_argument("--seed", type=int, default=1); p.add_argument("--passes", default="", help="C:P,C:P,.. instead of --rounds")
p.add_argument("--late", type=int, default=0, help="the last strip's packets of every token come after the command, so many reads of the host later (the target's last region is far behind the first)")
p.add_argument("--look", type=int, default=0, help="pass number that does not end: look at the PEs instead of waiting"); p.add_argument("--threads", type=int, default=8); p.add_argument("--trace", action="store_true"); p.add_argument("--brief", action="store_true", help="tokens only: reading the debug arrays takes most of the time")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
s, top = plan.s, Alone(plan)
M, z = random_model(s, a.seed), dp.Scales.same(s.NL)
twin = Engine(plan, M, z, S=plan.slots)
rng = np.random.default_rng(a.seed + 7)
n = 400
h = features(rng, s, n, rng.normal(0, 1, (s.sources, 8, s.D))).astype(np.float16)
E = rng.normal(0, 1, (n, s.D)).astype(np.float16)
todo = [tuple(int(v) for v in q.split(":")) for q in a.passes.split(",")] if a.passes else rounds(s, a.rounds, a.seed)
dev = Device(d / "out", "sim", a.threads, a.trace)
res = dict(passes=[])
try:
    run = Drive(dev, plan, top)
    run.on.load(lambda rows: dp.cell_words(s, M, z, rows), dp.uploads(s, M, z))
    dev.launch("f_init", 0)
    P0 = 0
    for C, P in todo:
        P0 += C
        for i in range(run.fed, P0 + 1): twin.feed(E[i], h[i])
        log(f"context {C}, block {P}, anchor at {P0}")
        if a.look and len(res["passes"]) == a.look - 1:
            run.feed(P0 + 1, E, h); run.send(C, P, P0, wait=False)
            for _ in range(40): run.answers()                        # (time passes)
            print(json.dumps(run.where(), indent=None).replace("], \"", "],\n\""), flush=True)
            break
        if a.late:
            new, last = list(range(run.fed, P0 + 1)), range((s.strips - 1) * s.H, s.rows)
            n0 = run.answers()
            run.feed(P0 + 1, E, h, range(last[0]))
            run.send(C, P, P0, wait=False)
            for _ in range(a.late): assert run.answers() == n0, "an answer without the last strip's packets"          # (a read takes about a thousand cycles: the cycles of the features' step tell how long it was)
            run.lanes(new, h, last)
            dev.launch("f_run")
            while P and run.answers() == n0: pass
            got, t = run.result(P) if P else (None, None)
        else:
            run.feed(P0 + 1, E, h)
            got, t = run.command(C, P, P0)
        want = twin.run(C, P, P0, P0 - C, P0)
        rec = dict(C=C, P=P, P0=P0)
        if P:
            rec.update(tokens=[got.tolist(), want.tolist()], cycles=run.steps(t), mismatches=dict(tokens=int((got != want).sum())))
            if plan.debug and not a.brief: rec["mismatches"].update(run.compare(C, P, record(s, twin.rec)))
            log(json.dumps(rec))
        res["passes"].append(rec)
    if plan.debug: res["profile"] = run.profile()
finally:
    dev.stop()
res["exact"] = all(v == 0 for q in res["passes"] for v in q.get("mismatches", {}).values())
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
