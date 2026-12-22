#!/usr/bin/env python
"""The token gate: are the tokens that the wafer has generated the reference's?

    python models/inkling2_mini/tests/gate.py MODEL_DIR RESULTS.json .. [--chunk 256] [--out gate.json]           on a machine with torch (`host`)

RESULTS: {name: {prompt: ids, generated: ids}} as tests/run_model.py writes them, or one such text. The reference (ref/model.py, golden chain: exact weights, f32) reads every text as it stands; a generated token passes if it is
the reference's first choice for its place, or within 0.5 of it in the logits (after the soft cap). Reported as well: how many are the first choice itself.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402
from models.inkling2_mini.ref.model import Model, Weights              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("results", nargs="+"); p.add_argument("--chunk", type=int, default=256); p.add_argument("--out", default=""); p.add_argument("--chain", default="golden"); p.add_argument("--only", default="")
a = p.parse_args()
texts = {}
for f in a.results:
    d = json.loads(Path(f).read_text())
    texts |= {Path(f).stem: d} if "prompt" in d else {f"{Path(f).stem}/{k}": v for k, v in d.items()}
w, rep, t0 = Weights(Checkpoint(a.model)), {}, time.time()
for name, t in texts.items():
    if a.only not in name: continue
    m, ids, first = Model(w, a.chain), t["prompt"] + t["generated"], len(t["prompt"])
    same = close = 0
    bad = []
    for k in range(0, len(ids) - 1, a.chunk):
        part = ids[k:min(k + a.chunk, len(ids) - 1)]
        x = m.hidden(part)
        s = max(0, first - 1 - k)                                      # the first position whose answer was generated
        if s >= len(part): continue
        z = m.logits(x[s:])
        want = torch.tensor(ids[k + s + 1:k + len(part) + 1])
        top, best = z.max(-1)
        d = top - z.gather(1, want[:, None])[:, 0]
        for i in range(len(want)):
            if best[i] == want[i]: same += 1
            elif d[i] <= .5: close += 1
            else: bad.append(dict(position=k + s + i, token=int(want[i]), reference=int(best[i]), below=round(float(d[i]), 3)))
    n = len(ids) - first
    rep[name] = dict(prompt=first, tokens=n, first_choice=same, within_half=close, failed=len(bad), failures=bad[:20])
    print(f"{name}: prompt {first}, {n} tokens: {same} first choices, {close} within 0.5, {len(bad)} failed {bad[:3]}  ({time.time() - t0:.0f} s)", flush=True)
n = {k: sum(r[k] for r in rep.values()) for k in ("tokens", "first_choice", "within_half", "failed")}
print(json.dumps(n))
if a.out: Path(a.out).write_text(json.dumps(dict(all=n, texts=rep), indent=1) + "\n")
