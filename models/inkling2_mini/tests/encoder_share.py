#!/usr/bin/env python3
"""How much of the distance between the wafer and the reference is the image encoder's? The same questions from a run with the exact encoder's vectors and from one with the wafer's encoder, both against the reference's logits:

    python3 models/inkling2_mini/tests/encoder_share.py EXACT.json WAFER.json GATE.json ..          (runs: tests/run_model.py;  GATE: tests/gate.py --out, of WAFER's answers)

Compared are the leads of the tokens (tests/gate.py), up to the first token in which the two runs differ."""
import json
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) < 4: sys.exit(__doc__)
exact, wafer = (json.loads(Path(f).read_text()) for f in sys.argv[1:3])
gate = {k.split("/")[-1]: v for f in sys.argv[3:] for k, v in json.loads(Path(f).read_text())["texts"].items()}


def lead(own, logit): return (1 - own[1] / own[0]) * logit if own[0] > 0 and logit > 0 else np.nan


rows = {}
for k in exact.keys() & wafer.keys() & gate.keys():
    a, b, r = exact[k], wafer[k], np.array(gate[k]["reference"])
    n = next((i for i, (p, q) in enumerate(zip(a["generated"], b["generated"])) if p != q), min(len(a["generated"]), len(b["generated"])))
    x, y = (np.array([lead(o, z) for o, z in zip(t["logits"][:n], r[:n, 0])]) for t in (a, b))
    d = np.stack([abs(x - r[:n, 1]), abs(y - r[:n, 1]), abs(x - y)])
    d = d[:, ~np.isnan(d).any(0)]
    if d.shape[1]: rows[k] = d
d = np.concatenate(list(rows.values()), 1)
print(f"{len(rows)} questions, {d.shape[1]} tokens;  distance of the leads: median, 90 %, 99 %")
for name, v in zip(("exact vectors against the reference", "wafer's encoder against the reference", "one run against the other"), d): print(f"  {name:38}", *(f"{q:.3f}" for q in np.quantile(v, (.5, .9, .99))))
print("farthest answers, medians (exact, wafer's encoder):", *(f"{k} {np.median(v[0]):.2f} {np.median(v[1]):.2f};" for k, v in sorted(rows.items(), key=lambda q: -np.median(q[1][1]))[:6]))
