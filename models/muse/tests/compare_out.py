#!/usr/bin/env python3
"""Two outputs of tests/run_wafer.py against each other: every run that both have (same text, guesses and block) must give the same tokens and the same logit bits.

    python3 models/muse/tests/compare_out.py out.json models/muse/evidence/wafer-hw-008/out.json
Exit code 0 only if at least one run was compared and all agree. Speeds are printed side by side; they may differ a little from load to load."""
import json
import struct
import sys
from pathlib import Path


def runs(f):
    return {(r["name"], r["guesses"], r.get("block", 0)): r for r in json.loads(Path(f).read_text())}


def bits(xs):
    return [struct.unpack("<I", struct.pack("<f", x))[0] for x in xs]


a, b = runs(sys.argv[1]), runs(sys.argv[2])
same, bad = 0, []
for k in sorted(a.keys() & b.keys(), key=str):
    x, y = a[k], b[k]
    ok = x["tokens"] == y["tokens"] and bits(x["logits"]) == bits(y["logits"])
    same += ok
    if not ok: bad.append(k)
    print(f"{'same ' if ok else 'DIFFERENT'} {k[0]:10} guesses {k[1]:>2} block {k[2]}  {len(x['tokens']):4} tokens  {x['tokens_per_s'] or 0:7.0f} | {y['tokens_per_s'] or 0:7.0f} tokens/s")
print(f"{same} of {len(a.keys() & b.keys())} runs the same; only in the first {len(a.keys() - b.keys())}, only in the second {len(b.keys() - a.keys())}")
sys.exit(not same or bool(bad))
