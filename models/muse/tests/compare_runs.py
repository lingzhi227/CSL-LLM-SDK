"""Two wafer runs of the same texts against golden and against each other, token by token: are isolated logit errors at the same places?

    python models/muse/tests/compare_runs.py A/gate.json B/gate.json [--above 0.02]           # both from tests/gate.py (with golden_logit), out.json beside each

The relative error of the wafer's largest logit at every token: wafer / golden - 1, in raw head sums (golden's norm factor cancels). Only tokens up to the first difference between the two runs (and the one at it)
stand on the same text and can be compared.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--above", type=float, default=0.02)
a = ap.parse_args()


def load(f):
    """name -> (tokens, relative error of the logit, difference in official logits, golden's logit), the first run of every text"""
    g, out = json.loads(Path(f).read_text()), {}
    runs = {}
    for r in json.loads(Path(f).with_name("out.json").read_text()): runs.setdefault(r["name"], r)
    for r in g["runs"]:
        if "logit_difference" in r and r["name"] not in out:
            assert "golden_logit" in r, f"{f}: made by an older gate.py, run it again"
            d, y = np.array(r["logit_difference"]["all"]), np.array(r["golden_logit"])
            out[r["name"]] = (runs[r["name"]]["tokens"], d / y, d, y)
    return out


A, B = load(a.a), load(a.b)
line = lambda c: print("| " + " | ".join(c) + " |")
line(["text", "tokens compared", "median size, A", "B", "99 %, A", "B", f"above {a.above:.0%}, A", "B", "both", "correlation of the signed errors"]); line(["---"] * 10)
rows, at = [], 0
for n in A:
    if n not in B: print(f"{n} is missing in B"); continue
    ta, tb = A[n][0], B[n][0]
    k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
    ea, eb = A[n][1][:k], B[n][1][:k]
    x, y = np.abs(ea) > a.above, np.abs(eb) > a.above
    line([n, f"{k} of {len(ta)}", f"{np.median(np.abs(ea)):.2%}", f"{np.median(np.abs(eb)):.2%}", f"{np.quantile(np.abs(ea), .99):.1%}", f"{np.quantile(np.abs(eb), .99):.1%}", str(x.sum()), str(y.sum()), str((x & y).sum()),
          f"{np.corrcoef(ea, eb)[0, 1]:+.2f}"])
    rows += [(n, i, ta[i], A[n][3][i], ea[i], eb[i], A[n][2][i], B[n][2][i]) for i in np.flatnonzero(x | y)]
    if k < min(len(ta), len(tb)): print(f"{n}: the runs differ from token {k} on ({ta[k]} and {tb[k]})")
print(f"\nTokens with an error above {a.above:.0%} in either run:\n")
line(["text, token", "id", "golden's logit", "A: error", "B: error", "A: wafer - golden", "B: wafer - golden"]); line(["---"] * 7)
for n, i, t, y, ea, eb, da, db in sorted(rows, key=lambda r: -max(abs(r[4]), abs(r[5]))): line([f"{n} {i}", str(t), f"{y:.2f}", f"{ea:+.1%}", f"{eb:+.1%}", f"{da:+.2f}", f"{db:+.2f}"])
