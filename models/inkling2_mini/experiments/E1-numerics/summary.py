"""Merges the files of ranges.py into one small one and prints the tables of README.md.

    python summary.py --out ranges.json ranges_*.json
"""
import argparse, json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True)
a = ap.parse_args()
texts = {Path(f).stem.removeprefix("ranges_"): json.loads(Path(f).read_text()) for f in a.files}
q = {}
for name, d in texts.items():
    for k, o in d["quantities"].items():
        m = q.setdefault(k, dict(lo=o["lo"], hi=o["hi"], exp=o.get("exp"), applications=o.get("applications")))
        m["lo"] = [min(x, y) for x, y in zip(m["lo"], o["lo"])]; m["hi"] = [max(x, y) for x, y in zip(m["hi"], o["hi"])]
        if "exp" in o: m["exp"] = [[min(x, y) for x, y in zip(u, v)] for u, v in zip(m["exp"], o["exp"])]
routing = {k: sum(r[k] for d in texts.values() for r in d["routing"].values()) for k in ("n", "f32", "key", "poly", "wafer", "key1", "wafer1", "many")}
gap = sum(np.array(r["gap"]) for d in texts.values() for r in d["routing"].values())
routing["gap"] = {f"below 2^-{i}": float(f"{gap[i:].sum() / gap.sum():.3g}") for i in (4, 6, 8, 10, 12, 14, 16, 18, 20)}
routing["largest_sigmoid"] = max(r["s_top"] for d in texts.values() for r in d["routing"].values())
context = {n: {k: d["context"][k] for k in ("score", "bias", "sink", "l", "fv", "router", "h", "act_p", "logits") if k in d["context"]} for n, d in texts.items() if d["tokens"] > 2000}
for m in q.values():
    if not m["applications"]: del m["applications"]
    if not m["exp"]: del m["exp"]
Path(a.out).write_text(json.dumps(dict(texts={n: d["tokens"] for n, d in texts.items()}, quantities=q, routing=routing, context=context)) + "\n")

print("| quantity | smallest | largest | in application | 0.1 % / 1 % / half of the values are below 2^.. |\n|---|---:|---:|---:|---|")
for k, m in q.items():
    mx = [max(-x, y) for x, y in zip(m["lo"], m["hi"])]; i = int(np.argmax(mx)); at = m.get("applications", range(len(mx)))[i]
    e = " / ".join(str(min(v[j] for v in m["exp"])) for j in range(3)) if "exp" in m else ""
    print(f"| {k} | {min(m['lo']):.4g} | {max(m['hi']):.4g} | {at} | {e} |")
print("\nrouting", json.dumps(routing))
for n, c in context.items():
    print(f"\n{n} tokens: smallest .. largest (applications)\n| | " + " | ".join(c["score"]) + " |\n|---|" + "---|" * len(c["score"]))
    for k, v in c.items(): print(f"| {k} | " + " | ".join(f"{x[0]:.4g} .. {x[1]:.4g} ({x[2]}, {x[3]})" for x in v.values()) + " |")
print("\nper application: |h|, |h_mid|, 1 / rms(v), largest score, l, |act p|")
g = lambda k, a: max(-q[k]["lo"][a], q[k]["hi"][a])
for i in range(48): print(i, *(f"{g(k, i):.4g}" for k in ("h", "h_mid", "fv")), f"{q['score']['hi'][i]:.4g} {q['l']['lo'][i]:.4g} .. {q['l']['hi'][i]:.4g} {g('act_p', i):.4g}")
