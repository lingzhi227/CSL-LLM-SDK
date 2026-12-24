#!/usr/bin/env python3
"""What a run of tests/run_model.py says, in short.

    python3 models/inkling2_mini/tests/report.py RUN/tokens.json [--text OTHER/tokens.json ..]

Texts: tokens and logits of every text that another run (the text release's) has as well, over the length both have.  Time to the first token of questions with a picture, by the picture's tokens: median ms of every part (the parts: tests/run_model.py).
Exit 1 if a text differs.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("results"); p.add_argument("--text", nargs="*", default=[]); p.add_argument("--bounds", default="100,200,400,800", help="limits between the groups of pictures")
a = p.parse_args()
got = json.loads(Path(a.results).read_text())
wrong = 0
for f in a.text:
    other = json.loads(Path(f).read_text())
    for name in sorted(got.keys() & other.keys()):
        x, y = got[name], other[name]
        if x["prompt"] != y["prompt"]: print(f"{name}: another prompt, not compared"); continue
        n = min(len(x["generated"]), len(y["generated"]))
        t = next((i for i in range(n) if x["generated"][i] != y["generated"][i]), None)
        k = next((i for i in range(n) if x["logits"][i] != y["logits"][i]), None)
        wrong += t is not None
        print(f"{name}: prompt {len(x['prompt'])}, {n} tokens compared: " + ("all the same" if t is None else f"first difference at {t}") + ", logits " + ("the same bits" if k is None else f"differ from {k} on: {x['logits'][k]} here, {y['logits'][k]} there"))

rows = [r for r in json.loads(Path(a.results).with_suffix(".speeds.json").read_text()) if "ttft_ms" in r]
if any("encoder" in r["ttft_ms"] for r in rows): rows = [r for r in rows if "encoder" in r["ttft_ms"]]          # (a question's second pass finds its picture encoded)
limits = [0, *map(int, a.bounds.split(",")), 1 << 30]
parts = sorted({k for r in rows for k in r["ttft_ms"]}, key=lambda k: ["tiles", "packing", "pixels", "control", "encoder", "results", "vectors", "prompt"].index(k))
if rows: print("image tokens | questions | prompt | " + " | ".join(parts) + " | all, ms (median)")
for lo, hi in zip(limits, limits[1:]):
    g = [r for r in rows if lo <= r["image_tokens"] < hi]
    if g: print(f"{min(r['image_tokens'] for r in g)} to {max(r['image_tokens'] for r in g)} | {len(g)} | {statistics.median(r['prompt'] for r in g):.0f} | " + " | ".join(f"{statistics.median(r['ttft_ms'].get(k, 0) for r in g):.2f}" for k in parts)
                + f" | {statistics.median(sum(r['ttft_ms'].values()) for r in g):.2f}")
print("OK" if not wrong else f"{wrong} texts differ")
sys.exit(wrong > 0)
