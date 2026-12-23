"""Two builds whose roundings differ (another order of sums): the same tokens?   python3 models/muse/tests/compare_runs.py NEW/out.json OLD/out.json
Files of run_wafer.py. Within a build every run of a text must be the same bits, guesses or not; between builds the tokens are compared, the logits measured, and the speeds set side by side."""
import json
import sys

import numpy as np

new, old = (json.load(open(f)) for f in sys.argv[1:3])
key = lambda r: (r["name"], r["guesses"], r.get("block", 0), r.get("lead", 0), str(r.get("fill")))
kind = lambda r: ("plain", "lookup", "drafts", "both")[(r["guesses"] > 0) + 2 * (r.get("block", 0) > 0)]
O = {key(r): r for r in old}
bad = 0
print("inside the new build:", sum(r.get("same") is True for r in new), "runs the same bits as the text's first,", sum(r.get("same") is False for r in new), "different;",
      "wrong tags", sum(r["wrong_tags"] for r in new))
bad += sum(r.get("same") is False for r in new)
for name in dict.fromkeys(r["name"] for r in new):
    a = next((r for r in new if r["name"] == name), None); b = next((r for r in old if r["name"] == name), None)
    if b is None: print(f"{name:10} not in the old build"); continue
    n = min(len(a["tokens"]), len(b["tokens"]))
    first = next((i for i in range(n) if a["tokens"][i] != b["tokens"][i]), None)
    m = n if first is None else first
    d = np.abs(np.array(a["logits"][:m]) / np.array(b["logits"][:m]) - 1) * 100                      # (the log's logits carry a power of two)
    print(f"{name:10} prompt {a['prompt']:6}: {n} tokens, " + ("the same" if first is None and len(a["tokens"]) == len(b["tokens"]) else f"DIFFERENT from token {first if first is not None else n} on") + (f"; logits differ by {np.median(d):.3f} % (median), {d.max():.2f} % at most" if m else ""))
print("\ntokens per second (in brackets the old build)")
kinds = ("plain", "lookup", "drafts", "both")
print(f"{'':10} {'prompt':>6}" + "".join(f"{k:>18}" for k in kinds))
for name in dict.fromkeys(r["name"] for r in new):
    row = {}
    for r in new:
        if r["name"] == name and not r.get("lead") and not r.get("fill") and r.get("tokens_per_s") and kind(r) not in row:
            o = O.get(key(r)); row[kind(r)] = f"{r['tokens_per_s']:.0f} ({o['tokens_per_s']:.0f})" if o else f"{r['tokens_per_s']:.0f}"
    print(f"{name:10} {next(r['prompt'] for r in new if r['name'] == name):6}" + "".join(f"{row.get(k, '-'):>18}" for k in kinds))
base = max((r.get("block", 0) for r in new[:8]), default=0)
rest = [r for r in new if r.get("lead") or (r.get("block", 0) and r["block"] != base)]
for r in rest: print(f"{r['name']:10} block {r.get('block', 0)}, lead {r.get('lead', 0) or 'as built'}: {r['tokens_per_s']:.0f}")
sys.exit(bad != 0)
