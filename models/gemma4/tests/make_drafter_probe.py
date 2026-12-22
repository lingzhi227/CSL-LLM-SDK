#!/usr/bin/env python3
"""Three real steps of the drafter for tests/check_drafter.py: tokens, position, the target's vector, and 1,100 positions of keys and values, as f16.

    python models/gemma4/tests/make_drafter_probe.py --kept inputs.pt --out probe3.npz          (inputs.pt: experiments/E2-drafter/measure.py --keep)
"""
import argparse

import numpy as np
import torch

BEFORE, AFTER, STEPS, DEPTH = 1100, 150, 3, 6             # positions of keys and values; the step lies so far into the answer; steps; tokens from there on

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--kept", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
out, n = {}, 0
for r in torch.load(a.kept, mmap=True, map_location="cpu"):
    at, s = r["prompt"] + AFTER, r["start"]
    if n == STEPS or at + DEPTH >= len(r["ids"]) or at - BEFORE < s: continue
    out |= {f"ids{n}": np.array(r["ids"][at:at + DEPTH]), f"p{n}": np.array(at), f"h{n}": r["h"][at - 1 - s].numpy()}
    for full in (False, True):
        for q, k in enumerate("KV"): out[f"{k}{int(full)}{n}"] = r["kv"][full][q][at - BEFORE - s:at - s].numpy()
    n += 1
np.savez(a.out, **out)
print(f"{n} steps at positions {[int(out[f'p{k}']) for k in range(n)]}")
