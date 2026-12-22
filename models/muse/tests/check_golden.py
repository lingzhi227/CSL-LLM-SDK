"""Golden against itself and against BF16 on transcripts: python -m models.muse.tests.check_golden GGUF TRANSCRIPTS [--only chat] [--bf16 DIR]

1. teacher forcing of the whole text (chunks, batched products) gives the incremental run's tokens and top values again
2. --bf16: how often the official BF16 weights (same formulas, f32) choose the same token on the golden text, and how far their choice lies behind
"""
import argparse
import time
from pathlib import Path

import numpy as np

from models.muse.ref.model import ArrayWeights, GGUFWeights, Model, cap, config, top

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("transcripts")
ap.add_argument("--only")
ap.add_argument("--bf16")
a = ap.parse_args()
m = Model(ArrayWeights.bf16(a.bf16, config()) if a.bf16 else GGUFWeights(a.gguf))
total = same = 0
for f in sorted(Path(a.transcripts).glob("*.npz")):
    if a.only and f.stem not in a.only.split(","): continue
    z, t = np.load(f), time.time()
    p, g = z["prompt"], z["generated"]
    ids = np.concatenate((p, g[:-1])).tolist()
    h = m.forward([(m.new(len(ids)), ids)], logits=None, chunk=256).hidden[len(p) - 1:]
    i, v = zip(*[top(m.logits(h[k:k + 64])) for k in range(0, len(h), 64)])
    i, v = np.concatenate(i), np.concatenate(v)
    eq = i[:, 0] == g
    total, same = total + len(g), same + eq.sum()
    c = cap(v, m.c.final_logit_softcapping)
    print(f"{f.stem}: {eq.sum()} of {len(g)} tokens equal, {time.time() - t:.0f} s", end="; ")
    if not a.bf16: print(f"largest difference of the best logit {np.abs(v[:, 0] - z['top_values'][:, 0]).max():.1e}; margins at unequal tokens {z['margin'][~eq]}", flush=True)
    else:
        # how far the golden token lies behind the BF16 choice (logits after the cap), where it is among BF16's best five
        behind = [float(c[k, 0] - c[k][i[k] == g[k]][0]) if (i[k] == g[k]).any() else np.inf for k in np.flatnonzero(~eq)]
        print(f"unequal: golden margins {np.round(z['margin'][~eq], 2).tolist()}, golden token behind BF16's by {np.round(behind, 2).tolist()}", flush=True)
print(f"all: {same} of {total}")
