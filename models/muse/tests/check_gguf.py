"""The GGUF against the BF16 checkpoint it was made from: relative RMS error of every tensor, and a table per class and format. python -m models.muse.tests.check_gguf GGUF BF16_DIR [--out f.json]

Also: the raw integers give ggml's f32 values again (numpy formula against the C kernel), the norm vectors, and the row order of q and k (as_stored: the error without undoing rope_pairs).
"""
import argparse
import collections
import json

import numpy as np

from models.muse.ref.checkpoint import Checkpoint
from models.muse.ref.gguf import GGUF, hf_name, rope_pairs

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("bf16")
ap.add_argument("--out")
ap.add_argument("--every", type=int, default=1, help="compare every n-th block of 1,024 rows of the large tensors")
a = ap.parse_args()
g, ck = GGUF(a.gguf), Checkpoint(a.bf16)
err, cls, stored = {}, collections.OrderedDict(), {}
for name, (shape, t, _) in g.tensors.items():
    hf = hf_name(name)
    kind = ".".join(p for p in name.split(".")[:-1] if not p.isdigit()).replace("blk.", "")
    if hf is None:
        v = g.vector(name)
        cls.setdefault((kind, "F32"), []).append((name, float(v.min()), float(v.max())))
        continue
    if len(shape) == 1:
        v, w = g.vector(name), ck.f32(hf)
        e = {"stored == w": float(np.abs(v - w).max()), "stored == 1 + w": float(np.abs(v - (1 + w)).max())}
        cls.setdefault((kind, "F32"), []).append((name, e["stored == w"], e["stored == 1 + w"]))
        continue
    num = den = worst = 0.0
    order = None
    if kind in ("attn_q", "attn_k"):
        order = rope_pairs(shape[0], g.meta["muse-glimmer.attention.head_count" + ("_kv" if kind == "attn_k" else "")])
        w, q = ck.f32(hf), g.f32(name)
        stored.setdefault(kind, []).append(float(np.sqrt(((q - w) ** 2).sum(dtype=np.float64) / (w ** 2).sum(dtype=np.float64))))
    for i, r in enumerate(range(0, shape[0], 1024)):
        if i % a.every: continue
        w, q = ck.f32(hf, r, min(r + 1024, shape[0])) if order is None else ck.f32(hf)[order[r:r + 1024]], g.f32(name, r, min(r + 1024, shape[0]))
        if i == 0: assert np.array_equal(q, g.codes(name, 0, q.shape[0]).f32()), name
        d = ((q - w) ** 2).sum(1, dtype=np.float64)
        n = (w ** 2).sum(1, dtype=np.float64)
        num, den, worst = num + d.sum(), den + n.sum(), max(worst, float(np.sqrt((d / np.maximum(n, 1e-30)).max())))
    err[name] = (g.type(name), float(np.sqrt(num / den)), worst)
    cls.setdefault((kind, g.type(name)), []).append((name, err[name][1], worst))
    print(f"{name:32s} {g.type(name):5s} {err[name][1]:.4f}  worst row {worst:.4f}", flush=True)
print("\n| tensor | format | tensors | relative rms error: mean | min | max | worst row |\n|---|---|---|---|---|---|---|")
for (kind, t), v in sorted(cls.items()):
    if t == "F32": continue
    e = [x[1] for x in v]
    print(f"| {kind} | {t} | {len(v)} | {np.mean(e):.4f} | {min(e):.4f} | {max(e):.4f} | {max(x[2] for x in v):.4f} |")
print("\nq and k without undoing the pair order (as_stored): " + ", ".join(f"{k} {min(v):.3f} .. {max(v):.3f}" for k, v in stored.items()))
print("\nF32 vectors (norms: largest |stored - w| and |stored - (1 + w)|; q_norm, k_norm: smallest and largest value)")
for (kind, t), v in sorted(cls.items()):
    if t == "F32": print(f"  {kind:22s} {len(v):3d} tensors  {min(x[1] for x in v)!r} .. {max(x[1] for x in v)!r}   {min(x[2] for x in v)!r} .. {max(x[2] for x in v)!r}")
if a.out: json.dump(err, open(a.out, "w"), indent=0)
