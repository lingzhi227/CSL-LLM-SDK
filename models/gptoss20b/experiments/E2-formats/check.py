#!/usr/bin/env python3
"""Do the checkpoint's BF16 tensors fit f16 * 2^k exactly (one k per tensor)? And how many distinct E8M0 exponents does
an expert tile use? Runs under any numpy:  cs_python models/gptoss20b/experiments/E2-formats/check.py MODEL"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ref.checkpoint import Checkpoint, bf16_to_f32   # noqa: E402

if len(sys.argv) != 2:
    sys.exit("usage: check.py MODEL (the checkpoint's directory)")
ck = Checkpoint(sys.argv[1])


def f16_fit(name):
    bits = ck.tensor(name)
    n_bad = n = 0
    amax = 0.0
    for i in range(0, bits.shape[0], 8192):
        amax = max(amax, float(np.abs(bf16_to_f32(bits[i:i + 8192])).max()))
    if amax == 0.0:
        return dict(absmax=0.0, k=0, inexact=0, of=int(bits.size), largest_error_over_absmax=0.0, all_zero=True)
    k = 15 - int(np.floor(np.log2(amax)))                         # largest value just below 2^16
    worst = 0.0
    for i in range(0, bits.shape[0], 8192):
        x = bf16_to_f32(bits[i:i + 8192])
        y = np.ldexp(np.ldexp(x, k).astype(np.float16).astype(np.float32), -k)
        bad = x != y
        n_bad += int(bad.sum()); n += x.size
        if bad.any():
            worst = max(worst, float(np.abs(x - y).max()))
    return dict(absmax=amax, k=k, inexact=n_bad, of=n, largest_error_over_absmax=worst / amax)


out = {}
names = ["model.embed_tokens.weight", "lm_head.weight"]
agg = {}
for l in range(24):
    p = f"model.layers.{l}."
    for t in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.router"):
        for part in ("weight", "bias"):
            r = f16_fit(p + t + "." + part)
            a = agg.setdefault(t + "." + part, dict(inexact=0, of=0, worst=0.0, absmax=0.0, k=[99, -99], all_zero_layers=0))
            a["all_zero_layers"] += int(r.get("all_zero", False))
            a["inexact"] += r["inexact"]; a["of"] += r["of"]; a["worst"] = max(a["worst"], r["largest_error_over_absmax"])
            a["absmax"] = max(a["absmax"], r["absmax"]); a["k"] = [min(a["k"][0], r["k"]), max(a["k"][1], r["k"])]
out["per_layer_tensors"] = agg
for n in names:
    out[n] = f16_fit(n)
# exponents: spread within one expert matrix, and within the 16 rows x 1 block a cell uses
spread = {}
for which in ("gate_up_proj", "down_proj"):
    lo, hi, cell = 999, 0, 0
    for l in range(24):
        s = np.asarray(ck.tensor(f"model.layers.{l}.mlp.experts.{which}_scales"))
        a, b = int(s.min()), int(s.max())
        lo, hi = min(lo, a), max(hi, b)
        e, r, g = s.shape
        c = s[:, :r // 16 * 16].reshape(e, r // 16, 16, g)
        cell = max(cell, int((c.max(2).astype(int) - c.min(2)).max()))
        spread[f"{which} layer {l}"] = b - a
    out[f"exponents {which}"] = dict(min=lo, max=hi, widest_spread_in_a_layer=max(spread.values()), widest_spread_in_16_rows=cell)
print(json.dumps(out, indent=1))
