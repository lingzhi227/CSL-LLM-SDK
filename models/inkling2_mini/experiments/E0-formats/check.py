"""What the checkpoint's numbers are: do they fit the formats of the wafer exactly? (docs/design.md section 4)

    python3 -m models.inkling2_mini.experiments.E0-formats.check MODEL_DIR  -> run as a file: python3 models/inkling2_mini/experiments/E0-formats/check.py MODEL_DIR [--layers 0,20]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.config import MINI as M                    # noqa: E402
from models.inkling2_mini.ref.checkpoint import E4M3, Checkpoint     # noqa: E402

ck = Checkpoint(sys.argv[1])
layers = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(M.LAYERS)
out = {}


def fit(name, x):
    """the power of two 2^k for which most values of a BF16 tensor are exact in f16, and how many are not"""
    x = np.asarray(x, np.float32).reshape(-1)
    top = np.abs(x).max()
    if top == 0: return dict(max=0.0)
    k = 15 - int(np.floor(np.log2(top))) - 1                          # the largest value lands in [2^14, 2^15)
    y = x * np.float32(2.0 ** k)
    f = y.astype(np.float16).astype(np.float32)
    bad = f != y
    return dict(max=float(top), rms=float(np.sqrt((x.astype(np.float64) ** 2).mean())), k=k, inexact=int(bad.sum()), of=int(x.size), largest_error_rel_to_max=float(np.abs(f - y)[bad].max() / 2 ** 15) if bad.any() else 0.0)


# ---- BF16 tensors ----
kinds = {}
for n, t in ck.hdr.items():
    if not n.startswith(ck.p) or t["dtype"] != "BF16": continue
    n = n[len(ck.p):]
    parts = n.split(".")
    if parts[0] == "layers":
        if int(parts[1]) not in layers: continue
        kinds.setdefault(".".join(["N"] + parts[2:]), []).append(n)
    else: kinds.setdefault(n, []).append(n)
for kind, names in kinds.items():
    r = [fit(n, ck.f32(n)) for n in names]
    out[kind] = dict(tensors=len(r), max=max(v["max"] for v in r), rms=[min(v.get("rms", 0) for v in r), max(v.get("rms", 0) for v in r)], k=[min(v.get("k", 0) for v in r), max(v.get("k", 0) for v in r)],
                     inexact=sum(v.get("inexact", 0) for v in r), of=sum(v.get("of", 0) for v in r), err=max(v.get("largest_error_rel_to_max", 0) for v in r))
    print(f"{kind:45s} {out[kind]['tensors']:3d} max {out[kind]['max']:.4g} rms {out[kind]['rms'][0]:.3g}..{out[kind]['rms'][1]:.3g} 2^{out[kind]['k'][0]}..{out[kind]['k'][1]}  inexact {out[kind]['inexact']} of {out[kind]['of']} (error / max {out[kind]['err']:.1e})", flush=True)

# ---- experts ----
for l in layers:
    for w in ("w13", "w2"):
        n = f"layers.{l}.mlp.experts.{w}_weight"
        s = ck.raw(n + "_scale")
        if ck.is_nvfp4(l):
            f = ck.raw(n + "_amax") / ck.raw(n + "_outer_scale_denominator")[0]
            h = np.bincount(s.reshape(-1), minlength=256)
            used = np.nonzero(h)[0]
            print(f"{l:2d} {w:3s} NVFP4 scales {E4M3[used.min()]:.3g}..{E4M3[used.max()]:.3g}, zero {h[0]}, negative {h[128:].sum()}; factors {f.min():.3g}..{f.max():.3g}, denominator {float(ck.raw(n + '_outer_scale_denominator')[0])}", flush=True)
        else:
            e = s.astype(int) - 127
            a = e.reshape(128, M.D // 32, 32, -1)
            print(f"{l:2d} {w:3s} MXFP8 exponents {e.min()}..{e.max()}, equal in 32 x 32 blocks: {bool((a == a[:, :, :1]).all())}; NaN codes {int(((ck.raw(n)[:4] & 0x7F) == 0x7F).sum())} in 4 experts; largest code {np.nanmax(np.abs(E4M3[ck.raw(n)[:4]])):.4g}", flush=True)
for n in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries", "attn_res.output_query"):
    q = ck.f32(n).reshape(-1, M.D); print(n, "length", np.linalg.norm(q, axis=1).min(), np.linalg.norm(q, axis=1).max())
for kind in ("attn_queries", "mlp_queries"):
    q = np.concatenate([ck.f32(f"attn_res.{kind}.{i}").reshape(-1, M.D) for i in range(23)]); print(kind, "length", np.linalg.norm(q, axis=1).min(), np.linalg.norm(q, axis=1).max())
b = np.stack([ck.f32(f"layers.{l}.mlp.gate.bias") for l in range(24)]); print("router bias", b.min(), b.max(), b.std())
Path(__file__).with_name("result.json").write_text(json.dumps(out, indent=1) + "\n")
