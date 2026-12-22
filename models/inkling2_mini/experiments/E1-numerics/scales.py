"""The powers of two of gen/pack.py Scales that the weights themselves allow, per layer, and bounds that follow from the weights alone.

    python scales.py --model M --out scales.json

Every stored matrix goes into f16 times 2^k. The sums of the products are f32, so k is limited by the matrix only: the largest k with |W| 2^k <= 65,504; and what a k common to all layers costs is the number of weights that are
no longer exact (a BF16 number has 8 bits, so it is exact down to 2^-17; q and the relative state contain the clip's scale, have 16 bits and are rounded to 11 where f16 is normal, to fewer below 2^-14).
bias: 8 times the longest column of the table P: no relative-position bias can be larger (times tau in the full layers, of positions after 8,192).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.config import MINI as C                      # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); ck = Checkpoint(a.model)


def matrices(l):
    """group of gen/pack.py Scales -> the matrices (arrays) stored with that scale"""
    n, t = f"layers.{l}.", lambda s: ck.f32(f"layers.{l}.{s}")
    g = dict(att=[t("attn.wq_du.weight") * t("attn.q_l2_clip.scale").reshape(-1, 1), t("attn.wr_du.weight") * t("attn.rel_l2_clip.scale").reshape(-1, 1), t("attn.gate_attn.weight"), t("attn.wk_dv.weight"), t("attn.wv_dv.weight"),
                  t("attn.attn_sink_proj.weight")] + ([t("attn.k_sconv.weight_proj"), t("attn.v_sconv.weight_proj")] if l in C.GLOBAL else []),
             o=[t("attn.wo_ud.weight")], router=[t("mlp.gate.weight")])
    if C.looped(l):
        c = [f"controllers.{s}." for s in ("attn", "k", "v", "mlp")]
        g.update(down=[t(s + "down_weight") for s in c], fg=[t(s + w) for s in c for w in ("forget_weight", "gain_weight")])
    return g


top, layers = {}, []
for l in range(C.LAYERS):
    g = matrices(l); o = dict(layer=l)
    for k, ms in g.items():
        m = max(float(np.abs(x).max()) for x in ms); o[k] = dict(max=m, k=int(np.floor(np.log2(65504 / m)))); top[k] = max(top.get(k, 0), m)
    P = ck.f32(f"layers.{l}.attn.rel_logits_proj.proj")                # [16][1024]
    o["bias_bound"] = float(8 * np.sqrt((P.astype(np.float64) ** 2).sum(0)).max())
    if ck.is_nvfp4(l):
        for w in ("w13", "w2"): f = ck.raw(f"layers.{l}.mlp.experts.{w}_weight_amax") / ck.raw(f"layers.{l}.mlp.experts.{w}_weight_outer_scale_denominator")[0]; o["f" + w[1:]] = [float(f.min()), float(f.max())]
    layers.append(o); print(o, flush=True)
common = {k: int(np.floor(np.log2(65504 / m))) for k, m in top.items()}
cost = {k: dict(k=common[k], weights=0, inexact=0, subnormal=0) for k in common}
for l in range(C.LAYERS):
    for k, ms in matrices(l).items():
        for x in ms:
            y = x * np.float32(2. ** common[k]); c = cost[k]
            c["weights"] += x.size; c["inexact"] += int((y.astype(np.float16) != y).sum()); c["subnormal"] += int(((np.abs(y) < 2. ** -14) & (y != 0)).sum())
print(json.dumps(cost, indent=1))
Path(a.out).write_text(json.dumps(dict(common=cost, layers=layers), indent=1) + "\n")
