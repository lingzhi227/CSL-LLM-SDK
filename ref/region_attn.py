"""Attention mixer of a region in the engine's f32 order (bit-exact model of gen/region_attn.py's band
and cache grid inside a gen/mlp.py region): the per-KV-group step that ref/region_gdn.region_order
composes with the heads, cells, row ends and the other layer kinds.

For every KV group (band rows row0 .. row0+111, row0 = 136·group) the rows' 32 A sums (mixer tile:
the 'gate' half) are the band's sums (q_h / gate_h / k / v of one dim slice, docs/attn-band.md)
-> ref.attn.band_engine_order (one decode step at position t: norms, RoPE with the device's cos/sin
from t, cache append, the core, sigmoid gate, FP8 quantize) -> per q / gate band row [scale, 16
operands] = the row's out-projection input (16 per row end, like the GDN out-projection); k, v and
spare rows send zeros with scale 1. The K/V cache arrays carry over (attention_block appends k, v).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import attn_band as B  # noqa: E402
from ref.attn import band_engine_order  # noqa: E402
from ref.mlp_slice import F32  # noqa: E402


def band_plan(ab, step: int = 0):
    """The dict ref.attn.band_engine_order expects, for one step of gen.region_attn.AttnBand `ab`."""
    return dict(steps=1, T0=ab.T0 + step, pool=ab.pool, tree=ab.tree, root=ab.root - ab.Y0, start_eq=0)


def attention_block(gate, ab, at, step: int = 0, row0: int = None):
    """gate: (32H,) A sums of the region; ab: AttnBand; row0: region row (row-end index) of the group's
    first band row (default ab.Y0); at: dict(w1 (112, 32) of the layer, K, V (cache rows, 256) bf16
    values of the layer with positions < t valid, and either inv_freq (32, device cos/sin from t, as
    csl/attn/rope_math.csl) or cos, sin (steps, 112, 32) host values; t (optional) the position,
    default ab.T0 + step).
    Returns {region row: (scale, 16 operands as f16 bits)} and the band values; appends k, v to at."""
    bp = band_plan(ab, step)
    t = at.get("t", ab.T0 + step)                     # position (the device's run-time t)
    bp["T0"] = t
    row0 = ab.Y0 if row0 is None else row0
    g = np.asarray(gate, F32).reshape(-1, 32)
    A_s = g[row0:row0 + B.NB][None]
    if "inv_freq" in at:                              # cos/sin computed from t as on the device (ref/rope.py)
        from ref import rope as RP
        cs, sn = np.zeros((B.NB, 32), F32), np.zeros((B.NB, 32), F32)
        for b in range(B.NB):
            r = B.band_role(bp, b)
            if r["rope"]:
                c = r["slice"]
                cs[b], sn[b] = RP.band_vectors(*RP.device_cos_sin(t, at["inv_freq"][16 * c:16 * c + 16]))
    else:
        cs, sn = at["cos"][step], at["sin"][step]
    e = band_engine_order(bp, A_s, at["w1"], cs[None], sn[None], at["K"], at["V"])
    at["K"][t], at["V"][t] = e["K"][t], e["V"][t]
    packets = {}
    for b in range(B.NB):
        r = B.band_role(bp, b)
        if r["kind"] == B.KIND_G:
            packets[row0 + b] = (e["scale"][0, b], e["ops"][0, b, 0:16])
        elif r["kind"] == B.KIND_Q:
            packets[row0 + b] = (e["scale"][0, b + 1], e["ops"][0, b + 1, 16:32])
    return packets, e
