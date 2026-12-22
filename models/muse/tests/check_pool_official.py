"""The pool's twin (ref/pool_engine.py, bit-exact with the PEs) against the official attention: raw q, k, v of every position (what the projections deliver) -> attention output before the gate.

    python -m models.muse.tests.check_pool_official          (from the repository root, torch + transformers 5.6.2, no simulator)

Official: MuseGlimmerRMSNorm on q (times 3.87) and k, apply_rotary_pos_emb in window layers, eager_attention_forward with the causal or the sliding mask, all in f32. Twin: production shape (2 groups of 16 heads, 8
slices), position after position from an empty pool, as the wafer does it: f16 queries, keys, values and sums; norm factors from the sums of squares that the band PEs send; rotation before the norm. What is left is the f16 sums of the
scores (ranges up to 63 in log2: an absolute error of 6e-3) and the f16 weights.
"""
import types

import numpy as np
import torch

from models.muse.gen.pool import PROD, PoolPlan, k_order
from models.muse.ref import pool_engine as ref, rope
from models.muse.ref.model import config
from models.muse.tests import official

F32 = np.float32
M = official.target()
rng = np.random.default_rng(2)
T, WIN, NS, NH = 60, 40, 8, 16
plan = PoolPlan(PROD, 2, 377, "CS3", None, 755)
norm = M.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
cfg = types.SimpleNamespace(num_key_value_groups=NH, training=False)
rot = M.MuseGlimmerTextRotaryEmbedding(M.MuseGlimmerTextConfig(**{k: v for k, v in vars(config()).items() if k != "model_type"}))
cos, sin = rot(torch.zeros(1), torch.arange(T)[None])
worst = 0
for kind in "gw":
    fill = ref.Fill(kind, [(0, 1, 0, 5, 1), (0, 2, 0, 9, 40)], (2, 9, 3), WIN)
    base = rng.normal(0, 1, (4, 128))                                        # correlated keys and queries: peaked and flat attention
    mix = lambda *n: rng.normal(0, 1, (*n, 4)) @ base * rng.uniform(.2, 3, (*n, 1)) + rng.normal(0, .5, (*n, 128))
    q, k, v = mix(T, 2, NH).astype(F32), mix(T, 2).astype(F32), (3 * rng.normal(0, 1, (T, 2, 128))).astype(F32)
    # ---- official
    tq = norm(torch.tensor(q).permute(1, 2, 0, 3).reshape(1, 2 * NH, T, 128)) * 3.87
    tk = norm(torch.tensor(k).permute(1, 0, 2)[None])
    if kind == "w": tq, tk = M.apply_rotary_pos_emb(tq, tk, cos, sin)
    i = torch.arange(T)
    ban = (i[None] > i[:, None]) | ((kind == "w") & (i[None] <= i[:, None] - WIN))
    out, _ = M.eager_attention_forward(cfg, tq, tk, torch.tensor(v).permute(1, 0, 2)[None], torch.where(ban, torch.finfo(torch.float32).min, 0.0)[None, None], 128 ** -.5)
    want = out[0].numpy().reshape(T, 2, NH, 128)                             # [position, group, head, dims]
    # ---- twin
    K, V = np.zeros((2, T, NS, 16), np.float16), np.zeros((2, T, NS, 16), np.float16)
    err, sq = 0, 0.0
    for t in range(T):
        for g in range(2):
            qq, ssq, ssk = np.zeros((NS, 16, NH), np.float16), np.zeros((NS, 2, NH), F32), np.zeros(NS, F32)
            for c in range(NS):
                fr = lambda d: rope.INV_FREQ[[x for x in d if x < 64]] if kind == "w" else None
                for h in range(NH):
                    for e in range(2):
                        d = PROD.q_dims(c, e)
                        qq[c, 8 * e:8 * e + 8, h], ssq[c, e, h] = ref.band_in("q", q[t, g, h, d], 1, 1, t, fr(d))
                d = PROD.k_dims(c)
                K[g, t, c], ssk[c] = ref.band_in("k", k[t, g, d], 1, 1, t, fr(d))
                V[g, t, c] = v[t, g, PROD.v_dims(c)].astype(np.float16)
            o, _ = ref.step(plan, fill, g, kind, t, qq, ssq, K[g], V[g], ssk)
            got = o.reshape(128, NH).T
            err = max(err, float(np.abs(got - want[t, g]).max())); sq += float(((got - want[t, g]) ** 2).mean()) / (2 * T)
            if t == T - 1:                                                   # the stored keys: the official normalised (and rotated) ones in the pool's order
                kk = tk[0, g].numpy()
                err_k = max(float(np.abs(K[g, u, c] - kk[u, k_order(PROD, c)]).max()) for u in range(T) for c in range(NS))
    rms = (sq / float((want ** 2).mean())) ** .5
    worst = max(worst, rms)
    print(f"{'global' if kind == 'g' else 'window'} layer, {T} positions, 2 x {NH} heads: RMS difference of the output {rms:.1e} of its RMS, largest {err:.1e} (largest value {np.abs(v).max():.0f}); largest difference of a stored key {err_k:.1e}")
print("OK" if worst < 3e-3 else "DIFFERENT")
