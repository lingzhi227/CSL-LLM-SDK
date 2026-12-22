"""The attention of a region between its two matrix phases: from the column reduces' sums to the mid PEs' answer, with the KV caches. Joins ref/region_engine.py (cells, mid PEs) and
ref/pool_engine.py (band row, pool); used by tests of the joined region and of the wafer."""
import numpy as np

from models.muse.gen import pack
from models.muse.ref import pool_engine as pe, rope

F32, F16 = np.float32, np.float16


class Caches:
    """Keys and values of the layers of a region, per KV group: [positions, slices, 16] f16, as the pool stores them."""

    def __init__(self, shape, layers, positions):
        z = lambda: np.zeros((positions, shape.ns, 16), F16)
        self.K = [[z() for _ in range(shape.groups)] for _ in range(layers)]
        self.V = [[z() for _ in range(shape.groups)] for _ in range(layers)]


def band_constants(shape, z: pack.Scales, n_layers: int):
    """c[layer] of the band PEs by the column's kind: (q, k, v). q and k in the model's units (their norm has an eps), v times 2^CV"""
    qk = F32(2.0 ** (z.XS - pack.E))
    return np.tile(np.array([qk, qk, F32(2.0 ** (z.XS - pack.E + z.CV))], F32), (n_layers, 1))


def attend(shape, pool, fill, l, t, sums, r_pre, caches: Caches, z: pack.Scales):
    """sums [W, 16] f32 of layer l of the region (A phase), position t -> [W, 8] f16, the answer to the query columns' mid PEs (zeros elsewhere)"""
    s, kind = shape, fill.kinds[l]
    c32 = band_constants(s, z, 1)[0]
    step = 128 // (16 * s.ns)                                              # a small head takes frequencies from the whole range
    inv = lambda dims: rope.INV_FREQ[np.array(dims) * step]
    out = np.zeros((s.W, 8), F16)
    for g in range(s.groups):
        q, ssq, ssk = np.zeros((s.ns, 16, s.nh), F16), np.zeros((s.ns, 2, s.nh), F32), np.zeros(s.ns, F32)
        for c in range(s.ns):
            j0 = s.first(g, c)
            for u in range(s.qcols):
                h, e = u >> 1, u & 1
                q[c, 8 * e:8 * e + 8, h], ssq[c, e, h] = pe.band_in("q", sums[j0 + u, :8], r_pre, c32[0], t, inv(8 * c + 4 * e + np.arange(4)) if kind == "w" else None)
            caches.K[l][g][t, c], ssk[c] = pe.band_in("k", sums[j0 + s.qcols], r_pre, c32[1], t, inv(8 * c + np.arange(8)) if kind == "w" else None)
            caches.V[l][g][t, c], _ = pe.band_in("v", sums[j0 + s.qcols + 1], r_pre, c32[2], t)
        o, _ = pe.step(pool, fill, g, kind, t, q, ssq, caches.K[l][g], caches.V[l][g], ssk)
        for c in range(s.ns):
            j0 = s.first(g, c)
            for u in range(s.qcols): out[j0 + u] = o[c, 8 * (u & 1):8 * (u & 1) + 8, u >> 1]
    return out
