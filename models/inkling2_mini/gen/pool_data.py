"""What the host puts onto the PEs of the band and the ring (gen/pool.py), from the layers' records. numpy only."""
import numpy as np

from framework.gen.emit import runs
from .pool import CW, GROUP, role

F32, F16, U16, U32 = np.float32, np.float16, np.uint16, np.uint32


def taps(L, which):
    """constants c0 .. c3 of csl/bslice.csl: [lag][dim of all KV heads] f32, with the input itself and the scale"""
    w = np.asarray(getattr(L, which + "conv"), np.float64)
    w = w.copy() if L.full else w[:, ::-1].T.copy()                   # full: [lag][dim];  window: [dim][tap], tap 3 = the position itself
    w[0] += 1.0
    return (w / (3.0 if L.full else np.sqrt(5.0))).astype(F32)


def band_constants(L, ka, g):
    """[column][CW]: [KA | conv[lag 4][k 4 | v 4]]"""
    o = np.zeros((GROUP, CW), F32)
    o[:, 0] = ka
    k, v = taps(L, "k"), taps(L, "v")
    for u in range(GROUP):
        s, c = role(u)
        if s is None: continue
        d = 128 * g + 16 * s + 4 * c
        o[u, 1:] = np.concatenate([k[:, d:d + 4], v[:, d:d + 4]], 1).reshape(-1)
    return o


def table_rows(L, P, S):
    """csl/rscan.csl: [slice][d0 < P][row 2][2 S - 1] f16"""
    t = np.zeros((16, P * S), F32)
    n = min(P * S, L.table.shape[1])
    t[:, :n] = L.table[:, :n]
    age = (S - 1 - np.arange(2 * S - 1)) % S
    return t.astype(F16)[:, np.arange(P)[:, None] + P * age[None]].reshape(8, 2, P, 2 * S - 1).transpose(0, 2, 1, 3)


def uploads(pool, layers, ka):
    """(symbol, x, y, width, height, data [height][width][..]) in local coordinates, for csl/{band,rcache,rsoftmax}.csl. layers: gen/pack.py Attention of every attention layer of the region, ka: 1 / scale of its A matrices"""
    con = [np.stack([band_constants(L, k, g) for L, k in zip(layers, ka)], 1) for g in range(pool.KVH)]           # [column][layer][CW]
    tab = [np.stack([table_rows(L, pool.P, pool.S)[s] for L in layers]) for s in range(8)]                         # [slice][layer][P][2][2 S - 1]
    for g, gx in enumerate(pool.gx):
        for a, b in runs(pool.dx):
            us = [u for u in range(GROUP) if a <= pool.dx[u] < b]
            yield "c32", gx + a, pool.y0, b - a, 1, con[g][us].reshape(1, len(us), -1)
            ctl = np.array([[role(u)[0] or 0 for u in us]] + [[4 * r + role(u)[1] for u in us] for n in (pool.R, pool.L) for r in range(n)], U32)
            yield "ctl", gx + a, pool.y0, b - a, 1 + pool.R + pool.L, ctl[..., None]
        for a, b in runs([pool.dx[u] for u in range(GROUP) if role(u)[0] is not None]):
            us = [u for u in range(GROUP) if a <= pool.dx[u] < b]
            w = np.stack([tab[role(u)[0]].reshape(-1) for u in us]).view(U16)
            yield "w", gx + a, pool.y0 + 1, b - a, pool.R, np.repeat(w[None], pool.R, 0)
