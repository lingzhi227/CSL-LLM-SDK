"""Twin of one full-attention step of a KV head (8 query heads, 512 dims): csl/{fslice,froot,fcache,fsoftmax,ffill}.csl op by op (numpy).

Works on whole heads and positions; the page and slot of a position come from the rule written here independently of csl/ffill.csl.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.gen.pool import CEXP, EPS_Q, FD, FH, FROT, FSL, FU_OF, KB, POLY, PS        # noqa: E402
from models.gemma4.ref import rope                                                            # noqa: E402
from models.gemma4.ref.pool_engine import add_exp, page_weights                                   # noqa: E402
from models.gemma4.ref.region_engine import inverse, line_sum, rsqrt                                   # noqa: E402

F32, F16 = np.float32, np.float16
_U = np.r_[64:256, 320:512]                                                                   # dims that do not rotate
KDIMS = [np.r_[4 * s:4 * s + 4, 256 + 4 * s:260 + 4 * s] if s < FROT else _U[8 * (s - FROT):8 * (s - FROT) + 8] for s in range(FSL)]        # dims of slice s of q and k: pairs (i, i + 256) together
VDIMS = [np.r_[8 * s:8 * s + 8] if s < 8 else np.r_[256 + 8 * (s - 8):264 + 8 * (s - 8)] if s < FROT else KDIMS[s] for s in range(FSL)]       # and of v: neighbours within one block of 32


def band_in(sums, t, s, inv):
    """Band PE of slice s: [96] sums (q 8 x 8, k, v, 16 of no use) -> q [8 dims, 8 heads], k [8], v [8] f16 and the 9 sums of squares"""
    x = sums[:72].reshape(9, 8)
    n = x * x
    for m in (4, 2, 1): n = n[:, :m] + n[:, m:2 * m]
    if s < FROT:
        cs, sn = rope.cos_sin(t, inv[4 * s:4 * s + 4])
        a, b = x[:, :4], x[:, 4:]
        x = np.concatenate([a * cs, b * cs], 1) + np.concatenate([b * -sn, a * sn], 1)
    return x[:8].T.astype(F16), x[8].astype(F16), sums[72:80].astype(F16), n[:, 0]


def chunk_len(n):
    """slots per chunk on a page with n filled slots (csl/fchunks.csl)"""
    return n if n <= 6 else (n + 1) // 2 if n <= 64 else 32


def empty(positions): return dict(K=np.zeros((positions, FSL, FD), F16), V=np.zeros((positions, FSL, FD), F16), fk=np.ones(positions, F32))


def step(plan, t, band, cache, wqk):
    """band: band_in of the 64 slices at position t; cache (empty): row t is written here. Returns o [8 heads, 512] f16 and l [8]."""
    P = plan.P
    cols = [FU_OF[s] for s in range(FSL)]
    tot = line_sum(plan.nrd, [b[3] for b in band], cols)
    f = np.array([rsqrt(F32(F32(v * F32(1 / 512)) + F32(EPS_Q))) for v in tot], F32)
    fq = np.array([F32(F32(v * F32(wqk)) * F32(CEXP)) for v in f[:8]], F32)
    rot = np.arange(FSL) < FROT
    cache["K"][t] = np.stack([b[1] for b in band]); cache["fk"][t] = f[8]
    cache["V"][t] = np.where(rot[:, None], np.stack([b[2] for b in band]), cache["K"][t])
    q = np.stack([b[0] for b in band]).astype(F32)                                              # [slice, dim, head]
    acc, lsum = np.zeros((P, FSL, FD, FH), F32), np.zeros((P, FH), F32)
    n_of = np.array([(t - r) // P + 1 if t >= r else 0 for r in range(P)])
    for n in sorted(set(n_of.tolist()) - {0}):                                                   # pages with n filled slots, all at once
        pg = np.flatnonzero(n_of == n)
        pos = pg[None] + P * np.arange(n)[:, None]                                               # [slot, page]
        C = chunk_len(n)
        for j0 in range(0, n, C):
            ps = pos[j0:j0 + C]; m = len(ps)
            K, V, FK = cache["K"][ps].astype(F32), cache["V"][ps].astype(F32), cache["fk"][ps]      # [m, pages, slice, dim], [m, pages]
            S = np.zeros((m, len(pg), FSL, FH), F32)
            for i in range(FD): S = S + K[..., i:i + 1] * q[:, i]
            T = line_sum(plan.srd, [S[:, :, s] for s in range(FSL)], cols)                          # [m, pages, heads]
            kk, w, l = page_weights(T.transpose(1, 2, 0), fq, FK.T, FK.T, np.ones((len(pg), m), bool), PS, KB, POLY)
            lsum[pg] = lsum[pg] + l
            w = w.transpose(2, 0, 1).astype(F32)                                                     # [m, pages, heads]
            a = np.zeros((len(pg), FSL, FD, FH), F32)
            for j in range(m): a = a + V[j][..., None] * w[j][:, None, None, :]
            a = add_exp(a, np.broadcast_to(kk[:, None, None, :], a.shape))
            acc[pg] = a if j0 == 0 else acc[pg] + a
    L = line_sum(plan.lrd, list(lsum), list(range(P)))
    inv = np.array([inverse(v) for v in L], F32)
    o = np.zeros((FH, 512), F16)
    for s in range(FSL): o[:, VDIMS[s]] = (line_sum(plan.ard, list(acc[:, s]), list(range(P))) * inv).astype(F16).T
    return o, L


def packet(o, s):
    """o [8, 512] -> the 64 values of slice s in the order the mid PE sends them down its column: [head group 2][k 4][head 4][c' 2], dim 2 k + c'"""
    return o[:, VDIMS[s]].reshape(2, 4, 4, 2).transpose(0, 2, 1, 3).reshape(64)


def exact(q, k, t, hist, wqk, inv):
    """The same attention in float64. q [8, 512], k [512]: sums of position t without norms; hist [t, 512]: k of the earlier positions (v is k)"""
    K = np.concatenate([hist, k[None]])
    unit = lambda a: a / np.sqrt((a * a).mean(-1, keepdims=True))
    ang = np.arange(t + 1)[:, None] * inv.astype(np.float64)[None]

    def rot(a, g):
        y = a.copy()
        y[..., :64] = a[..., :64] * np.cos(g) - a[..., 256:320] * np.sin(g)
        y[..., 256:320] = a[..., 256:320] * np.cos(g) + a[..., :64] * np.sin(g)
        return y
    Q, KR, V = rot(unit(q), ang[t:t + 1]), rot(unit(K), ang), unit(K)
    s = Q @ KR.T * wqk
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ V
