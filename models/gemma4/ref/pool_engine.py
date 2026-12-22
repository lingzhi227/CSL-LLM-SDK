"""Twin of one window-attention step of a KV head: csl/{band,normroot,wcache,wsoftmax,wfill}.csl op by op (numpy).

Works on whole heads and positions; the page and slot of a position come from the rule written here independently of csl/wfill.csl.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.gen.pool import CEXP, D, EPS_Q, KB, POLY, PS, SC, SLICES, U_OF              # noqa: E402
from models.gemma4.ref import rope                                                             # noqa: E402
from models.gemma4.ref.region_engine import fold, inverse, line_sum, rsqrt                              # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32
DIMS = [np.r_[8 * s:8 * s + 8, 128 + 8 * s:136 + 8 * s] for s in range(SLICES)]                # dims of slice s of a 256-dim head, in the order of a PE: rotary pairs (i, 8 + i)
ROWS_OF = lambda role: {"q": (0, 1), "k": (2,), "v": (3,)}[role]


def add_exp(x, k):
    """x 2^k as the PE does it: an integer add to the exponent field of the high half."""
    hi = ((x.view(U32) >> U32(16)) + ((np.asarray(k).astype(np.int64) << 7) & 0xFFFF).astype(U32)) & U32(0xFFFF)
    return ((hi << U32(16)) | (x.view(U32) & U32(0xFFFF))).view(F32)


def fold_sum(a):
    """pairwise over axis 0, the PE's order: n values, h = n // 2, r = n - h: a[0:h] += a[r:n], n = r"""
    a = a.copy(); n = a.shape[0]
    while n > 1:
        h = n // 2; r = n - h
        a[:h] = a[:h] + a[r:r + h]
        n = r
    return a[0]


def band_in(sums, t, s, inv):
    """Band PE of slice s: [64] sums (q0 q1 k v, 16 each) -> its packet f16 [4, 16] and the sums of squares [4]"""
    x = sums.reshape(4, 16)
    n = fold(x * x)
    cs, sn = rope.cos_sin(t, inv[8 * s:8 * s + 8])
    y = x.copy()
    a, b = x[:3, :8], x[:3, 8:]
    y[:3] = np.concatenate([a * cs, b * cs], 1) + np.concatenate([b * -sn, a * sn], 1)
    return y.astype(F16), n


def visible(plan, t):
    """[P, S] position held by slot j of page r at position t (t included), -1 if it must not be seen: never filled, or older than the window"""
    P, S, ring = plan.P, plan.S, plan.P * plan.S
    e = np.arange(P)[:, None] + P * np.arange(S)[None]
    age = (t - e) % ring
    p = t - age
    return np.where((p >= 0) & (age < plan.WIN), p, -1)


def held(plan, t, n_written):
    """[P, S] position whose K and V are in slot j of page r once positions 0 .. n_written - 1 have been written (tests that go back see later ones)"""
    P, S, ring = plan.P, plan.S, plan.P * plan.S
    e = np.arange(P)[:, None] + P * np.arange(S)[None]
    age = (n_written - 1 - e) % ring
    return np.where(n_written - 1 - age >= 0, n_written - 1 - age, -1)


def page_weights(T, fq, FK, FV, ok, ps, kb, poly):
    """csl/wweights.csl for all pages: scores T [P, 2, S], factors fq [2], FK, FV [P, S], ok [P, S]: the slot may be seen. Returns k' [P, 2], w [P, 2, S] f16, l [P, 2]."""
    y = (T * np.asarray(fq, F32)[None, :, None]) * FK[:, None, :]
    y = np.maximum(np.where(ok[:, None, :], y, F32(-1000.0)), F32(ps - kb))
    n16 = np.rint(y)
    x = y - n16.astype(F32)
    c = [F32(v) for v in poly]
    e = x * c[3]
    for q in (c[2], c[1]): e = (e + q) * x
    e = add_exp(e + c[0], n16)
    l = fold_sum(e.transpose(2, 0, 1))
    k = (l.view(U32) >> 23).astype(int) - 127
    w = add_exp(e * FV[:, None, :], (ps - k)[..., None]).astype(F16)
    return k - ps + kb, w, add_exp(l, np.full(l.shape, kb))


def step(plan, t, pkt, N, cache, wqk):
    """pkt [16 slices, 4, 16] f16 and N [16 slices, 4] f32 of position t (band_in); cache: dict K, V [positions, 16, 16] f16, fk, fv [positions] f32: row t is written here.
    Returns o [2, 256] f16, l [2]."""
    P, S = plan.P, plan.S
    cols = [U_OF[s] for s in range(SLICES)]
    tot = line_sum(plan.nrd, list(N), cols)
    f = np.array([rsqrt(F32(F32(v * F32(1 / 256)) + F32(EPS_Q))) for v in tot], F32)
    fq = np.array([F32(F32(f[h] * F32(wqk)) * F32(CEXP)) for h in (0, 1)], F32)
    cache["K"][t], cache["V"][t], cache["fk"][t], cache["fv"][t] = pkt[:, 2], pkt[:, 3], f[2], f[3]
    pos = visible(plan, t)
    ok = pos >= 0
    K = np.where(ok[..., None, None], cache["K"][np.maximum(pos, 0)], F16(0)).astype(F32)           # [P, S, 16, 16]; what an invisible slot holds does not matter
    V = np.where(ok[..., None, None], cache["V"][np.maximum(pos, 0)], F16(0)).astype(F32)
    FK, FV = np.where(ok, cache["fk"][np.maximum(pos, 0)], F32(1)), np.where(ok, cache["fv"][np.maximum(pos, 0)], F32(1))
    parts = []
    for s in range(SLICES):
        T = np.zeros((P, 2, S), F32)
        for h in (0, 1):
            for i in range(D): T[:, h] = T[:, h] + K[:, :, s, i] * F32(pkt[s, h, i])
        parts.append(T)
    T = line_sum(plan.srd, parts, cols)
    kk, w, l = page_weights(T, fq, FK, FV, ok, PS, KB, POLY)
    w = w.astype(F32)
    L = line_sum(plan.ard, list(l), list(range(P)))
    inv = np.array([inverse(v) for v in L], F32)
    o = np.zeros((2, 256), F16)
    for s in range(SLICES):
        acc = np.zeros((P, 2, D), F32)
        for h in (0, 1):
            for j in range(S): acc[:, h] = acc[:, h] + V[:, j, s] * w[:, h, j][:, None]
        acc = add_exp(acc, np.broadcast_to(kk[..., None], acc.shape))
        o[:, DIMS[s]] = (line_sum(plan.ard, list(acc), list(range(P))) * inv[:, None]).astype(F16)
    return o, L


def exact(sums, t, hist_k, hist_v, wqk, inv, win):
    """The same attention in float64. sums [16, 64] f32 of position t; hist_k, hist_v [t, 256] f64: unrotated k and v sums of the earlier positions"""
    x = sums.reshape(16, 4, 16).astype(np.float64)
    q, k, v = (np.zeros((n, 256)) for n in (2, 1, 1))
    for s in range(16): q[:, DIMS[s]], k[:, DIMS[s]], v[:, DIMS[s]] = x[s, :2], x[s, 2:3], x[s, 3:4]
    K, V = np.concatenate([hist_k, k]), np.concatenate([hist_v, v])
    unit = lambda a: a / np.sqrt((a * a).mean(-1, keepdims=True))
    ang = np.arange(t + 1)[:, None] * inv.astype(np.float64)[None]
    rot = lambda a, g: np.concatenate([a[..., :128] * np.cos(g) - a[..., 128:] * np.sin(g), a[..., 128:] * np.cos(g) + a[..., :128] * np.sin(g)], -1)
    Q, K, V = rot(unit(q), ang[t:t + 1]), rot(unit(K), ang), unit(V)
    lo = max(0, t - win + 1)
    s = Q @ K[lo:].T * wqk
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ V[lo:]
