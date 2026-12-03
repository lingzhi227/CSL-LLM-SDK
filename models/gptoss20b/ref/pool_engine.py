"""Engine-order emulator of one attention step of a KV group: csl/{band,cache,softmax,fill}.csl op by op (numpy).

Works on whole heads and positions; the page and slot of a position come from the fill rule written here independently of
csl/fill.csl (a closed form instead of running counters).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gptoss20b.gen.pool import A_COL, D, GW, KB, NH, POLY, PS, RING, S_COL, S_ROW, SINK, SLICES, SLICE_AT, WIN, W_ROWS   # noqa: E402
from models.gptoss20b.ref import rope                                      # noqa: E402
from models.gptoss20b.ref.region_engine import line_sum                    # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32
DIMS = [np.r_[8 * c:8 * c + 8, 32 + 8 * c:40 + 8 * c] for c in range(SLICES)]        # dims of slice c, in PE order
CEXP = F32(np.log2(np.e) / 8)


def place(plan, t, full):
    """(page row, page column, slot) of position t; t may be an array."""
    t = np.asarray(t)
    if not full:
        return (t % RING) // GW, (t % RING) % GW, np.zeros_like(t)
    row, col, slot = np.full(t.shape, -1), np.zeros_like(t), np.zeros_like(t)
    base = np.zeros(plan.R, int)
    at = 0
    for a, b, n in plan.segs:
        N = GW * (b - a)
        u = t - at
        here = (u >= 0) & (u < N * n)
        page = np.where(here, u % N, 0)
        row = np.where(here, a + page // GW, row)
        col = np.where(here, page % GW, col)
        slot = np.where(here, u // N + base[np.clip(a + page // GW, 0, plan.R - 1)], slot)
        at += N * n
        base[a:b] += n
    assert (row >= 0).all(), "position beyond the pool"
    return row, col, slot


def chunk_len(n):
    """Slots per chunk on a page with n filled slots (csl/chunks.csl)."""
    return n if n <= 6 else (n + 1) // 2 if n <= 32 else 16


def active_rows(plan, t, full):
    if not full:
        return W_ROWS
    r, at = 0, 0
    for a, b, n in plan.segs:
        r = max(r, b)
        at += GW * (b - a) * n
        if t < at:
            return r
    raise ValueError


def add_exp(x, k):
    """x * 2^k as the PE does it: an integer add to the exponent field of the high half."""
    hi = ((x.view(U32) >> U32(16)) + ((np.asarray(k).astype(np.int64) << 7) & 0xFFFF).astype(U32)) & U32(0xFFFF)
    return ((hi << U32(16)) | (x.view(U32) & U32(0xFFFF))).view(F32)


def fold(a, op):
    """Pairwise fold over axis 0, the PE's order."""
    a = a.copy()
    n = a.shape[0]
    while n > 1:
        h = n // 2
        r = n - h
        a[:h] = op(a[:h], a[r:r + h])
        n = r
    return a[0]


def band_in(sums, r, c, bias, t, kind, slice_):
    """Band PE: [16] sums -> the 16 f16 values of its segment."""
    x = sums * F32(r * F32(c)) + bias
    if kind <= 1:
        cs, sn = rope.cos_sin(t, rope.INV_FREQ[8 * slice_:8 * slice_ + 8])
        a, b = x[:8], x[8:]
        y = np.concatenate([b * -sn, a * sn])
        x = np.concatenate([a * cs, b * cs]) + y
    return x.astype(F16)


def step(plan, t, full, q, K, V, sinks):
    """q [8, 64] f16 of position t; K, V [positions, 64] f16 (rows 0 .. t filled, t included); sinks [8] f32.
    Returns o [8, 64] f16 and the sums l [8]."""
    A = active_rows(plan, t, full)
    u = np.arange(0 if full else max(0, t - WIN + 1), t + 1)
    r, col, s = place(plan, u, full)
    page = r * GW + col
    n_of = np.bincount(page, minlength=A * GW)
    table = np.full((A * GW, int(n_of.max())), -1)
    table[page, s] = u
    acc = np.zeros((A * GW, SLICES, NH, D), F32)
    lsum = np.zeros((A * GW, NH), F32)
    offsets = [0, 1, 3, 4, S_ROW]                                  # cache PEs of slices 0..3, then the softmax PE
    cf = [F32(v * 2.0 ** PS) for v in POLY]
    for n in sorted(set(n_of.tolist()) - {0}):                     # pages with n filled slots, all at once
        pg = np.nonzero(n_of == n)[0]
        pos = table[pg, :n].T                                      # [n, pages]
        assert (pos >= 0).all(), "slots are filled in order"
        C = chunk_len(n)
        for j0 in range(0, n, C):                                  # chunk after chunk (csl/chunks.csl)
            ps = pos[j0:j0 + C]
            m = len(ps)
            parts = []
            for c in range(SLICES):
                S = np.zeros((m, len(pg), NH), F32)
                k, qc = K[ps][:, :, DIMS[c]].astype(F32), q[:, DIMS[c]].astype(F32)
                for i in range(D):
                    S = S + k[:, :, i:i + 1] * qc[:, i]
                parts.append(S)
            own = np.broadcast_to(F32(-8.0) * sinks, (m, len(pg), NH)).astype(F32)
            y = line_sum(plan.srd, parts + [own], offsets) * CEXP
            k = np.clip(np.rint(fold(y, np.maximum)), -32768, 32767)  # [pages, 8]
            y = np.maximum(y - k.astype(F32)[None], F32(-60.0))
            n16 = np.rint(y)
            f = y - n16.astype(F32)
            e = f * cf[4]
            for v in (cf[3], cf[2], cf[1]):
                e = (e + v) * f
            e = add_exp(e + cf[0], n16)
            kk = np.maximum(k + KB, 0).astype(int)
            p16 = e.astype(F16).astype(F32)
            part = add_exp(fold(e, np.add), kk)
            lsum[pg] = part if j0 == 0 else lsum[pg] + part
            for c in range(SLICES):
                a = np.zeros((len(pg), NH, D), F32)
                v = V[ps][:, :, DIMS[c]].astype(F32)
                for j in range(m):
                    a = a + v[j][:, None, :] * p16[j][:, :, None]
                a = add_exp(a, np.broadcast_to(kk[:, :, None], a.shape))
                acc[pg, c] = a if j0 == 0 else acc[pg, c] + a
    acc, lsum = acc.reshape(A, GW, SLICES, NH, D), lsum.reshape(A, GW, NH)
    rows = lambda coll, x: line_sum(coll, x, list(range(GW)))
    chain = lambda coll, x: _chain([rows(coll, x[r]) for r in range(A)])
    lt = chain(plan.lrd, lsum)
    inv = np.array([F32(F32(1.0) / F32(v + F32(SINK))) for v in lt], F32)
    o = np.zeros((NH, 64), F16)
    for c in range(SLICES):
        tot = chain(plan.ard[c], acc[:, :, c])
        o[:, DIMS[c]] = (tot * inv[:, None]).astype(F16)
    return o, lt


def _chain(sums):
    """Page rows from the farthest to the band: every root adds what arrives to its own row's sum."""
    tot = sums[-1]
    for s in sums[-2::-1]:
        tot = s + tot
    return tot


def exact(t, full, q, K, V, sinks):
    """The same attention in float64 on the same f16 inputs."""
    first = 0 if full else max(0, t - WIN + 1)
    s = q.astype(np.float64) @ K[first:t + 1].astype(np.float64).T / 8
    z = np.concatenate([s, sinks.astype(np.float64)[:, None]], 1)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, :-1] @ V[first:t + 1].astype(np.float64)
