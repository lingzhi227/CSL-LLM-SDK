"""Engine-order emulator of one attention step: csl/{band,cache,softmax,fill,chunks}.csl op by op (numpy).

Works on whole latents and positions; the page and slot of a position come from the fill rule written here independently of csl/fill.csl (a closed form instead of
running counters). f16 sums: every multiply-add is computed in f64 (exact) and rounded once, as the PE's @fmach does.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.gen.pool import CM, KB, KTOP, POLY                  # noqa: E402
from models.deepseek_v2_lite.gen.shape import D, NH, QU                    # noqa: E402
from models.deepseek_v2_lite.ref import rope                               # noqa: E402

F32, F16, F64, U32 = np.float32, np.float16, np.float64, np.uint32


# ---- shared with the region's emulator ----
def line_sum(coll, parts, offsets):
    """Root's f32 sum of a reduce line. parts [participants, ...]; offsets[i] = offset of participant i on the line."""
    from framework.gen.collectives import reduction_feeds
    feeds = reduction_feeds(coll)
    own = {o: parts[i] for i, o in enumerate(offsets)}
    val = {}
    order, todo = [], [coll.root]
    while todo:                                                           # children before parents
        o = todo.pop()
        order.append(o)
        todo += [feeds[o][k] for k in ("acc", "fwd") if k in feeds[o]]
    for o in reversed(order):
        y = own.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                a = val.pop(feeds[o][k])
                y = a if y is None else y + a
        val[o] = y
    return val[coll.root]


def rsqrt(x):
    x = np.asarray(x, F32)
    y = (U32(0x5F3759DF) - (x.view(U32) >> U32(1))).view(F32)
    half = x * F32(0.5)
    for _ in range(4):
        yy = y * y
        y = y * (F32(1.5) - half * yy)
    return y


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


def fma16(acc, a, b):
    """f16 accumulator + a * b with one rounding."""
    return (acc.astype(F64) + a.astype(F64) * b.astype(F64)).astype(F16)


# ---- fill rule ----
def place(plan, t):
    """(page row, pool column, slot) of position t; t may be an array."""
    t = np.asarray(t)
    row, col, slot = np.full(t.shape, -1), np.zeros_like(t), np.zeros_like(t)
    base = np.zeros((plan.R, plan.PW), int)
    at = 0
    for r0, r1, c0, c1, n in plan.segs:
        w = c1 - c0
        N = (r1 - r0) * w
        u = t - at
        here = (u >= 0) & (u < N * n)
        page = np.where(here, u % N, 0)
        rr, cc = r0 + page // w, c0 + page % w
        row, col = np.where(here, rr, row), np.where(here, cc, col)
        slot = np.where(here, u // N + base[rr, cc], slot)
        at += N * n
        base[r0:r1, c0:c1] += n
    assert (row >= 0).all(), "position beyond the pool"
    return row, col, slot


def active_rows(plan, t):
    r, at = 0, 0
    for r0, r1, c0, c1, n in plan.segs:
        r = max(r, r1)
        at += (r1 - r0) * (c1 - c0) * n
        if t < at:
            return r
    raise ValueError


def chunk_len(n):
    """Slots per chunk on a page with n filled slots (csl/chunks.csl)."""
    return n if n <= 6 else (n + 1) // 2 if n <= 2 * CM else CM


# ---- band row ----
def band_in(plan, g, u, sums, r, c, t):
    """Band PE (g, u): its 32 sums -> the f16 values it puts into the packet (32, or 14 for u = 7), in packet order."""
    kind = plan.band_kind(g, u)
    n = 32 if kind <= 1 else 14
    x = sums[:n] * F32(F32(r) * F32(c))
    if kind in (1, 3):
        fr = [plan.shape.pair(g, u)] if kind == 1 else list(range(7 * (g - plan.shape.nl), 7 * (g - plan.shape.nl) + 7))
        inv = np.array([rope.INV_FREQ[i] if i < len(rope.INV_FREQ) else 0 for i in fr], F32)
        co, si = rope.cos_sin(t, inv)
        h = n // 2
        a, b = x[:h], x[h:]
        y0, y1 = b * si, a * si
        a, b = a * co, b * co
        a, b = a - y0, b + y1
        x = np.concatenate([a, b])
        if kind == 3:
            x = np.stack([a, b], 1).ravel()
    return x.astype(F16)


def reciprocal(l):
    y = (((~(l.view(U32) >> U32(16)) & U32(0xFFFF)) + U32(0x7EF4) & U32(0xFFFF)) << U32(16)).view(F32)
    for _ in range(3):
        y = y * (F32(2.0) - l * y)
    return y


# ---- one step ----
def step(plan, t, q, N, K, craw, kb=KB):
    """Position t of one layer.
      q [slices, 14, 16] f16: queries (latent slices, then rotary ones), packet order of the dims
      N [positions, 14 nl] f16: normalised latents of the earlier positions; row t is written here, K [positions, nr, 14] f16: rotary keys, row t already there
      craw [14 nl] f16: the new position's raw latent
      kb: the heads' biases, one value or [16]
    Returns o [nl, 14, 16] f16 (the B packets' values) and l [16]."""
    s = plan.shape
    nl, nr = s.nl, s.nr
    A = active_rows(plan, t)
    PW = plan.PW
    u = np.arange(t + 1)
    r, col, sl = place(plan, u)
    page = r * PW + col
    n_of = np.bincount(page, minlength=A * PW)
    table = np.full((A * PW, int(n_of.max())), -1)
    table[page, sl] = u
    owner = int(page[t])
    acc = np.zeros((A * PW, nl, D, NH), F32)
    lsum = np.zeros((A * PW, NH), F32)
    offs = [s.row(g) for g in range(s.slices)]
    c4, c3, c2, c1 = (F16(POLY[i]) for i in (3, 2, 1, 0))
    lat = lambda x: x.reshape(len(x), nl, D)
    # the new latent's factor: squares of each slice, the PE's fold, then the page reduce
    sq = craw.reshape(nl, D).astype(F32)
    sq = sq * sq
    sq[:, :7] = sq[:, :7] + sq[:, 7:]
    sq[:, :3] = sq[:, :3] + sq[:, 4:7]
    ss = (sq[:, 0] + sq[:, 2]) + (sq[:, 1] + sq[:, 3])
    ss = line_sum(plan.srd, list(ss[:, None]) + [np.zeros(1, F32)] * nr, offs)
    rc = rsqrt(ss * F32(1.0 / 512 if nl == 37 else 1.0 / (D * nl)) + F32(1e-6))[0]
    N[t] = (craw.astype(F32) * rc).astype(F16)
    for n in sorted(set(n_of.tolist()) - {0}):                             # pages with n filled slots, all at once
        pgs = np.nonzero(n_of == n)[0]
        for pg, raw in ((pgs[pgs != owner], False), (pgs[pgs == owner], True)):
            if not len(pg):
                continue
            pos = table[pg, :n].T                                          # [n, pages]
            assert (pos >= 0).all(), "slots are filled in order"
            C = chunk_len(n)
            for j0 in range(0, n, C):
                ps = pos[j0:j0 + C]
                m = len(ps)
                new = raw and j0 + C >= n
                parts = []
                for g in range(s.slices):
                    S = np.zeros((m, len(pg), NH), F16)
                    v = (lat(N[ps.ravel()])[:, g] if g < nl else K[ps.ravel(), g - nl]).reshape(m, len(pg), D)
                    if new and g < nl:
                        v = v.copy()
                        v[-1, 0] = craw.reshape(nl, D)[g]
                    for i in range(D):
                        S = fma16(S, v[:, :, i:i + 1], q[g, i])
                    S = S.astype(F32)
                    if new:
                        ex = S[-1:].copy() if g < nl else np.zeros_like(S[-1:])
                        if g < nl:
                            S[-1] = 0
                        S = np.concatenate([S, ex])
                    parts.append(S)
                y = line_sum(plan.srd, parts, offs)
                if new:
                    y[m - 1] = y[m - 1] + y[m] * rc
                    y = y[:m]
                nn = np.clip(np.rint(y), -32768, 32767).astype(F32)
                f = (y - nn).astype(F16)
                k = nn.max(0)                                              # [pages, 16]
                n16 = np.maximum(nn - k, F32(-60.0))
                e = fma16(c3, f, c4) * f
                for c in (c2, c1):
                    e = (e + c) * f
                e = add_exp((e + F16(1.0)).astype(F32), n16)
                kk = np.clip(k + kb, 0, KTOP).astype(int)
                p16 = e.astype(F16)
                if new:
                    p16[-1] = p16[-1] * F16(rc)                            # its latent is still the raw one
                tot = e[0]
                for j in range(1, m):
                    tot = tot + e[j]
                part = add_exp(tot, kk)
                lsum[pg] = part if j0 == 0 else lsum[pg] + part
                v = lat(N[ps.ravel()]).reshape(m, len(pg), nl, D)
                if new:
                    v = v.copy()
                    v[-1, 0] = craw.reshape(nl, D)
                a = np.zeros((len(pg), nl, D, NH), F16)
                for j in range(m):
                    a = fma16(a, v[j][..., None], p16[j][:, None, None, :])
                a = add_exp(a.astype(F32), np.broadcast_to(kk[:, None, None, :], a.shape))
                acc[pg] = a if j0 == 0 else acc[pg] + a
    acc, lsum = acc.reshape(A, PW, nl, D, NH), lsum.reshape(A, PW, NH)

    def chain(coll, x):                                                    # page rows from the farthest to the band
        rows = [line_sum(coll, list(x[k]), list(range(PW))) for k in range(A)]
        tot = rows[-1]
        for y in rows[-2::-1]:
            tot = y + tot
        return tot
    lt = chain(plan.ard[s.ctl], lsum)
    inv = reciprocal(lt)
    o = np.stack([(chain(plan.ard[g], acc[:, :, g]) * inv).astype(F16) for g in range(nl)])
    return o, lt


def exact(t, q, N, K):
    """The same attention in float64 on the same f16 inputs (normalised latents): [nl, 14, 16]."""
    nl = N.shape[1] // D
    y = N[:t + 1].astype(F64) @ q[:nl].reshape(-1, NH).astype(F64) + K[:t + 1].reshape(t + 1, -1).astype(F64) @ q[nl:].reshape(-1, NH).astype(F64)
    p = np.exp2(y - y.max(0))
    p /= p.sum(0)
    return (N[:t + 1].astype(F64).T @ p).reshape(nl, D, NH), y
