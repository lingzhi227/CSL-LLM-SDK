"""The arithmetic of the attention band and the KV pool (csl/{band,scan,weights}.csl) op by op in numpy, and a whole attention step in the order of the generated plan (gen/pool.py).

f16 sums: every multiply-add is computed in f64 (exact) and rounded once, as the PE's @fmach does. Pages and slots of a position come from the fill rule written here a second time (closed forms, no counters).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

F32, F16, F64, U32, U16 = np.float32, np.float16, np.float64, np.uint32, np.uint16
D = 16                                                                     # dims of a slice
KB = 64                                                                    # ks = k + KB >= 0: the largest score of a chunk is between -64 and 64 (log2)
PRE = 2.0 ** -24                                                           # factor of the widening of the values: acc = 2^(KB + log2 PRE) = 2^40 times the sum of the weighted values
HIDE = -1000.0                                                             # score of a slot outside the window
POLY = (0.6931217908859253, 0.240247443318367, 0.05591786280274391, 0.009570102207362652)      # 2^f = 1 + f (c1 + f (c2 + ..)), |f| <= 1/2 (GPT-OSS, fitted)


def fma16(acc, a, b):
    """f16 accumulator + a * b with one rounding."""
    return (acc.astype(F64) + a.astype(F64) * b.astype(F64)).astype(F16)


def add_exp(x, k):
    """f32 x * 2^k as the PE does it: an integer add to the exponent field in the high half."""
    hi = ((x.view(U32) >> U32(16)) + ((np.asarray(k).astype(np.int64) << 7) & 0xFFFF).astype(U32)) & U32(0xFFFF)
    return ((hi << U32(16)) | (x.view(U32) & U32(0xFFFF))).view(F32)


# ---- csl/fill.csl, csl/chunks.csl
NSEG, CM, ONE = 16, 16, 6


class Fill:
    """Which page and slot a position has. Pages are (page row, rank); segs: (r0, r1, c0, c1, n) of the global layers; ring: (page rows, ranks, slots); kinds: one letter per attention layer of a pass, w or g."""

    def __init__(self, kinds, segs, ring, win):
        self.kinds, self.segs, self.ring, self.win = kinds, [tuple(int(v) for v in x) for x in segs], tuple(ring), win
        self.WR, self.WP, self.S = self.ring
        self.P = self.WR * self.WP
        self.RING = self.P * self.S
        assert set(kinds) <= {"w", "g"} and len(self.segs) <= NSEG
        assert 0 <= self.RING - win <= self.P <= win and self.S >= 1, "the ring: at most one hidden slot per page, at least one visible"
        self.rows, self.ranks = max([b for _, b, *_ in self.segs] + [self.WR]), max([d for _, _, _, d, _ in self.segs] + [self.WP])
        depth = np.zeros((self.rows, self.ranks), int)
        for a, b, c, d, n in self.segs: depth[a:b, c:d] += n
        self.SF = int(depth.max())
        self.positions = sum((b - a) * (d - c) * n for a, b, c, d, n in self.segs)

    def conf(self):
        """`conf` of csl/fill.csl, u16"""
        mask = sum(1 << i for i, k in enumerate(self.kinds) if k == "g")
        head = [len(self.kinds), mask, self.SF, self.S, self.WR, self.WP, self.win, len(self.segs), self.P, self.RING, 0, 0]
        cols = np.zeros((7, NSEG), int)
        far = 0
        for i, (a, b, c, d, n) in enumerate(self.segs):
            far = max(far, b)
            cols[:, i] = a, b, c, d, n, (b - a) * (d - c), far
        v = np.concatenate([head, cols.ravel()])
        assert (v >= 0).all() and (v < 65536).all()
        return v.astype(U16)

    def layer_at(self, l):
        """word offsets of layer l's K and V in a cache PE's `kv`, and the slots between them (csl/cache.csl)"""
        g = self.kinds.count("g")
        i = self.kinds[:l].count(self.kinds[l])
        sl = self.SF if self.kinds[l] == "g" else self.S
        at = (0 if self.kinds[l] == "g" else g * self.SF * 2 * D) + i * sl * 2 * D
        return at, at + sl * D, sl

    def key_at(self, l, j, i):
        """word of dim i of slot j (arrays) in layer l's K, counted from K's first word: a window layer's slot after slot, a global layer's in blocks of 32, 48, 48, .. slots, dim after dim (csl/chunks.csl)"""
        j = np.asarray(j)
        if self.kinds[l] == "w": return j * D + i
        first = np.where(j < 2 * CM, 0, 2 * CM + (j - 2 * CM) // (3 * CM) * (3 * CM))
        room = np.minimum(np.where(j < 2 * CM, 2 * CM, 3 * CM), self.SF - first)
        return first * D + i * room + (j - first)

    @property
    def words(self): return self.kinds.count("g") * self.SF * 2 * D + self.kinds.count("w") * self.S * 2 * D

    def place(self, t, kind):
        """(page row, rank, slot) of position t (an array)"""
        t = np.asarray(t)
        if kind == "w":
            e = t % self.RING
            return e % self.P // self.WP, e % self.P % self.WP, e // self.P
        row, rank, slot = np.full(t.shape, -1), np.zeros_like(t), np.zeros_like(t)
        base = np.zeros((self.rows, self.ranks), int)
        at = 0
        for a, b, c, d, n in self.segs:
            N = (b - a) * (d - c)
            u = t - at
            here = (u >= 0) & (u < N * n)
            page = np.where(here, u % N, 0)
            r, q = a + page // (d - c), c + page % (d - c)
            row, rank, slot = np.where(here, r, row), np.where(here, q, rank), np.where(here, u // N + base[r, q], slot)
            at += N * n
            base[a:b, c:d] += n
        assert (row >= 0).all(), "position beyond the pool"
        return row, rank, slot

    def active(self, t, kind):
        """page rows that take part at t"""
        if kind == "w": return self.WR
        r = at = 0
        for a, b, c, d, n in self.segs:
            r = max(r, b); at += (b - a) * (d - c) * n
            if t < at: return r
        raise ValueError(t)

    def table(self, t, kind):
        """position in every slot of every page at position t: [rows, ranks, slots], -1 where there is none; and the mask of the visible ones"""
        u = np.arange(0 if kind == "g" else max(0, t - self.RING + 1), t + 1)
        r, c, s = self.place(u, kind)
        tab = np.full((self.active(t, kind), self.ranks, self.SF if kind == "g" else self.S), -1)
        tab[r, c, s] = u
        return tab, (tab >= 0) & ((kind == "g") | (tab > t - self.win))


def chunk_len(n): return n if n <= ONE else (n + 1) // 2 if n <= 2 * CM else CM


# ---- csl/scan.csl: arrays [slots, ..., ] of one slice; the dots are pages
def scores(K, q):
    """K [m, ..., 16] f16, q [16, NH] f16 -> [m, ..., NH] f32"""
    s = np.zeros((*K.shape[:-1], q.shape[1]), F16)
    for i in range(D):
        s = fma16(s, K[..., i:i + 1], q[i])
    return s.astype(F32)


def values(V, p, k):
    """V [m, ..., 16] f16, weights p [m, ..., NH] f16, k [..., NH] -> [..., 16, NH] f32 with the factor 2^(KB) PRE"""
    a = np.zeros((*V.shape[1:], p.shape[-1]), F16)
    for j in range(len(V)):
        a = fma16(a, V[j][..., None], p[j][..., None, :])
    a = F32(0) + a.astype(F32) * F32(PRE)                                   # (a multiply-add onto zero: -0 becomes +0)
    return add_exp(a, np.broadcast_to((k + KB)[..., None, :], a.shape))


# ---- csl/weights.csl
def consts(hd, qk=3.87, eps=1e-5):
    """E2, CY, RK of csl/weights.csl for heads of hd dims"""
    return float(F32(eps * hd / 2)), float(F32(qk * np.log2(np.e))), float(F32(hd ** .5))


def factors(ss, E2, CY, RK):
    """sums of squares [NH queries | newest key] f32 -> fq [NH], rk"""
    h = ss * F32(0.5) + F32(E2)
    y = (((U32(0x5EF7) - (h.view(U32) >> U32(17))) & U32(0xFFFF)) << U32(16)).view(F32)
    for _ in range(2):
        y = y * (F32(1.5) - (h * y) * y)
    return y[:-1] * F32(CY), y[-1] * F32(RK)


def weigh(S, fq, rk, new=None, hide=None):
    """scores [m, ..., NH] f32 of a chunk -> weights p [m, ..., NH] f16, k [..., NH] int, sum of the weights times 2^k [..., NH] f32. new, hide: slots (hide may differ between pages: an array, -1 = none)"""
    y = S.copy()
    if new is not None: y[new] = y[new] * rk
    y = y * fq
    if hide is not None:
        j = np.arange(len(y)).reshape(-1, *[1] * (y.ndim - 1))
        y = np.where(j == np.asarray(hide)[None, ..., None], F32(HIDE), y)
    n = np.rint(y)
    g = (y - n).astype(F16)
    k = n.max(0)
    s = np.exp2(np.maximum(n - k + 15, 0) - 15).astype(F16) * (n - k + 15 > 0)
    s = s.astype(F16)
    c4, c3, c2, c1 = (F16(POLY[i]) for i in (3, 2, 1, 0))
    w = fma16(c3, g, c4) * g
    w = (w + c2) * g
    w = (w + c1) * g
    p = (w + F16(1.0)) * s
    tot = p[0].astype(F32)
    for j in range(1, len(p)):
        tot = tot + p[j].astype(F32)
    return p, k.astype(int), add_exp(tot, k)


# ---- csl/band.csl
def squares(x):
    """sum of x^2 over the last axis (8 or 16 values), by halving, f32"""
    y = x * x
    if y.shape[-1] == 16: y = y[..., :8] + y[..., 8:]
    y = y[..., :4] + y[..., 4:]
    return (y[..., 0] + y[..., 2]) + (y[..., 1] + y[..., 3])


def band_in(kind, sums, r, c, t, inv=None):
    """A band PE's sums (8: 'q', 16: 'k', 'v') -> its f16 values in packet order, and their sum of squares. inv: the pairs' frequencies in a window layer, None in a global one"""
    x = sums * F32(F32(r) * F32(c))
    ss = squares(x) if kind != "v" else F32(0)
    if inv is not None and kind != "v":
        from models.muse.ref import rope
        co, si = rope.cos_sin(t, inv)
        n = len(inv)
        x = np.concatenate([x[:n] * co, x[n:] * co]) + np.concatenate([x[n:] * -si, x[:n] * si])
    if kind == "k": x = np.concatenate([x[0:4], x[8:12], x[4:8], x[12:16]])
    return x.astype(F16), ss


def reciprocal(l):
    r = (U32(0x7EF311C7) - l.view(U32)).view(F32)
    for _ in range(3): r = r * (F32(2.0) - l * r)
    return r


# ---- a step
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


def step(plan, fill, g, kind, t, q, ssq, K, V, ssk, info=None):
    """Position t of one layer (kind 'w' or 'g') in KV group g.
      q [ns, 16, NH] f16 (the packet's order of the dims), ssq [ns, 2, NH] f32: squares of the halves e; ssk [ns] f32
      K, V [positions, ns, 16] f16: rows 0 .. t - 1 as stored (K normalised), row t the new raw key and the new value; K[t] is replaced by its normalised form
    Returns o [ns, 16, NH] f16 and l [NH]."""
    from models.muse.gen.pool import factor_consts
    ns, NH = q.shape[0], q.shape[2]
    A, PG = fill.active(t, kind), plan.PG
    tab, vis = fill.table(t, kind)
    tab = tab[:A].reshape(A * fill.ranks, -1)
    vis = vis[:A].reshape(tab.shape)
    n_of = (tab >= 0).sum(1)
    owner = int(np.nonzero((tab == t).any(1))[0][0])
    acc, lsum = np.zeros((A * fill.ranks, ns, D, NH), F32), np.zeros((A * fill.ranks, NH), F32)
    rows = [plan.row_of(c) for c in range(ns)]
    f = factor_consts(D * ns)
    fq, rk = factors(line_sum(plan.srd, np.concatenate([ssq[:, 1] + ssq[:, 0], ssk[:, None]], 1), rows), f["E2"], f["CY"], f["RK"])
    kmax, kmin, amax = -1000, 1000, 0.0
    for n in sorted(set(n_of.tolist()) - {0}):                             # pages with n slots, all at once; the owner apart
        pgs = np.nonzero(n_of == n)[0]
        for pg, own in ((pgs[pgs != owner], False), (pgs[pgs == owner], True)):
            if not len(pg): continue
            pos = tab[pg, :n].T                                            # [n, pages]
            assert (pos >= 0).all(), "slots are filled in order"
            new = int(np.nonzero(pos[:, 0] == t)[0][0]) if own else None
            hid = np.where((~vis[pg, :n]).any(1), (~vis[pg, :n]).argmax(1), -1)
            C = chunk_len(n)
            for j0 in range(0, n, C):
                ps = pos[j0:j0 + C]
                last = j0 + C >= n
                S = line_sum(plan.srd, [scores(K[ps, c], q[c]) for c in range(ns)], rows)
                p, k, lc = weigh(S, fq, rk, new - j0 if own and last else None, hid if (hid >= 0).any() else None)
                kmax, kmin = max(kmax, int(k.max())), min(kmin, int(k.min()))
                lsum[pg] = lc if j0 == 0 else lsum[pg] + lc
                for c in range(ns):
                    a = values(V[ps, c], p, k)
                    amax = max(amax, float(np.abs(a).max()))
                    acc[pg, c] = a if j0 == 0 else acc[pg, c] + a
    col = [plan.rank[g].index(r) for r in range(fill.ranks)]               # rank -> column of the group

    def chain(coll, x):                                                    # page rows from the farthest to the band; x [A, ranks, ...]
        full = np.zeros((A, PG, *x.shape[2:]), F32)
        full[:, col] = x
        sums = [line_sum(coll, list(full[k]), list(range(PG))) for k in range(A)]
        tot = sums[-1]
        for y in sums[-2::-1]: tot = y + tot
        big.append(float(np.abs(tot).max()))
        return tot
    big = []
    acc, lsum = acc.reshape(A, fill.ranks, ns, D, NH), lsum.reshape(A, fill.ranks, NH)
    lt = chain(plan.lrd[g], lsum)
    out = reciprocal(lt) * F32(2.0 ** -40)
    o = np.stack([(chain(plan.ard[g, c], acc[:, :, c]) * out).astype(F16) for c in range(ns)])
    K[t] = (K[t].astype(F32) * rk).astype(F16)
    if info is not None: info.update(k_max=max(kmax, info.get("k_max", -1000)), k_min=min(kmin, info.get("k_min", 1000)), l=lt, acc_chunk=max(amax, info.get("acc_chunk", 0.0)), acc_all=max(big[1:] + [info.get("acc_all", 0.0)]))
    return o, lt


def exact(fill, kind, t, q, K, V, qk):
    """The published formula in float64 on the same f16 inputs: q [ns, 16, NH] raw, K as after step() (normalised), V: [ns, 16, NH], and the scores in log2 [positions, NH]"""
    first = 0 if kind == "g" else max(0, t - fill.win + 1)
    ns, _, NH = q.shape
    Q = q.astype(F64).reshape(-1, NH)
    Q = Q / np.sqrt((Q * Q).mean(0) + 1e-5) * qk
    s = K[first:t + 1].astype(F64).reshape(t + 1 - first, -1) @ Q / np.sqrt(D * ns)
    p = np.exp(s - s.max(0)); p /= p.sum(0)
    return (V[first:t + 1].astype(F64).reshape(t + 1 - first, -1).T @ p).reshape(ns, D, NH), s * np.log2(np.e)
