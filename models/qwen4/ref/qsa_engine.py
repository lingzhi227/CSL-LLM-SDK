"""Bit-exact twin of the pool of a sparse-attention layer and its band rows: csl/qsa/*.csl op by op (numpy), all pages
at once.  docs/qsa.md

f16 multiply-adds: computed exactly in f64 and rounded once, as the PE's @fmach does. The order of every sum that
rounds is the PEs' order; counts are exact in any order.
State of a pool: the words the PEs hold, [half 2][slice row h][page][slot][..], the newest block of every page in
f16, the index keys of the 4 groups, their factors.
"""
import numpy as np

from ..gen.qsa import CP, D, GROUPS, KB, KTOP, LM, NB, NH, POLY, ROPE, UP_SCALE, VSCALE

F16, F32, F64, U32, I16, U16 = np.float16, np.float32, np.float64, np.uint32, np.int16, np.uint16
C1, C2, C3 = (F16(c) for c in POLY)


def line_sum(coll, parts):
    """root's f32 sum of a row reduce, parts [offset, ...] (framework/csl/lib/collectives.csl)"""
    from framework.gen.collectives import reduction_feeds
    feeds = reduction_feeds(coll)
    val, order, todo = {}, [], [coll.root]
    while todo:
        o = todo.pop()
        order.append(o)
        todo += [feeds[o][k] for k in ("acc", "fwd") if k in feeds[o]]
    for o in reversed(order):
        y = parts[o]
        for k in ("acc", "fwd"):
            if k in feeds[o]: y = y + val.pop(feeds[o][k])
        val[o] = y
    return val[coll.root]


def fma16(acc, a, b): return (acc.astype(F64) + a.astype(F64) * b.astype(F64)).astype(F16)


def add_exp(x, k):
    """x 2^k by an integer add to the exponent field (high half)"""
    hi = ((x.view(U32) >> U32(16)) + ((np.asarray(k).astype(np.int64) << 7) & 0xFFFF).astype(U32)) & U32(0xFFFF)
    return ((hi << U32(16)) | (x.view(U32) & U32(0xFFFF))).view(F32)


def recip(x):
    x = F32(x)
    v = (U32(0x7EF31000) - np.array(x).view(U32)).view(F32)[()]
    for _ in range(4):
        e = F32(F32(2) - F32(x * v))
        v = F32(v * e)
    return v


# ---- FP8 (csl/qsa/att.csl): a byte read as an f16's sign, 4 lower exponent bits and 3 fraction bits is the code; value
# = code 2^(e - 15) ----
def unpack(w):
    """words u16 -> codes f16 of the first (high) and second (low) byte"""
    return (((w.astype(I16) >> 1).astype(U16)) & U16(0xBF80)).view(F16), (((w << U16(8)).astype(I16) >> 1).astype(U16) & U16(0xBF80)).view(F16)


def power(e): return (np.asarray(e).astype(U16) << U16(10)).view(F16)                     # 2^(e - 15)


def encode(x):
    """f16 [.., n] -> bytes u16 [.., n], exponents e [..]"""
    m = (x.view(U16) & 0x7FFF).max(-1)
    e = np.minimum((m >> 10) + 1, 29).astype(U16)
    y = (x * power(30 - e)[..., None]).astype(F16).view(U16)
    m = y & 0x7FFF
    return ((y >> 8) & 0x80) | ((m + 0x3F + ((m >> 7) & 1)) >> 7), e


# ---- kernels (csl/qsa/att.csl, wts.csl); leading axes are PEs ----
def index_sums(I, S, iq):
    """codes of the keys I [.., dim 16, slot] f16, their powers of two S [.., slot] f16, queries iq [dim 16][head 4] ->
    sums [.., head, slot] f32"""
    a = np.zeros((*I.shape[:-2], 4, I.shape[-1]), F16)
    for p in range(8):
        for d in (p, p + 8): a = fma16(a, I[..., None, d, :], iq[d][:, None])
    return (a * S[..., None, :]).astype(F16).astype(F32)


def score_chunk(K, q, rq):
    """K [.., dim 16, position 16], q [dim 16][head 8], factors rq f16 [8] -> scores [.., head, position] f32"""
    a = np.zeros((*K.shape[:-2], NH, K.shape[-1]), F16)
    for d in range(D): a = fma16(a, K[..., None, d, :], q[d][:, None])
    return a.astype(F32) * rq.astype(F32)[:, None]


def value_chunk(V, p, k8, n):
    """V [.., position 16, dim 16], weights p [.., head, position] f16, exponents k8 [.., head], n [..] positions that
    exist -> 2^k8 sums [.., head, dim] f32"""
    a = np.zeros((*p.shape[:-1], D), F16)
    for j in range(CP):
        a = np.where((j < np.asarray(n))[..., None, None], fma16(a, V[..., None, j, :], p[..., j, None]), a)
    return add_exp(a.astype(F32), np.broadcast_to(np.asarray(k8)[..., None], a.shape))


def weights(y):
    """scores of a chunk as base-2 logarithms y [.., head, position 16] f32 -> p [.., head, position] f16, exponents k8
    [.., head], 2^k8 sum p [.., head] f32"""
    kk = np.clip(np.rint(y.max(-1)), -32768, 32767).astype(F32)
    with np.errstate(over="ignore"): z = np.maximum((y - kk[..., None]).astype(F16), F16(-21))
    n = np.rint(z).astype(F16)
    f = F16(z - n)
    r = F16(F16(F16(F16(fma16(C2, f, C3) * f) + C1) * f) + F16(256))
    r = (r.view(I16) + (n.astype(I16) << 10)).astype(I16).view(F16)
    k8 = np.maximum(-np.maximum(F32(8 - KB) - kk, F32(-KTOP)), F32(0)).astype(int)
    w = r.reshape(*r.shape[:-1], 2, 2, 4)
    w = F16(w[..., 0, :] + w[..., 1, :]).reshape(*r.shape[:-1], 8).astype(F32)
    w = w[..., :4] + w[..., 4:]
    w = w[..., :2] + w[..., 2:]
    w = w[..., 0] + w[..., 1]
    return r, k8, add_exp(w, k8)


class Pool:
    def __init__(self, plan, limit=1e9, width=1.0):
        p = self.p = plan
        W, HR = p.W, p.HR
        # [.., K | V, 32 words], their exponents
        self.kv = np.zeros((2, HR, W, p.SF, 2, 32), U16)
        self.ex = np.zeros((2, HR, W, p.SF, 2), U16)
        # newest block
        self.rk = np.zeros((2, HR, W, D, 4), F16)
        self.rv = np.zeros((2, HR, W, 4, D), F16)
        self.ix = np.zeros((GROUPS, p.GR, W, 8, p.SG), U16)
        self.isc = np.zeros((GROUPS, p.GR, W, p.SG), F16)
        self.rb = np.zeros((GROUPS, W, p.SG), F32)
        self.part = np.zeros((GROUPS, p.GR, W, 4, 16), F16)
        self.limit, self.width = F32(limit), F32(width)
        self.info = {}

    def fill(self, seed):
        """the tests' contents, as fill.csl makes them from [seed of the PE]: seed [2][HR][page]; every array from a
        seed of its own"""
        p = self.p
        n = max(p.SF * 64, 8 * p.SG, 128)
        a = np.ones(n + 1, np.int64)
        c = np.zeros(n + 1, np.int64)
        for i in range(n):
            a[i + 1] = a[i] * 25173 & 0xFFFF
            c[i + 1] = (c[i] * 25173 + 13849) & 0xFFFF
        for half in (0, 1):
            for h in range(p.HR):
                x = lambda k, *s: ((seed[half, h] ^ k)[:, None] * a[None, 1:int(np.prod(s)) + 1]
                    + c[None, 1:int(np.prod(s)) + 1] & 0xFFFF).astype(U16).reshape(p.W, *s)
                some = lambda k, *s: ((x(k, *s) & 0x87FF) | 0x3800).view(F16)
                g, i = h // p.GR + 2 * half, h % p.GR
                self.kv[half, h] = x(0, p.SF, 2, 32)
                self.ex[half, h] = (x(0x3333, p.SF, 2) & 0x0303) + 0x0E0E
                self.ix[g, i] = x(0x1111, 8, p.SG)
                self.isc[g, i] = power((x(0x5555, p.SG) & 1) + 14)
                self.part[g, i] = some(0x2222, 4, 16)
                r = some(0x6666, 128)
                self.rk[half, h] = r[:, :64].reshape(p.W, D, 4)
                self.rv[half, h] = r[:, 64:].reshape(p.W, 2, 4, 8).transpose(0, 2, 1, 3).reshape(p.W, 4, D)
                b = np.arange(i * p.RS, min((i + 1) * p.RS, p.SG))
                self.rb[g][:, b] = (0x3F000000
                    + (x(0x4444, p.RS).astype(np.int64) << 8)).astype(U32).view(F32)[:, :len(b)]

    # ---- selection ----
    @staticmethod
    def scores(s_idx, riq, rb):
        """scores [page][slot of the group] from the sums [page][head 4][slot] and the keys' factors [page][slot]"""
        z = np.maximum(s_idx, F32(0)) * riq[None, :, None]
        return ((z[:, 0] + z[:, 1]) + z[:, 2] + z[:, 3]) * rb

    @staticmethod
    def bins(s, ne, lo, inv, cap):
        """histogram [NB] of the scores of the first ne[page] slots"""
        x = (s - lo) * inv
        x = -np.maximum(-np.maximum(x, F32(-1)), -cap)
        b = np.rint(x).astype(int)
        ok = (np.arange(s.shape[1])[None] < ne[:, None]) & (b >= 0) & (b < NB)
        return np.bincount(b[ok], minlength=NB)

    def threshold(self, S, NE, lo, inv):
        """S: per group the scores; returns the threshold and what happened"""
        K = F32(self.p.bud)
        count = lambda a, b, cap: sum(self.bins(S[g], NE[g], a, b, F32(cap)) for g in range(GROUPS)).astype(F32)
        def find(h, above):
            g, cum = 8, above
            hh = h.reshape(8, 8)
            while True:
                g -= 1
                gs = hh[g].sum()
                if cum + gs >= K or g == 0: break
                cum += gs
            i = 8
            while True:
                i -= 1
                b = hh[g, i]
                if cum + b >= K or i == 0: break
                cum += b
            return F32(8 * g + i), F32(b), F32(cum)
        wd = self.width
        h = count(lo, inv, NB - 1)
        j, b, cum = find(h, F32(0))
        rounds = 1
        first = int(b)
        if b > self.limit and cum + b >= K:
            wn = F32(wd * F32(0.015625))
            e = F32(lo + F32(F32(j - F32(.5)) * wd))
            lo = F32(e + F32(F32(.5) * wn))
            wd = wn
            inv = F32(inv * F32(64))
            rounds = 2
            h = count(lo, inv, NB)
            j, b, cum = find(h, cum)
        self.info.update(rounds=rounds, boundary=first)
        # fewer blocks above lo than the budget: all of them (of those with a score of 0 none)
        if cum + b < K: return max(lo, F32(1e-30))
        miss = F32(F32(K - cum) * recip(b))
        e = F32(lo + F32(F32(j + F32(.5)) * wd))
        return F32(e - F32(miss * wd))

    # ---- one position ----
    def store(self, t, ik, k, v, norm):
        """what stays of a position: K times its norm factor and V in the page's f16 block, its part of the block's
        index key, after the 4th position the key"""
        p = self.p
        pg, u = p.place(t)
        i4 = t & 3
        g = u & 3
        e = u >> 2
        s = [p.slice_of(h) for h in range(p.HR)]
        self.rk[:, :, pg, :, i4] = (k[:, s].astype(F32) * norm["r_k"][:, None, None]).astype(F16)
        self.rv[:, :, pg, i4] = v[:, s]
        self.part[g, :, pg, i4] = ik[2 * np.arange(p.GR) + (g & 1)]
        if i4 == 3:
            x = self.part[g, :, pg]
            b, ee = encode((((x[:, 0] + x[:, 1]) + x[:, 2]) + x[:, 3]) * F16(.25))
            self.ix[g, :, pg, :, e] = (b[:, :8] << U16(8)) | b[:, 8:]
            self.isc[g, :, pg, e] = power(ee)
            self.rb[g, pg, e] = norm["r_b"]

    def settle(self, t):
        """after a block's 4th position: the f16 block goes into its slot"""
        if t & 3 != 3: return
        pg, u = self.p.place(t)
        k = self.rk[:, :, pg].reshape(2, self.p.HR, 2, 32)
        v = self.rv[:, :, pg].reshape(2, self.p.HR, 4, 2, 8).transpose(0, 1, 3, 2, 4).reshape(2, self.p.HR, 2, 32)
        for i, x in enumerate((k, v)):
            b, e = encode(x.copy())
            self.kv[:, :, pg, u, i] = (b[:, :, 0] << U16(8)) | b[:, :, 1]
            self.ex[:, :, pg, u, i] = (e[:, :, 0] << U16(8)) | e[:, :, 1]

    def block(self, half, h, X, tab, i):
        """K (i = 0) [page][dim 16][block][position 4] or V [page][block][position 4][dim 16] of slots tab
        [page][block]"""
        hi, lo = unpack(self.kv[half, h, X[:, None], tab, i])
        e = self.ex[half, h, X[:, None], tab, i]
        hi = (hi * power(e >> 8)[..., None]).astype(F16)
        lo = (lo * power(e & 0xFF)[..., None]).astype(F16)
        n = tab.shape
        return np.concatenate([hi.reshape(*n, 8, 4), lo.reshape(*n, 8, 4)], 2).transpose(0, 2, 1,
            3) if i == 0 else np.concatenate([hi.reshape(*n, 4, 8), lo.reshape(*n, 4, 8)], 3)

    def step(self, t, iq, ik, q, k, v, norm):
        """the packets by KV slice s: iq [HR][16][4], ik [HR][16] (index dims 16 (s div 2) .. + 15; a region sends the
        same ones down its 2 trunks), q [2][HR][16][8 heads], k, v [2][HR][16], all f16;
        norm: dict r_b lo inv r_iq[4] r_q[2][8] r_k[2] f32.
        Returns a [2][HR slice s][head 8][dim 16] f32 and l [2][8] f32 as they leave the rows' roots."""
        p = self.p
        W, HR, GR = p.W, p.HR, p.GR
        pg, u = p.place(t)
        i4 = t & 3
        col = np.arange(W)
        own = col == pg
        np_ = u + ((col < pg) | (own & (i4 == 3))).astype(int)
        tail = np.where(own & (i4 < 3), i4 + 1, 0)
        sel = ((t + 1) >> 2) > p.bud
        hs = [p.slice_of(h) for h in range(HR)]
        self.store(t, ik, k, v, norm)
        NE = [np.maximum((np_ + GROUPS - 1 - j) >> 2, 0) for j in range(GROUPS)]
        self.info = dict(sel=sel)
        if sel:
            S = []
            for j in range(GROUPS):
                x = [index_sums(np.concatenate(unpack(self.ix[j, i]), 1), self.isc[j, i], iq[2 * i + (j & 1)])
                    for i in range(GR)]
                tot = np.zeros((W, 4, p.SG), F32)
                # slots RS i .. of the group end at its slice i: own + what comes from outside, + what comes from inside
                for i in range(GR):
                    e = slice(i * p.RS, (i + 1) * p.RS)
                    y = x[i][..., e]
                    a = None
                    for r in range(i): a = x[r][..., e] if a is None else x[r][..., e] + a
                    if a is not None: y = y + a
                    a = None
                    for r in range(GR - 1, i, -1): a = x[r][..., e] if a is None else x[r][..., e] + a
                    tot[..., e] = y if a is None else y + a
                S.append(self.scores(tot, norm["r_iq"], self.rb[j]))
            th = self.threshold(S, NE, norm["lo"], norm["inv"])
            # oldest first
            lists = [sorted(GROUPS * e + j for j in range(GROUPS) for e in range(NE[j][x]) if S[j][x, e] >= th)[:LM]
                for x in range(W)]
            self.info.update(th=float(th), chosen=sum(map(len, lists)), fullest=max(map(len, lists)), S=S, NE=NE)
        else: lists = [list(range(n)) for n in np_]
        slots = [l + ([u] if tail[x] else []) for x, l in enumerate(lists)]
        nb = np.array([len(s) for s in slots])
        npos = nb * 4 - np.where(tail > 0, 4 - tail, 0)
        fresh = slots[pg].index(u) if u in slots[pg] else -1
        acc = np.zeros((2, HR, W, NH, D), F32)
        l = np.zeros((2, W, NH), F32)
        for c in range(-(-int(nb.max(initial=0)) // 4)):
            X = np.flatnonzero(nb > 4 * c)
            val = np.minimum(npos[X] - 16 * c, CP)
            tab = np.zeros((len(X), 4), int)
            f = fresh - 4 * c if fresh // 4 == c else -1
            for a, x in enumerate(X):
                s = slots[x][4 * c:4 * c + 4]
                tab[a, :len(s)] = s
            for half in (0, 1):
                y = None
                for h in range(HR):
                    K = self.block(half, h, X, tab, 0)
                    if f >= 0: K[np.flatnonzero(X == pg)[0], :, f] = self.rk[half, h, pg]
                    a = score_chunk(K.reshape(len(X), D, CP), q[half, hs[h]], norm["r_q"][half].astype(F16))
                    y = a if y is None else a + y
                y = np.where(np.arange(CP) < val[:, None, None], y, F32(-1e9))
                r, k8, w = weights(y)
                l[half, X] = l[half, X] + w
                for h in range(HR):
                    V = self.block(half, h, X, tab, 1)
                    if f >= 0: V[np.flatnonzero(X == pg)[0], f] = self.rv[half, h, pg]
                    a = value_chunk(V.reshape(len(X), CP, D), r, k8, val)
                    acc[half, h, X] = a if c == 0 else acc[half, h, X] + a
        self.settle(t)
        # fp: a page with the most blocks
        self.info.update(chunks=int(-(-nb.max(initial=0) // 4)), positions=int(npos.sum()), fp=int(nb.argmax()))
        A = np.stack([np.stack([line_sum(p.ard[half, hs[h]], acc[half, h]) for h in np.argsort(hs)])
            for half in (0, 1)])
        L = line_sum(p.lrd, np.concatenate([l[0], l[1]], 1)).reshape(2, NH)
        return A, L


# ---- the pool's choice of blocks for a reference that uses other arithmetic (ref/model.py Model(select=...),
# tests/gate_long.py) ----
def pool_threshold(s, K, width, limit, lo=0.0):
    """Pool.threshold on the scores s [blocks] of one position (all of them, flat): one histogram of NB bins over lo ..
    lo + NB width, interpolated inside the bin of the K-th block; a second one inside that bin if it holds more than
    `limit` blocks. Blocks with s >= the result are chosen"""
    s = np.asarray(s, F32)
    K, width, limit, lo = F32(K), F32(width), F32(limit), F32(lo)
    inv = F32(F32(1) / width)
    def count(a, b, cap):
        x = (s - a) * b
        x = -np.maximum(-np.maximum(x, F32(-1)), -F32(cap))
        bb = np.rint(x).astype(int)
        ok = (bb >= 0) & (bb < NB)
        return np.bincount(bb[ok], minlength=NB).astype(F32)

    def find(h, above):
        g, cum = 8, above
        hh = h.reshape(8, 8)
        while True:
            g -= 1
            gs = hh[g].sum()
            if cum + gs >= K or g == 0: break
            cum += gs
        i = 8
        while True:
            i -= 1
            b = hh[g, i]
            if cum + b >= K or i == 0: break
            cum += b
        return F32(8 * g + i), F32(b), F32(cum)
    wd = width
    h = count(lo, inv, NB - 1)
    j, b, cum = find(h, F32(0))
    if b > limit and cum + b >= K:
        wn = F32(wd * F32(0.015625))
        e = F32(lo + F32(F32(j - F32(.5)) * wd))
        lo = F32(e + F32(F32(.5) * wn))
        wd = wn
        inv = F32(inv * F32(64))
        h = count(lo, inv, NB)
        j, b, cum = find(h, cum)
    if cum + b < K: return max(lo, F32(1e-30))
    miss = F32(F32(K - cum) * recip(b))
    e = F32(lo + F32(F32(j + F32(.5)) * wd))
    return F32(e - F32(miss * wd))


def pool_choice(s, width, limit, K=512, W=129):
    """the blocks [ascending] the pool attends to among those with scores s [blocks]: s >= pool_threshold, at most LM
    per page (block mod W), the oldest first"""
    s = np.asarray(s, F32)
    ch = np.flatnonzero(s >= pool_threshold(s, K, width, limit))
    page = ch % W
    keep = np.ones(len(ch), bool)
    for pg in np.unique(page):
        k = np.flatnonzero(page == pg)
        if len(k) > LM: keep[k[LM:]] = False
    return ch[keep]


# ---- the band rows (csl/qsa/{band,norm,back}.csl) ----
R = {k: F32(v) for k, v in ROPE.items()}
def cos_sin(th):
    """framework/csl/lib/rope_math.csl for angles th f32"""
    rne = lambda x: (x + R["magic"]) - R["magic"]
    kf = rne(th * R["two_over_pi"])
    r = (((th - kf * R["p1"]) - kf * R["p2"]) - kf * R["p3"]) - kf * R["p4"]
    z = r * r
    one, h, q = F32(1), F32(.5), F32(.25)
    s = ((z * R["s3"] + R["s2"]) * z + R["s1"]) * z * r + r
    c = (one - z * h) + ((z * R["c3"] + R["c2"]) * z + R["c1"]) * z * z
    fl = rne(kf * h - q)
    q0 = kf - (fl + fl)
    u = rne(fl * h - q)
    q1 = fl - (u + u)
    q1 = q1 + q1
    A = (one - q0) * (one - q1)
    B = q0 * (q1 - one)
    return c * A + s * B, s * A - c * B


def newton(x, start, f, n=3):
    y = start(x.view(U32)).view(F32)
    for _ in range(n): y = f(x, y)
    return y

def rsqrt(x):
    return newton(x, lambda b: (U32(0x5F37) - (b >> U32(17))) << U32(16), lambda x,
        y: y * (F32(1.5) - (y * y) * (x * F32(.5))), 2)

def recip3(x): return newton(x, lambda b: U32(0x7EF31000) - b, lambda x, y: y * (F32(2) - x * y))


class Band:
    """rows 0 and 1 of a pool: from the region's raw sums of a position to the pool's packets, and from its sums to the
    attention output. w: 1 + weight of the norms: q, k [2 N], iq, ik [N] f32"""
    def __init__(self, plan, w, freq, lo, inv, eps=1e-6, vscale=VSCALE):
        p = self.p = plan
        N = p.N
        self.kd = np.array([p.kv_dims(j) for j in range(N)])
        self.ev = np.arange(0, N, 2)
        self.xd = np.array([p.ix_dims(j) for j in self.ev])
        n = N // 4
        self.n = n
        self.w = {k: np.asarray(v, F32) for k, v in w.items()}
        self.lo, self.inv, self.eps, self.vs = F32(lo), F32(inv), F32(eps), F32(vscale)
        f = np.asarray(freq, F32)
        self.fq = np.zeros(N, F32)
        self.fq[:n] = f[:n]
        self.rx = self.xd[:, 0] < n
        self.fi = np.where(self.rx, f[self.xd[:, 0] % n], 0).astype(F32)
        self.ring = np.zeros((16, N), F32)

    def constants(self):
        """host symbol c32 of rows 0 and 1 [2][W][16]"""
        p = self.p
        c = np.zeros((2, p.W, 16), F32)
        X = [p.x_of(j) for j in range(p.N)]
        c[0, X, 4:6] = self.w["q"][self.kd]
        c[0, X, 6:8] = self.w["k"][self.kd]
        c[0, X, 8] = self.fq
        c[0, X, 11] = self.vs
        e = [p.x_of(j) for j in self.ev]
        c[0, e, 0:2] = self.w["iq"][self.xd]
        c[0, e, 2:4] = self.w["ik"][self.xd]
        c[0, e, 9] = self.fi
        c[0, p.XC, :3] = self.lo, self.inv, self.eps
        c[1, :, 0] = F32(UP_SCALE) / self.vs
        return c

    @staticmethod
    def rotate(x, w, on, th):
        """pairs x [.., column, 2] times the weights w [column, 2], where `on` rotated by the angles th [column]"""
        c, s = cos_sin(th)
        w0, w1 = w[:, 0], w[:, 1]
        return np.where(on[:, None], np.stack([x[..., 0] * (w0 * c) - x[..., 1] * (w1 * s), x[..., 1] * (w1 * c)
            + x[..., 0] * (w0 * s)], -1), x * w)

    def down(self, t, q, k, v, iq, ik):
        """raw sums f32: q [16][2 N], k, v [2][2 N], iq [4][N], ik [N] -> arguments of Pool.step after t"""
        p = self.p
        N, HR = p.N, p.HR
        q, k, v, iq, ikc = q[:, self.kd], k[:, self.kd], v[:, self.kd], iq[:, self.xd], ik[self.xd]
        sq = np.zeros((p.W, 25), F32)
        X = [p.x_of(j) for j in range(N)]
        E_ = [p.x_of(j) for j in self.ev]
        self.ring[t & 15] = ik
        two = lambda x: x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1]
        sq[X, :16] = two(q).T
        sq[X, 16:18] = two(k).T
        sq[E_, 18:22] = two(iq).T
        if t & 3 == 3:
            r = self.ring[[(t - 3 + i) & 15 for i in range(4)]][:, self.xd]
            sq[E_, 22] = two(((r[0] + r[1]) + r[2]) + r[3]) * F32(.0625)
        pg, u = p.place(t)
        sq[p.x_of(p.XC - 1), 23:] = F32(t), F32((pg << 16) | u)
        tf, tb = F32(t), F32(t & ~3)
        on = np.arange(N) < self.n
        q = self.rotate(q, self.w["q"][self.kd], on, self.fq * tf)
        k = self.rotate(k, self.w["k"][self.kd], on, self.fq * tf)
        v = v * self.vs
        iq = self.rotate(iq, self.w["iq"][self.xd], self.rx, self.fi * tf)
        ikc = self.rotate(ikc, self.w["ik"][self.xd], self.rx, self.fi * tb)
        # [.., block of 16 columns -> its 2 slices][index dim 16]
        blk = lambda x: np.repeat(x.reshape(*x.shape[:-2], N // 16, 16).astype(F16), 2, -2)
        sl = lambda x: x.reshape(*x.shape[:-2], HR, D).astype(F16)
        return blk(iq).transpose(1, 2, 0), blk(ikc), np.stack([sl(q[8 * g:8 * g + 8]).transpose(1, 2, 0)
            for g in (0, 1)]), sl(k), sl(v), self.norm(line_sum(p.nrd, sq))

    def norm(self, s):
        d = np.full(23, F32(1 / (2 * self.p.N)), F32)
        d[18:] = F32(1 / self.p.N)
        r = rsqrt(s[:23] * d + self.eps)
        return dict(r_b=r[22], lo=self.lo, inv=self.inv, r_iq=r[18:22], r_q=(r[:16] * F32(self.p.rq)).reshape(2, 8),
            r_k=r[16:18])

    def up(self, A, L):
        """-> the words of the link up: UP_SCALE times the attention output before its gate, f16 [head 16][2 N]"""
        r = recip3(L.ravel()) * (F32(UP_SCALE) / self.vs)
        o = np.zeros((16, 2 * self.p.N), F16)
        x = (A.transpose(0, 2, 1, 3).reshape(16, self.p.HR, D) * r[:, None, None]).reshape(16, self.p.N, 2)
        o[:, self.kd] = x.astype(F16)
        return o
