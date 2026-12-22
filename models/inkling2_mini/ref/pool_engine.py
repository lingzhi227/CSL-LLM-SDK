"""Twin of the band, the ring and the old pool: csl/{band,bslice,bsoft,rcache,rsoftmax,ocache,osoftmax}.csl op by op (numpy), so the device must agree bit for bit. One KV head.

Works on the layers' records (gen/pack.py Attention) and on distances written down here independently of csl/rfill.csl and of the order of the tables in the PEs. `tests/make_pool.py` compares it with ref/model.py.
Axes: s slice, c column of a slice, p page, j slot, h query head, i dim of a slice.
"""
import numpy as np

from models.inkling2_mini.host.arith import F16, F32, U32, exps, exps_any, fmac, fold, inverse, line_sum
from ..gen.pool import GROUP, column_of
from ..gen.pool_data import taps

YMIN, PS, HK = F32(-110), 5, 16
CEXP = F32(1.4426950408889634)


def rsqrt(x):
    """csl/bsoft.csl"""
    x = np.asarray(x, F32)
    y = (np.uint32(0x5F3759DF) - (x.view(U32) >> np.uint32(1))).view(F32)
    for _ in range(3): y = y * (F32(1.5) - (x * F32(0.5)) * (y * y))
    return y


def sigmoid(z):
    """csl/lib/vexp2.csl"""
    d = F32(1) + exps_any(np.maximum(np.asarray(z, F32), F32(-80)) * -CEXP)
    y = ((np.uint32(0x7EF3) - (d.view(U32) >> np.uint32(16))) << np.uint32(16)).view(F32)
    for _ in range(3): y = y * (F32(2) - d * y)
    return y


def weights(y, fv, half=F16):
    """csl/rweights.csl for all pages: y [p][h][j], fv [p][j] -> g [p][h], w [p][h][j] f16, l [p][h]"""
    e = exps(np.maximum(y, YMIN))
    l = fold(e)
    k = (l.view(U32) >> 23).astype(np.int64) - 127
    two = lambda x: ((x + 127) << 23).astype(U32).view(F32)
    return two(k - PS), ((e * fv[:, None]) * two(PS - k)[..., None]).astype(half), l


def chunk_weights(y, fv, cm, half=F16):
    """csl/oweights.csl: y, fv [.., m], scores times log2 e and factors of a chunk -> g [..], w [.., m], the sum [..] (over cm values, zeros behind the m)"""
    e = exps(np.maximum(y, YMIN))
    l = fold(np.concatenate([e, np.zeros((*e.shape[:-1], cm - e.shape[-1]), F32)], -1))
    k = (np.asarray(l).view(U32) >> U32(23)).astype(np.int64) - 127
    two = lambda x: ((x + 127) << 23).astype(U32).view(F32)
    return two(k - PS), ((e * fv) * two(PS - k)[..., None]).astype(half), l


def chain(parts):
    """a line of additions: the first PE's value, then every next one's own + what comes in"""
    y = parts[0]
    for p in parts[1:]: y = p + y
    return y


def clip(n, limit2, limit): return F32(1) if n <= F32(limit2) else F32(limit) * rsqrt(F32(n))


class Head:
    """KV head g of a region: what the PEs keep, and one step. half: what the device keeps and sends in 16 bits (f32: to see how much of an error is the format's)"""

    def __init__(self, pool, layers, ka, g=0, half=F16):
        self.half = half
        self.P, self.S, self.win, self.LA, self.L, self.ka = pool.P, pool.S, pool.win, pool.LA, layers, [F32(k) for k in ka]
        d = slice(128 * g, 128 * g + 128)
        self.taps = [np.concatenate([taps(L, w)[:, d].reshape(4, 8, 4, 4) for w in "kv"], -1) for L in layers]          # [lag][s][c][k 4 | v 4]
        self.table = [np.concatenate([L.table, np.zeros((16, max(0, self.P * self.S - L.table.shape[1])), F32)], 1).astype(half) for L in layers]
        n = pool.LA * pool.passes
        self.raw = np.zeros((n, HK, 8, 4, 8), F32)
        self.K, self.V = np.zeros((2, n, 8, self.P, self.S, 16), half)
        self.fk, self.fv = np.zeros((2, n, self.P, self.S), F32)
        self.PO, self.SP, self.CM, self.tree = 4 * pool.L, pool.SP, pool.CM, pool.tree if pool.L else None                    # old pool: pages, slots per pass, of a chunk
        if pool.L:
            self.oK, self.oV = np.zeros((2, pool.passes, 8, self.PO, self.SP, 16), half)
            self.ofk, self.ofv = np.zeros((2, pool.passes, self.PO, self.SP), F32)
        self.cols = np.array([[column_of(s, c) for c in range(4)] for s in range(8)])

    def step(self, app, layer, pos, r, sums):
        """sums [36][32] f32, r (rq, rk, rv) -> what goes up, [36][12] f16, and intermediate values"""
        P, S, L, ka, half = self.P, self.S, self.L[layer], self.ka[layer], self.half
        rq, rk, rv = (F32(F32(x) * ka) for x in r)
        sums = np.asarray(sums, F32)
        # ---- band: slices ----
        y = sums[self.cols] * np.concatenate([np.full(24, rq), np.full(4, rk), np.full(4, rv)]).astype(F32)               # [s][c][32]
        raw, t = y[..., 24:], self.taps[layer]
        hist = self.raw[app]
        if pos == 0: hist[:] = 0
        prep = hist[(pos - 3) % HK] * t[3]
        prep = prep + hist[(pos - 2) % HK] * t[2]
        prep = prep + hist[(pos - 1) % HK] * t[1]
        kv = raw * t[0] + prep
        if L.full:
            d = sums[19, 24:] * np.concatenate([np.full(4, rk * F32(1 / 3)), np.full(4, rv * F32(1 / 3))]).astype(F32)
            for lag in range(4): kv = fmac(kv, hist[(pos - lag) % HK] if lag else raw, np.r_[np.full(4, d[lag]), np.full(4, d[4 + lag])])
        hist[pos % HK] = raw
        x = np.concatenate([y[..., :12], kv], -1)                                                                        # [s][c][q0 4, q1 4, q2 4, k 4, v 4]
        seg = x.astype(half).reshape(8, 4, 5, 4).transpose(0, 2, 1, 3).reshape(8, 5, 16)                                   # [s][q0 q1 q2 k v][i]
        n5 = fold((x * x).reshape(8, 4, 5, 4))
        head = [chain([n5[s, c] for c in (3, 2, 1, 0)]) for s in range(8)]
        n5 = chain([head[s] for s in range(4)]) + chain([head[s] for s in (7, 6, 5, 4)])
        sig = sigmoid(y[..., 12:24])                                                                                      # [s][c][h 3][4]
        # ---- band: softmax columns ----
        tau = F32(1)
        z = sums[16:19] * rq
        rel = np.zeros((3, 16), half)
        for h in range(3): rel[h] = (z[h, :16] * F32(clip(fold(z[h, :16] * z[h, :16]), 64, 8) * F32(tau * CEXP))).astype(half)
        sink = exps_any(np.minimum(z[[0, 1, 2], 16] * CEXP, F32(110)))
        sc = F32(tau * F32(0.12751743082459868))
        fq = np.array([clip(n5[h], 512, 22.627416997969522) * sc for h in range(3)], F32)
        fk, fv = clip(n5[3], 512, 22.627416997969522), rsqrt(F32(F32(n5[4] * F32(0.0078125)) + F32(1e-6)))
        # ---- ring ----
        e = np.arange(P)[:, None] + P * np.arange(S)[None]                                                               # [p][j] entry of the ring
        age = (pos - e) % (P * S)
        seen = (age <= pos) & (age < self.win)
        p0, j0 = pos % P, pos // P % S
        K, V = self.K[app], self.V[app]
        K[:, p0, j0], V[:, p0, j0], self.fk[app, p0, j0], self.fv[app, p0, j0] = seg[:, 3], seg[:, 4], fk, fv
        T, B = np.zeros((8, P, 3, S), F32), np.zeros((8, P, 3, S), F32)
        Kf = K.astype(F32)
        for i in range(16): T = T + Kf[:, :, None, :, i] * seg[:, None, :3, i, None].astype(F32)
        for i in range(2): B = B + np.stack([self.table[layer][2 * s + i][age][:, None].astype(F32) * rel[:, 2 * s + i, None].astype(F32) for s in range(8)])
        B = np.where(seen[:, None], B, F32(-1000))
        F = self.fk[app][:, None] * fq[:, None]
        arm = lambda a: (chain([a[s] for s in range(4)]), chain([a[s] for s in (7, 6, 5, 4)]))
        (tw, te), (bw, be) = arm(T), arm(B)
        y = (tw + te) * F + (bw + be)
        g, w, l = weights(y, self.fv[app], half)
        old = self.old_sums(app // self.LA, pos, seg, fq, fk, fv) if L.full and self.PO else None
        lines = lambda a, c, i: chain(([old[i][c]] if old else []) + [a[4 * k + c] for k in reversed(range(P // 4))])       # up the column: the old pool's sums, the ring's from the last line on
        acc = np.zeros((8, P, 3, 16), F32)
        Vf, wf = V.astype(F32), w.astype(F32)
        for j in range(S): acc = acc + Vf[:, :, None, j] * wf[None, :, :, j, None]
        acc = (acc * g[None, ..., None]).transpose(1, 0, 2, 3)                                                            # [p][s][h][i]
        # ---- back in the band ----
        lc = [lines(l, c, 1) for c in range(4)]
        for c in range(3): lc[c][c] = lc[c][c] + sink[c]
        inv = inverse(chain([lc[c] for c in (3, 2, 1, 0)]))
        xs = [lines(acc, c, 0) for c in range(4)]                                                                           # [c][s][h][i]
        o = np.zeros((GROUP, 12), half)
        for c in range(4):
            own = [a[..., 4 * c:4 * c + 4] for a in xs]
            f = chain([own[k] for k in range(3, c - 1, -1)])
            if c: f = f + chain([own[k] for k in range(c)])
            o[self.cols[:, c]] = (f * (sig[:, c].reshape(8, 3, 4) * inv[None, :, None])).reshape(8, 12).astype(half)
        self.last = dict(old_l=old[1] if old else None, old_acc=old[0] if old else None)
        return o, dict(fq=fq, fk=fk, fv=fv, rel=rel, sink=sink, inv=inv, l=l, y=y, seen=seen, n5=n5)

    def old_sums(self, ps, pos, seg, fq, fk, fv):
        """The old pool in one step: stores the position; the sums of the positions <= pos - win: ([c][s][h][i], [c][h]) per column, or None if there is none"""
        PO, SP, CM, half = self.PO, self.SP, self.CM, self.half
        K, V = self.oK[ps], self.oV[ps]
        p0, j0 = pos % PO, pos // PO
        K[:, p0, j0], V[:, p0, j0], self.ofk[ps, p0, j0], self.ofv[ps, p0, j0] = seg[:, 3], seg[:, 4], fk, fv
        e = pos - self.win
        if e < 0: return None
        n = e // PO + (np.arange(PO) <= e % PO)                                                                          # [p] visible slots: the first ones
        acc, l = np.zeros((PO, 8, 3, 16), F32), np.zeros((PO, 3), F32)
        for c in range(0, int(n.max()), CM):
            m = np.clip(n - c, 0, CM)[:, None] > np.arange(CM)                                                            # [p][j]
            for h in range(3):
                k, v = K[:, :, c:c + CM].astype(F32), V[:, :, c:c + CM].astype(F32)
                T = np.zeros((8, PO, CM), F32)
                for i in range(16): T = T + k[..., i] * seg[:, None, h, i, None].astype(F32)
                y = ((chain([T[s] for s in range(4)]) + chain([T[s] for s in (7, 6, 5, 4)])) * self.ofk[ps, :, c:c + CM]) * fq[h]
                x = np.where(m, exps(np.maximum(y, YMIN)), F32(0))
                t = fold(x)
                q = np.where(t > 0, (t.view(U32) >> 23).astype(np.int64) - 127, 0)
                two = lambda a: ((a + 127) << 23).astype(U32).view(F32)
                w = ((x * self.ofv[ps, :, c:c + CM]) * two(PS - q)[:, None]).astype(half).astype(F32)
                part = np.zeros((8, PO, 16), F32)
                for j in range(CM): part = part + v[:, :, j] * w[None, :, j, None]
                some = m[:, 0]
                acc[:, :, h] = np.where(some[:, None, None], fmac(acc[:, :, h], part.transpose(1, 0, 2), two(q - PS)[:, None, None]), acc[:, :, h])
                l[:, h] = l[:, h] + t
        up = lambda a, c: line_sum(self.tree, a[c::4], list(range(PO // 4)))
        return [up(acc, c) for c in range(4)], [up(l, c) for c in range(4)]
