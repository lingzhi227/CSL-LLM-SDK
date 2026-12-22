"""Attention PEs of the drafter (docs/drafter.md section 6; csl/datt.csl, csl/dsoft.csl) op by op in numpy: the context ring and the attention of one head.

    h = HeadAttention()                                        # zeros, as after the load
    acc, l = h.attend(layer, C, P, P0, q, k, v, (sq, sk))      # acc [rows, P, 8], l [rows, P] f32: what every row's PE gets;  o = acc / l.    P = 0: only stores, returns None
      q [rows, P, 8], k, v [rows, T, 8] f16, T = C + P, context positions first: the row PEs' values (learned weights and rotation in q and k, no RMS factors);  sq [rows, P], sk [rows, T] f32: the rows' sums of squares,
      before the learned weights.  The layers of a pass one after the other, 0 .. L - 1.

Position t is in column t mod cols, slot (t div cols) mod S; a pass has at most one new position per column: C + P <= cols (small test shapes too).
Valid for a query: the positions from P0 + P - 1 down, cols S of them, not below 0. A block's positions are stored like context; the next pass writes its
context (and its own block) over them. Only if a block ends farther back than the one before it (a shorter P, or a new conversation, whose positions below the end are written again anyway) do places of old positions hold
values of the longer block's end: at most 5 of the 1,032 oldest; the PEs do the same.

    python3 models/muse/ref/draft_attention.py                 # against the published formulas in float64
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.ref.pool_engine import F16, F32, F64, HIDE, KB, POLY, PRE, add_exp, factors, fma16      # noqa: E402

EPS, LOG2E = 1e-5, 1.4426950408889634
LSH = 40                                                       # l carries the factor 2^40 that the sums have (2^KB PRE), so that o = acc / l


def fold(a):
    """sum over axis 0 by halving, in place: while n > 1: h = n / 2, the last h values are added to the first h"""
    a = a.copy()
    n = len(a)
    while n > 1:
        h = n // 2
        a[:h] = a[:h] + a[n - h:n]
        n -= h
    return a[0]


class HeadAttention:
    def __init__(self, layers=5, rows=16, cols=24, S=43):
        self.rows, self.cols, self.S, self.hd = rows, cols, S, 8 * rows
        self.K = np.zeros((layers, cols, rows, 8, S), F16)
        self.V = np.zeros((layers, cols, rows, S, 8), F16)

    def place(self, t): return t % self.cols, t // self.cols % self.S

    def new(self, C, P, P0):
        """per column: index of the new position it owns among the T of the pass (-1: none), its slot, and the number of valid slots"""
        a, b, T = P0 - C, P0 + P - 1, C + P
        c = np.arange(self.cols)
        i = (c - a) % self.cols
        own = i < T
        newest = b - (b - c) % self.cols
        return np.where(own, i, -1), np.where(own, (a + i) // self.cols % self.S, -1), np.where(newest < 0, 0, np.minimum(newest // self.cols + 1, self.S))

    def attend(self, layer, C, P, P0, q, k, v, squares):
        T, cols, rows, S = C + P, self.cols, self.rows, self.S
        assert 0 <= C and 0 < T <= cols and P0 >= C
        sq, sk = squares
        K, V = self.K[layer], self.V[layer]
        idx, slot, m = self.new(C, P, P0)
        own = np.nonzero(idx >= 0)[0]
        K[own, :, :, slot[own]] = np.asarray(k, F16)[:, idx[own]].transpose(1, 0, 2)                # [owner, rows, 8]
        V[own, :, slot[own]] = np.asarray(v, F16)[:, idx[own]].transpose(1, 0, 2)
        down = lambda x: self.chain(x)                                                              # a column's chain: row 0 first, every row adds its own
        ks = down(np.where(idx >= 0, np.asarray(sk, F32)[:, np.maximum(idx, 0)], F32(0)))            # [cols]
        qs = down(np.asarray(sq, F32))                                                              # [P]
        fq, rk = factors(np.concatenate([np.broadcast_to(qs[:, None], (P, cols)), ks[None]]), EPS * self.hd / 2, LOG2E, self.hd ** .5)          # 1 / sqrt(sum + eps): of the queries times log2 e, of the new key times sqrt(hd)
        out = None
        if P:
            acc, l = np.zeros((cols, rows, P, 8), F32), np.zeros((cols, P), F32)
            for p in range(P):
                s = np.zeros((cols, rows, S), F16)
                for i in range(8): s = fma16(s, K[:, :, i], np.asarray(q, F16)[:, p, i][None, :, None])
                y = down(s.astype(F32).transpose(1, 0, 2))                                          # [cols, S]
                y[own, slot[own]] = y[own, slot[own]] * rk[own]
                y = y * fq[p][:, None]
                y[np.arange(S)[None] >= m[:, None]] = HIDE
                n = np.rint(y)
                g = (y - n).astype(F16)
                z = n.astype(F16)
                x = z.max(1)                                                                        # k: the largest
                d = np.maximum(z - (x + F16(-15.0))[:, None], F16(0))
                w = self.exp2(g) * (d.astype(np.int16).astype(np.uint16) << np.uint16(10)).view(F16)
                w[m == 0] = 0
                kx = x.astype(int)
                ll = np.where(m == 0, F32(0), add_exp(fold(w.astype(F32).T), kx + LSH))
                a = np.zeros((cols, rows, 8), F16)
                for j in range(S): a = fma16(a, V[:, :, j], w[:, j][:, None, None])
                a = F32(0) + a.astype(F32) * F32(PRE)
                acc[:, :, p] = add_exp(a, np.broadcast_to(np.where(m == 0, 0, kx + KB)[:, None, None], a.shape))
                l[:, p] = ll
            near = lambda x: self.chain(x[::-1])                                                    # along a row: the last column first
            out = near(acc), np.broadcast_to(near(l), (rows, P)).copy()
        K[own, :, :, slot[own]] = (K[own, :, :, slot[own]].astype(F32) * rk[own][:, None, None]).astype(F16)
        return out

    @staticmethod
    def chain(x):
        t = x[0]
        for y in x[1:]: t = y + t
        return t

    @staticmethod
    def exp2(g):
        c4, c3, c2, c1 = (F16(POLY[i]) for i in (3, 2, 1, 0))
        w = fma16(c3, g, c4) * g
        w = (w + c2) * g
        w = (w + c1) * g
        return w + F16(1.0)


def check(rows=16, cols=24, S=43, passes=60, seed=0, layers=2):
    """passes of random lengths against the formulas in float64: RMS norms over the head, learned weights, softmax over the valid positions"""
    rng = np.random.default_rng(seed)
    h = HeadAttention(layers, rows, cols, S)
    hd = 8 * rows
    wq, wk = rng.uniform(.5, 1.5, (layers, hd)), rng.uniform(.5, 1.5, (layers, hd))
    past = [{} for _ in range(layers)]                         # (column, slot) -> (normalised key, value): what was written there last
    P0, worst, seen = 0, 0.0, 0
    rms = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    base = rng.normal(0, 1, (3, hd))
    draw = lambda n: rng.normal(0, 1, (n, 3)) @ base * rng.uniform(.3, 2) + rng.normal(0, .6, (n, hd))
    for it in range(passes):
        C = int(rng.integers(1, min(6, cols - 2) + 1))
        P = 0 if it % 5 == 4 else int(rng.integers(2, min(6, cols - C) + 1))
        P0 += C
        for l in range(layers):
            Q, Kn, Vn = draw(P), draw(C + P), 4 * rng.normal(0, 1, (C + P, hd))
            f = lambda x, w: (x * w[l]).astype(F16).reshape(len(x), rows, 8).transpose(1, 0, 2)
            s = lambda x: (x.astype(F32) ** 2).reshape(len(x), rows, 8).sum(-1).T
            r = h.attend(l, C, P, P0, f(Q, wq), f(Kn, wk), Vn.astype(F16).reshape(C + P, rows, 8).transpose(1, 0, 2), (s(Q), s(Kn)))
            for i in range(C + P): past[l][h.place(P0 - C + i)] = (rms(Kn[i:i + 1])[0] * wk[l], Vn[i])
            if not P: assert r is None; continue
            pos = [t for t in range(max(0, P0 + P - cols * S), P0 + P)]
            A, B = np.array([past[l][h.place(t)][0] for t in pos]), np.array([past[l][h.place(t)][1] for t in pos])
            z = (rms(Q) * wq[l]) @ A.T / hd ** .5
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            want = (p @ B).reshape(P, rows, 8).transpose(1, 0, 2)
            worst = max(worst, float(np.abs(r[0] / r[1][..., None] - want).max() / np.abs(B).max())); seen = max(seen, len(pos))
    print(f"{rows} rows x {cols} columns, {S} slots: {passes} passes, {layers} layers, positions to {P0}, up to {seen} valid: largest difference {worst:.1e} of the largest value")
    return worst


if __name__ == "__main__":
    e = [check(), check(2, 4, 4, 80, seed=1), check(4, 7, 5, 80, seed=2), check(16, 24, 6, 120, seed=3)]
    print("OK" if max(e) < 1.5e-2 else "DIFFERENT")
