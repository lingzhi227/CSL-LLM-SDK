"""Twin of the drafter (docs/drafter.md section 5): every f32 / f16 operation of csl/{dtile,dcell,dmid,dctl,drow,dlane}.csl in their order, so the device must agree bit for bit. numpy.

Works on codes, steps and mins (gen/draft_pack.Tile), not on packed words, so a packing error shows up as a mismatch. The attention PEs are objects of another class, one per head: ref/draft_attention.HeadAttention.

    e = Engine(plan, model, scales, S)
    e.feed(E, h)                                  # a token's embedding [D] (divided by its RMS) and hidden vectors [sources, D] after the target's layers
    tokens = e.run(C, P, P0, seq_f, seq_e)        # a pass; P = 0: context only, None
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import draft_pack as dp                                              # noqa: E402
from models.muse.ref import rope                                                          # noqa: E402
from models.muse.ref.draft_attention import HeadAttention                                 # noqa: E402
from models.muse.ref.pool_engine import fma16, line_sum                                   # noqa: E402
from models.muse.ref.region_engine import fmac, fold, rsqrt, sigma                        # noqa: E402

F16, F32, F64, U32 = np.float16, np.float32, np.float64, np.uint32


# ---- csl/dtile.csl
def products(y, t, size, s, x):
    """y [.., P, O] f32 += the tile's blocks: t [.., 1, I, O] f16, s [.., 1, blocks, O] f16, x [.., P, I] f16"""
    for b in range(s.shape[-2]):
        z = np.zeros(y.shape, F16)
        for i in range(b * size, min((b + 1) * size, t.shape[-2])): z = fma16(z, t[..., i, :], x[..., i, None])
        y = y + (z * s[..., b, :]).astype(F32)
    return y


def mins(y, m, sums):
    """y [.., P, O] += m sum; m [.., 1, K-quant blocks, O] f16, sums [.., P, K-quant blocks] f16"""
    for b in range(m.shape[-2]): y = (y.astype(F64) + m[..., b, :].astype(F64) * sums[..., b, None].astype(F64)).astype(F32)
    return y


def tile_sums(y, t: dp.Tile, x, sums):
    """y [R, W, P, O] f32; x [R | 1, W | 1, P, I] f16, sums [R | 1, W | 1, P, K-quant blocks] f16"""
    y = products(y, t.decoded()[:, :, None], t.size, t.s[:, :, None], x)
    return y if t.m is None else mins(y, t.m[:, :, None], sums)


def total(coll, parts, offsets):
    """the root's sum of a reduce line; parts [participants, ..] f32"""
    return line_sum(coll, parts, offsets)


def rsqrt3(x):
    """csl/dctl.csl: 1 / sqrt(x), a bit-trick start and three Newton steps"""
    x = np.asarray(x, F32)
    y = (U32(0x5F3759DF) - (x.view(U32) >> U32(1))).view(F32)
    half = x * F32(0.5)
    for _ in range(3): y = y * (F32(1.5) - half * (y * y))
    return y


def reciprocal(x):
    """csl/drow.csl: 1 / x for positive x, no squares"""
    y = (U32(0x7EF311C7) - x.view(U32)).view(F32)
    for _ in range(3): y = y * (F32(2.0) - x * y)
    return y


class Engine:
    """S: slots per attention column. chunk: rows of cells worked on at once (memory), threads: so many chunks side by side"""
    RING = 32

    def __init__(self, plan, M: dp.Model, z: dp.Scales, S=43, chunk=64, threads=1):
        s = self.s = plan.s
        self.plan, self.M, self.z = plan, M, z
        self.heads = [HeadAttention(s.NL, s.hr, s.A, S) for _ in range(s.heads)]
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.k = dict(mid=dp.mid_scalars(M, z), ctl=dp.centre_scalars(s, z), row=dp.row_scalars(z))
        self.w, self.mask = dp.mid_weights(s, M, z), M.mask.reshape(s.W, 64)
        self.act = np.array([R for R in range(s.rows) if s.head(R)])
        self.kl, self.inv = dp.row_layers(s, M, z), dp.row_inv(s)[self.act]
        self.ring, self.seq = {}, 0
        self.sets = [dp.Tiles(s, M, z, np.arange(a, min(a + chunk, s.rows))) for a in range(0, s.rows, chunk)]
        self.keep = {} if s.rows * s.W < 5000 else None
        self.rec = {}                                                                                     # values of the last pass, for tests

    # ---- lanes
    def feed(self, E, h):
        """the next token's packets: E [D] (divided by its RMS), h [sources, D]"""
        self.ring[self.seq % self.RING] = (np.asarray(E, F16), np.asarray(h, F16)); self.seq += 1

    def packet(self, n): assert self.seq - self.RING <= n < self.seq, n; return self.ring[n % self.RING]

    def each(self, work):
        """work(number of the chunk, its tiles) for all chunks of rows"""
        n = range(len(self.sets))
        for _ in (self.pool.map if self.pool else map)(work, n, self.sets): pass

    # ---- cells and their two reduces
    def tile(self, g, kind, *a):
        if self.keep is None: return getattr(self.sets[g], kind)(*a)
        if (g, kind, a) not in self.keep: self.keep[g, kind, a] = getattr(self.sets[g], kind)(*a)
        return self.keep[g, kind, a]

    def along_rows(self, cells, lane=None):
        """cells [R, W, n] f32 -> the row PEs' sums [R, n]"""
        own = np.zeros((1, *cells.shape[::2]), F32) if lane is None else lane[None]
        return total(self.plan.lines["rr"].coll, np.concatenate([own, cells.transpose(1, 0, 2)]), [0] + self.plan.cell_x)

    def along_columns(self, cells):
        """cells [rows, W, n] f32 -> the mid PEs' sums [W, n]"""
        return total(self.plan.lines["cr"].coll, cells, self.plan.row_y)

    def down_tiles(self, kind, x, sums, args, rows=None):
        """row values x [rows, P, I], sums [rows, P, blocks] -> column sums [W, P, 64]; rows: those that have the tile"""
        s, P = self.s, x.shape[1]
        acc = np.zeros((s.rows, s.W, P, 64), F32)

        def work(g, t):
            R = t.rows if rows is None else np.intersect1d(t.rows, rows)
            if len(R): acc[R] = tile_sums(acc[R], self.tile(g, kind, *args), x[R, None], sums[R, None])
        self.each(work)
        return self.along_columns(acc.reshape(s.rows, s.W, -1)).reshape(s.W, P, 64)

    # ---- the norms: the mid PEs send h w at once; the factor, from the sums of squares, reaches the row PEs, which apply it to the sums
    def packets(self, n, y):
        """y [W, np, 64] f32, norm number n (0: features) -> x' [W, np, 64], sums over 32 values [W, np, 2] f16"""
        x = y.astype(F16) * self.w[:, n, None]
        s = x.reshape(*x.shape[:2], 2, 32)
        for k in (16, 8, 4, 2, 1): s = s[..., :k] + s[..., k:]
        self.rec["x", n] = x
        return x, s[..., 0]

    def factors(self, n, y):
        """1 / rms of the np positions [np] f32"""
        s, PM, np_ = self.s, self.s.PM, y.shape[1]
        ss = np.zeros((s.W, PM), F32)
        ss[:, :np_] = fold(y * y)
        S = total(self.plan.lines["nr"].coll, ss, [x - 1 for x in self.plan.cell_x])
        k = self.k["ctl"]
        self.rec["r", n] = r = rsqrt3(S * k[min(n, 1)] + k[2])[:np_]
        return r

    # ---- a pass
    def features(self, C, P, seq_f, seq_e):
        """step 1: f(t) of the context positions, and the anchor's embedding: [W, C, 64], [W, 64] f32"""
        s, k = self.s, self.k["row"]
        acc = np.zeros((s.rows, s.W, C + (P > 0), 64), F32)
        h = np.stack([self.packet((seq_f + c) & 0xFFFF)[1] for c in range(C)])                            # [C, sources, D]
        E = self.packet(seq_e)[0] if P else None

        def work(g, t):
            for j in (0, 1):
                who = np.array([R for R in t.rows if len(s.sources_of(R)) > j], int)
                if not len(who): continue
                x = np.stack([h[:, s.sources_of(R)[j], 32 * (R % s.H):32 * (R % s.H) + 32] for R in who]).astype(F32) + F32(0)
                x = x * k[0]
                x16, sm = x.astype(F16), fold(x).astype(F16)[..., None]
                for half in (0, 1):
                    part = np.s_[who[0]:who[-1] + 1, :, :C, 32 * half:32 * half + 32]                     # (rows of one strip: they follow one another)
                    acc[part] = tile_sums(acc[part], self.tile(g, "source", j, half), x16[:, None], sm[:, None])
        self.each(work)
        if P:
            for i in range(s.H): acc[i, i // 2, C, 32 * (i % 2):32 * (i % 2) + 32] = E[32 * i:32 * i + 32].astype(F32) + F32(0)
        y = self.along_columns(acc.reshape(s.rows, s.W, -1)).reshape(s.W, C + (P > 0), 64)
        return y[:, :C], y[:, C] if P else None

    def attention(self, l, C, P, P0, x, sm, co, si, rf, r):
        """x [W, T, 64] f16: features, then the block's values; rf [C], r [P] their norms' factors -> packets of the rows' attention output [act, P, 8], sums [act, P, 1] f16 (None if P = 0)"""
        s, k, T, act = self.s, self.k["row"], C + P, self.act
        y = np.zeros((len(act), T, 24), F32)

        def work(g, t):
            if not len(t.act): return
            a = tile_sums(np.zeros((len(t.act), s.W, T, 24), F32), self.tile(g, "qkv", l), x[None], sm[None])
            y[np.searchsorted(act, t.act)] = self.along_rows(a.reshape(len(t.act), s.W, -1)).reshape(-1, T, 24)
        self.each(work)
        self.rec["qkv", l] = y
        g = np.concatenate([rf * self.kl[0, l, 17], r * self.kl[0, l, 16]]) if P else rf * self.kl[0, l, 17]                # [T]: the norm's factor and the sums' power of two
        sq = fold((y * y).reshape(-1, T, 3, 8)) * (g * g)[:, None]
        b = (y[..., :16] * self.kl[act, l, None, :16]).reshape(-1, T, 2, 2, 4)
        c_, s_ = (co * g[:, None])[:, :, None], (si * g[:, None])[:, :, None]
        rot = np.stack([b[..., 0, :] * c_ - b[..., 1, :] * s_, b[..., 1, :] * c_ + b[..., 0, :] * s_], -2).reshape(-1, T, 2, 8).astype(F16)
        v = (y[..., 16:] * g[:, None]).astype(F16)
        acc, ls = np.zeros((len(act), P, 8), F32), np.zeros((len(act), P), F32)
        for n in range(s.heads):
            w = slice(n * s.hr, (n + 1) * s.hr)
            a = self.heads[n].attend(l, C, P, P0, rot[w, C:, 0], rot[w, :, 1], v[w], (sq[w, C:, 0], sq[w, :, 1]))
            if P: acc[w], ls[w] = a
        if not P: return None
        o = acc * (reciprocal(ls) * k[2])[..., None]
        self.rec["o", l] = o
        return o.astype(F16), fold(o).astype(F16)[..., None]

    def mlp(self, l, x, sm, r):
        """x [W, P, 64] f16, r [P] -> the rows' activations [rows, P, 24] f16"""
        s, k, P = self.s, self.k["row"], x.shape[1]
        y = np.zeros((s.rows, P, 48), F32)

        def work(g, t):
            a = np.zeros((len(t.rows), s.W, P, 48), F32)
            for h in (0, 1): a = tile_sums(a, self.tile(g, "mlp", l, h), x[None, :, :, 32 * h:32 * h + 32], sm[None, :, :, h:h + 1])
            y[t.rows] = self.along_rows(a.reshape(len(t.rows), s.W, -1)).reshape(-1, P, 48)
        self.each(work)
        self.rec["mlp", l] = y
        v = y[..., :24] * (r * self.kl[0, l, 18])[:, None]
        t = (y[..., 24:] * (r * self.kl[0, l, 19])[:, None]) * v
        return (t * sigma(v)).astype(F16)

    def vocabulary(self, x, sm, r):
        """x [W, P - 1, 64] f16, r [P - 1] -> keys [P - 1] u32 of the largest score: its 13 bits, then the token"""
        s, k, n = self.s, self.k["row"], x.shape[1]
        ids = dp.row_ids(s, self.M)
        best = np.zeros((len(self.sets), n), U32)
        self.rec["scores"] = np.zeros((n, *ids.shape), F32)

        def work(g, t):
            for p in range(max(s.va, s.vi)):
                who = np.array([R for R in t.rows if s.parts(R) > p], int)
                if not len(who): continue
                a = np.zeros((len(who), s.W, n, dp.PART), F32)
                for h in (0, 1): a = tile_sums(a, self.tile(g, "vocab", p, h), x[None, :, :, 32 * h:32 * h + 32], sm[None, :, :, h:h + 1])
                y = self.along_rows(a.reshape(len(who), s.W, -1)).reshape(-1, n, dp.PART)
                at = slice(dp.PART * p, dp.PART * (p + 1))
                self.rec["scores"][:, who, at] = y.transpose(1, 0, 2)
                q = np.rint(np.minimum(np.maximum(y * (r * k[1])[:, None], F32(32)), F32(8159))).astype(U32)
                best[g] = np.maximum(best[g], (q << U32(18) | ids[who, None, at]).max((0, 2)))
        self.each(work)
        return best.max(0)

    def run(self, C, P, P0, seq_f, seq_e=0):
        s, k = self.s, self.k["mid"]
        assert 1 <= C <= s.PM and (P == 0 or 2 <= P <= s.PM) and P0 >= C
        y, E = self.features(C, P, seq_f, seq_e)
        (f, fm), rf = self.packets(0, y), self.factors(0, y)
        co, si = (np.stack(a) for a in zip(*[rope.cos_sin(np.arange(P0 - C, P0 + P), i) for i in self.inv]))             # [act, T, 4]
        if P:
            h = np.repeat(self.mask[:, None], P, 1)
            h[:, 0] = E * k[1]
        for l in range(s.NL):
            x, xm, r = f, fm, None
            if P:
                x, xm = (np.concatenate(a, 1) for a in zip((f, fm), self.packets(2 * l + 1, h)))
                r = self.factors(2 * l + 1, h)
            o = self.attention(l, C, P, P0, x, xm, co, si, rf, r)
            if not P: continue
            h = fmac(h, self.down_tiles("out", self._rows(o[0]), self._rows(o[1]), (l,), self.act), k[0])
            self.rec["h", l, 0] = h
            act = self.mlp(l, *self.packets(2 * l + 2, h), self.factors(2 * l + 2, h))
            self.rec["act", l] = act
            h = fmac(h, self.down_tiles("down", act, act[..., :1], (l,)), k[0])
            self.rec["h", l, 1] = h
        if not P: return None
        last = h[:, 1:]
        self.rec["keys"] = key = self.vocabulary(*self.packets(2 * s.NL + 1, last), self.factors(2 * s.NL + 1, last))
        return (key & U32(0x3FFFF)).astype(int)

    def last_hidden(self):
        """the block's last hidden vectors after the output norm [P - 1, D] f32, for comparisons with the reference"""
        n = 2 * self.s.NL + 1
        return self.rec["x", n].transpose(1, 0, 2).reshape(len(self.rec["r", n]), -1).astype(F32) * self.rec["r", n][:, None] * F32(2.0 ** self.z.X[-1])

    def _rows(self, a):
        """values of the rows with a part of a head, zeros for the others"""
        out = np.zeros((self.s.rows, *a.shape[1:]), a.dtype)
        out[self.act] = a
        return out
