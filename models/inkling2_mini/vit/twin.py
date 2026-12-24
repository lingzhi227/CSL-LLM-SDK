"""The region's arithmetic in numpy, bit for bit (vit/csl/*.csl): every operation rounds once, sums run in the order of the PEs."""
import numpy as np

from models.inkling2_mini.host.arith import fmac, inverse, rsqrt
from .shape import N, Shape

F32, F16, U16, U32 = np.float32, np.float16, np.uint16, np.uint32
f = F32
GELU = [3.210387969784819e-06, -8.790994164196613e-05, -0.00036204689317242, 0.10522997530040447, 2.3020437767471154]


def _raise(e, n): return (e.view(U32) + (n.astype(np.int64) << 23).astype(U32)).view(F32)          # e 2^n, by the exponent


def powers(y):
    """2^(y - 86) for scores (csl/exp2.csl)"""
    c = [f(k) * f(1.2924697071141057e-26) for k in (0.9999280571937561, 0.6932609677314758, 0.2426111251115799, 0.0551716610789299)]
    y = np.maximum(y, f(-39)); n = np.rint(y); y = y - n
    e = c[3] * y; e = e + c[2]; e = e * y; e = e + c[1]; e = e * y; e = e + c[0]
    return _raise(e, n)


def gelu(x):
    """csl/gelu.csl"""
    c = np.maximum(f(0) - np.maximum(x, f(-6)), f(-6))
    z = c * c
    p = z * f(GELU[0])
    for k in GELU[1:4]: p = (p + f(k)) * z
    p = (p + f(GELU[4])) * c
    p = np.maximum(p, f(-126)); n = np.rint(p); p = p - n                                          # csl/lib/vexp2.csl exp2
    e = p * f(0.0551716610789299)
    e = (e + f(0.2426111251115799)) * p; e = (e + f(0.6932609677314758)) * p; e = _raise(e + f(0.9999280571937561), n)
    e = e + f(1)
    h = (e.view(U32) >> 16).astype(U16)
    r = (((h ^ U16(0xFFFF)) + U16(0x7EF4)).astype(U32) << 16).view(F32)
    for _ in range(3): r = r * (f(2) - e * r)
    return x * r


class Twin:
    def __init__(self, s: Shape, p: dict):
        """p: vit/pack.py packed()"""
        self.s, H, W = s, s.H, s.W
        w, at = p["w"], 0

        def take(m, n):
            nonlocal at
            a = w[:, :, at:at + m * n].reshape(H, W, m, n); at += m * n
            return a.astype(F32)
        self.layers = [dict(kv=take(2, 2 * s.hd), q=take(2, s.hd), up=take(2, s.ff), o=take(2, s.hd), down=take(2, s.ff)) for _ in range(s.LAYERS)]
        self.m1, self.m2, self.patch = take(8, s.ff), take(s.out, s.ff), take(2, s.pix)
        self.lp, self.fix, self.places = (p["lp"].astype(U32) << 16).view(F32).reshape(H, s.LAYERS, 16), p["fix"], p["places"].reshape(H, -1, 2).astype(F32)
        self.bias = (p["bias"][0].astype(U32) << 16).view(F32).reshape(W, s.LAYERS, -1)
        self.trig = p["trig"][0].reshape(W, 4, 16, -1)

    def wide(self, x, t):
        """x [P][H][m] f16 values as f32, t [H][W][m][n] -> [P][W][n]: in a cell input by input, then down the column"""
        def cell(y):
            a = np.zeros((len(x), self.s.W, t.shape[3]), F32)
            for i in range(t.shape[2]): a = fmac(a, t[y, None, :, i], x[:, y, i, None, None])
            return a
        a = cell(0)
        for y in range(1, self.s.H): a = a + cell(y)
        return a

    def narrow(self, z, t):
        """z [P][W][n] f16 values, t [H][W][m][n] -> [P][H][m]: in a cell input by input, then along the row"""
        a = np.zeros((len(z), self.s.W, self.s.H, t.shape[2]), F32)
        for i in range(t.shape[3]): a = fmac(a, t[None, :, :, :, i].transpose(0, 2, 1, 3), z[:, :, i, None, None])
        r = a[:, 0]
        for x in range(1, self.s.W): r = r + a[:, x]
        return r

    def norm(self, x, w, b):
        """x [P][H][2]"""
        s = self.s
        s1, s2 = x[..., 0] + x[..., 1], x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1]
        for y in range(1, s.H): s1[:, y] = s1[:, y - 1] + s1[:, y]; s2[:, y] = s2[:, y - 1] + s2[:, y]
        inv = f(1.0 / s.D)
        m, q = s1[:, -1] * inv, s2[:, -1] * inv
        r = rsqrt((q - m * m) + f(s.EPS))
        return (x - m[:, None, None]) * r[:, None, None] * w + b

    def turn(self, x, columns):
        """x [P][W][2 n']: pairs, turned by the patches' angles"""
        s, n = self.s, self.s.hd // 2
        p = np.arange(len(x)); t = (np.maximum(p, 1) - 1) // 4; k = (np.maximum(p, 1) - 1) % 4
        by = {0: 2 * (t % columns) + k % 2 + 1, 1: 2 * (t // columns) + k // 2 + 1}
        x = x.copy()
        for c in range(s.W):
            first = c % N * n
            for i in range(n):
                a = by[0 if first + i < s.HD // 4 else 1]
                u, v = x[:, c, 2 * i].copy(), x[:, c, 2 * i + 1].copy()
                for j, d in ((0, a // 16), (2, a % 16)):
                    co, si = self.trig[c, j, d, i], self.trig[c, j + 1, d, i]
                    u, v = u * co - v * si, v * co + u * si
                x[1:, c, 2 * i], x[1:, c, 2 * i + 1] = u[1:], v[1:]
        return x

    def attention(self, q, k, v, real):
        """q [P][W][hd] scaled, k, v: f16 values; real: patches that count -> [P][W][hd]: o's inputs"""
        s, P = self.s, len(q)
        head = lambda a: a.reshape(P, s.HEADS, N * s.hd)
        q, k, v = head(q), head(k), head(v)
        v = np.concatenate([v, np.ones((P, s.HEADS, 1), F32), np.zeros((P, s.HEADS, 1), F32)], 2)
        own = [[[r for r in range(y + s.H * t, real, s.H * N)] for t in range(N)] for y in range(s.H)]
        thirds = []
        for t in range(N):
            col = None
            for y in range(s.H):
                a = None
                for r in own[y][t]:
                    sc = np.zeros((P, s.HEADS), F32)
                    for i in range(N * s.hd): sc = fmac(sc, q[:, :, i], k[r, :, i])
                    e = powers(sc)[:, :, None]
                    a = e * v[r] if a is None else fmac(a, e, v[r])
                if a is None and y: continue                           # (a cell without patches passes the sums on)
                if a is None: a = np.zeros((P, s.HEADS, v.shape[2]), F32)
                col = a if col is None else col + a
            thirds.append(col)
        a = (thirds[0] + thirds[1]) + thirds[2]
        return (a[:, :, :N * s.hd] * inverse(a[:, :, N * s.hd])[:, :, None]).reshape(P, s.W, s.hd)

    def place(self, tiles, rows, columns):
        """the learned places, bilinear: [4 tiles][4](index, weight)"""
        g = self.s.GRID

        def taps(i, n):
            u = (i.astype(F32) + f(.5)) * f(g / n) - f(.5)
            a = np.floor(u); b = u - a
            return np.maximum(a, 0).astype(int), np.minimum(a + 1, g - 1).astype(int), f(1) - b, b
        p = np.arange(4 * tiles); t, k = p // 4, p % 4
        r, c = taps(2 * (t // columns) + k // 2, 2 * rows), taps(2 * (t % columns) + k % 2, 2 * columns)
        return [(r[i] * g + c[j], r[2 + i] * c[2 + j]) for i in range(2) for j in range(2)]

    def run(self, px, tiles, rows, columns, keep=None, fill=None, filled=(0xFFFF, 0xFFFF)):
        """px [patches with padding][W][pix] bytes -> results [tiles][H][out] f16. keep: a dict for x after every layer; fill, filled: pack.fill, pack.ctl"""
        s = self.s
        h16 = lambda a: a.astype(F16).astype(F32)
        nb, np_, nt = s.counts(tiles)
        x = np.zeros((nb * s.B, s.H, 2), F32)
        a = self.narrow(px[:np_ * s.B].astype(F32), self.patch)[:4 * tiles] + self.fix[None, :, 2:4]
        if fill is not None:
            p = np.arange(4 * tiles); t, k = p // 4, p % 4
            of = lambda i, first: np.where(i < first, 0, np.where(i == first, 1, 2))
            a = a + fill[of(2 * (t // columns) + k // 2, filled[0]), of(2 * (t % columns) + k % 2, filled[1])].reshape(-1, s.H, 2)
        for i, w in self.place(tiles, rows, columns): a = a + w[:, None, None] * self.places[:, i].transpose(1, 0, 2)
        x[1:4 * tiles + 1] = a; x[0] = self.fix[:, :2]
        x = self.norm(x, self.fix[None, :, 4:6], self.fix[None, :, 6:8])
        if keep is not None: keep["pre"] = x.copy()
        hd = s.hd
        for l, w in enumerate(self.layers):
            c, b = self.lp[None, :, l], self.bias[None, :, l]
            y = h16(self.norm(x, c[..., 0:2], c[..., 2:4]))
            kv = self.wide(y, w["kv"]) + b[..., :2 * hd]
            k, v = h16(self.turn(kv[..., :hd], columns)), h16(kv[..., hd:])
            q = h16(self.turn(self.wide(y, w["q"]) + b[..., 2 * hd:3 * hd], columns) * f(np.log2(np.e) / np.sqrt(s.HD)))
            o = h16(self.attention(q, k, v, 4 * tiles + 1))
            x = x + (self.narrow(o, w["o"]) + c[..., 8:10]) * c[..., 10:12]
            y = h16(self.norm(x, c[..., 4:6], c[..., 6:8]))
            u = h16(gelu(self.wide(y, w["up"]) + b[..., 3 * hd:]))
            x = x + (self.narrow(u, w["down"]) + c[..., 12:14]) * c[..., 14:16]
            if keep is not None: keep[l] = x.copy()
        y = np.zeros((4 * nt * s.B, s.H, 2), F32); n = min(len(y), len(x) - 1); y[:n] = h16(x[1:1 + n])
        u = h16(gelu(self.wide(y.reshape(nt * s.B, 4, s.H, 2).transpose(0, 2, 1, 3).reshape(-1, s.H, 8), self.m1)))
        return (self.narrow(u, self.m2) * self.fix[None, :, 8:9])[:tiles].astype(F16)
