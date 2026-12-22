"""The GDN region's twin: every f32 / f16 operation of csl/{cell,stream,mid,router,experts,sig16,smath,rsq,topk}.csl in
their order, so the device must agree bit for bit.

Works on gen/pack.Numbers (the model's index order), not on the packed cell words. numpy; f32 and f16 arithmetic
round to nearest even as the PE's does. Multiply-adds of two f16 factors into an f32 are exact before the addition's
rounding; those of two f32 factors (fmac) are computed in f64 and rounded once more.

`exact` is the published arithmetic of the same layer (ref/model.py) in f64, for any N: what the twin has to come
close to.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import reduction_feeds              # noqa: E402
# noqa: E402
from models.qwen4.gen.pack import CH, EPS, KH, S4, VH, X, GdnLayer, Numbers, experts, head_gates, router_cols, router_experts, side
from models.qwen4.ref.sig16 import sigma                           # noqa: E402

F32, F16, F64, U32 = np.float32, np.float16, np.float64, np.uint32
L2E = F32(1.4426950408889634)
sys.setrecursionlimit(10000)
np.seterr(over="ignore", under="ignore")


def line_sum(coll, parts, offsets):
    """The root's f32 sum of a reduce line. parts [participants, ...]; offsets[p] = offset of participant p on the
    line."""
    feeds = reduction_feeds(coll)
    own = {o: parts[p] for p, o in enumerate(offsets)}

    def value(o):
        y = own.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                v = value(feeds[o][k])
                y = v if y is None else y + v
        return y
    return value(coll.root)


def fmac(a, b, s): return (np.asarray(a, F64) + np.asarray(b, F64) * np.asarray(s, F64)).astype(F32)
def fold(p):
    """sums over the last axis (16) by halving"""
    for n in (8, 4, 2, 1): p = p[..., :n] + p[..., n:2 * n]
    return p[..., 0]


# ---------------------------------------------------------------- csl/smath.csl
E = [F32(v) for v in (0.6931470036506653, 0.24022242426872253, 0.05550733581185341, 0.009671512991189957,
    0.0013264723820611835)]
G = [F32(v) for v in (0.9999998211860657, -0.4999740421772003, 0.3327547609806061, -0.24495449662208557,
    0.17745204269886017, -0.10768117010593414, 0.044089239090681076, -0.00853909645229578)]
MAGIC = F32(12582912.0)


def exp2(y):
    y = np.maximum(np.asarray(y, F32), F32(-126))
    m = y + MAGIC
    f = y - (m - MAGIC)
    p = f * E[4]
    for k in (3, 2, 1, 0): p = (p + E[k]) * f
    p = p + F32(1)
    return (p.view(U32) + (m.view(U32) << U32(23))).view(F32)


def inverse(x):
    x = np.asarray(x, F32)
    y = (U32(0x7EF311C7) - x.view(U32)).view(F32)
    for _ in range(4):
        a = x * y
        b = F32(2) - a
        y = y * b
    return y


def rsqrt(x):
    x = np.asarray(x, F32)
    y = (U32(0x5F3759DF) - (x.view(U32) >> U32(1))).view(F32)
    half = x * F32(.5)
    for _ in range(4):
        yy = y * y
        h = half * yy
        c = F32(1.5) - h
        y = y * c
    return y


def sigmoid(x):
    x = np.asarray(x, F32)
    p = exp2(np.abs(x) * -L2E)
    r = inverse(p + F32(1))
    return np.where(x > 0, r, p * r)


def softplus(x):
    x = np.asarray(x, F32)
    u = exp2(np.abs(x) * -L2E)
    p = u * G[7]
    for k in range(6, -1, -1): p = (p + G[k]) * u
    return np.where(x > 0, x + p, p)


def rsq(x):
    """csl/rsq.csl"""
    x = np.asarray(x, F32)
    hi = (x.view(U32) >> U32(16)) >> U32(1)
    y = ((U32(0x5F37) - hi) << U32(16)).view(F32)
    h = x * F32(.5)
    for _ in range(2):
        t = y * y
        t = t * h
        t = F32(1.5) - t
        y = y * t
    return y


def exps(x):
    """csl/router.csl"""
    x = np.maximum(np.asarray(x, F32) * L2E, F32(-126))
    n = np.rint(x)
    x = x - n.astype(F32)
    y = x * F32(0.0551716610789299)
    for c in (0.2426111251115799, 0.6932609677314758): y = (y + F32(c)) * x
    y = y + F32(0.9999280571937561)
    return (y.view(U32) + (n.astype(np.int64) << 23).astype(U32)).view(F32)


def tagged(z):
    """csl/mid.csl, gather: the logit's number in its lowest mantissa bits, highest for the first"""
    n = len(z)
    return ((z.view(U32) & U32(0xFFFFFFFF ^ (n - 1))) | (n - 1 - np.arange(n)).astype(U32)).view(F32)


def top8(key):
    """csl/topk.csl: numbers in rank order"""
    return np.argsort(-key, kind="stable")[:8]


# ---------------------------------------------------------------- the region
class Region:
    """plan: gen/region.RegionPlan; V versions of the state, CR positions of the convolution's ring, as on the device.
    pool (sparse attention): function of the position and the link's words [column][50] f32 that gives 2^-5 times the
    attention's output, f16 [column][head 16, dim 2]"""

    def __init__(self, plan, P: Numbers, pool=None):
        self.plan, self.P, self.N, self.pool = plan, P, P.N, pool
        N = P.N
        self.S = np.zeros((plan.V, VH, N, N), F32)                        # [version][head][row = k dim][column = v dim]
        self.yr = np.zeros((16, N, S4, X), F32)  # the n-gram block's convolution: [position mod 16]
        self.hist = np.zeros((plan.CR, 64, N), F32)                    # [position mod CR][q 16 | k 16 | v 32][dim]
        self.ox, self.oy = plan.cell_x, plan.cell_y
        self.sum = {k: p.coll for k, p in plan.lines.items()}

    def col(self, parts): return line_sum(self.sum["ard"], parts, self.oy)  # [r][c][..] -> [c][..]
    def row(self, parts): return line_sum(self.sum["brd"], np.moveaxis(parts, 1, 0), self.ox)  # [r][c][..] -> [r][..]
    def products(self, w, x, acc):
        """acc[..] += sum over the inputs i, in order: w [.., i] f16, x [.., i] f16, rounded at every addition"""
        for i in range(w.shape[-1]): acc = acc + w[..., i].astype(F32) * x[..., i].astype(F32)
        return acc

    def mix(self, m, h, rec):
        """h [4][r][16] -> x [r][16] f32, r_s, injection weights"""
        P, N = self.P, self.N
        xq = (h * P.gain[m].reshape(S4, N, X)).astype(F16)
        # router PE: norm factors
        sq = line_sum(self.sum["nrd"], np.moveaxis(fold(h * h), 1, 0), self.oy)  # [r][4] -> [4]
        rs = rsqrt(sq * F32(1 / (X * N)) + EPS) * P.rs[m]
        # injection weights (not for the final mixer)
        inj = None
        if P.B[m] is not None:
            b = P.B[m].reshape(S4, S4, N, X)
            part = fold((b * xq[None]).astype(F16).astype(F32))                                          # [q][s][r]
            I = line_sum(self.sum["nrd"], np.moveaxis(part, 2, 0), self.oy)
            a = rs[0] * I[:, 0]
            for s in range(1, S4): a = a + rs[s] * I[:, s]
            inj = sigmoid(a * P.ci[m]) * P.co[m]
        # gate
        D = P.D[m].reshape(N, 2, S4, N, X).transpose(3, 0, 1, 2, 4)  # [r][c][k][s][16]
        p = self.col(fold((D * xq.transpose(1, 0, 2)[:, None, None]).astype(F16).astype(F32)))            # [c][k][s]
        u = rs[0] * p[..., 0]
        for s in range(1, S4): u = u + rs[s] * p[..., s]
        u = u * P.cum[m]
        g = (u * sigmoid(u)).astype(F16)                                                                  # [c][k]
        U = P.U[m].reshape(S4, N, X, N, 2).transpose(1, 3, 0, 2, 4)  # [r][c][s][16][k]
        t = self.row(self.products(U, g[None, :, None, None], np.zeros((N, N, S4, X), F32)))              # [r][s][16]
        gate = sigma((t * P.cu[m]).astype(F16))
        t = (gate * xq.transpose(1, 0, 2)).astype(F16).astype(F32)
        x = t[:, 0] * F32(rs[0] * P.cx[m])
        for s in range(1, S4): x = fmac(x, t[:, s], F32(rs[s] * P.cx[m]))
        rec[f"r{m}"], rec[f"inj{m}"], rec[f"g{m}"], rec[f"x{m}"] = rs, inj, (u * sigmoid(u)), x
        return x, inj

    def ngram(self, h, idx, t, rec):
        """the n-gram block (ref/model.py, ple): h [4][r][16], idx u8 [c][4] -> h"""
        # f16
        G, N, M1 = self.P.ng, self.N, F32(1 / (X * self.N))
        e = G.book[np.arange(N)[:, None], idx].reshape(N, X)
        # [r][c][80][input]
        w = np.concatenate([G.key.reshape(S4, N, X, N, X).transpose(1, 3, 0, 2, 4).reshape(N, N, 64, X),
            G.value.reshape(N, X, N, X).transpose(0, 2, 1, 3)], 2)
        kv = self.row(self.products(w, e[None, :, None], np.zeros((N, N, 80), F32)))
        k, v, hr = kv[:, :64].reshape(N, S4, X), kv[:, 64:], h.transpose(1, 0, 2)
        s = line_sum(self.sum["nrd"], np.concatenate([fold(k * k), fold(hr * hr),
            fold((k * hr) * G.kq.reshape(S4, N, X).transpose(1, 0, 2)), fold(v * v)[:, None]], 1), self.oy)
        rk, rh = rsqrt((s[:4] * M1) * G.c[0] + EPS), rsqrt(s[4:8] * M1 + EPS)
        g = (((s[8:12] * G.c[1]) * rk) * rh) * F32(1 / math.sqrt(X * N))
        a = np.maximum(np.abs(g), F32(1e-6))
        q = a * rsqrt(a)
        al = sigmoid(np.where(g > 0, q, np.where(g < 0, -q, F32(0))))
        r = rsqrt((al * al) * ((s[12] * M1) * G.c[2]) + EPS)
        ac, c = al * G.c[3], (al * r) * G.c[3]
        if t == 0: self.yr[:] = 0
        W = G.taps.reshape(4, S4, N, X).transpose(0, 2, 1, 3)
        y = v[:, None] * c[None, :, None]
        self.yr[t % 16] = y
        u = W[0] * self.yr[(t - 9) % 16]
        for i, b in ((1, 6), (2, 3), (3, 0)): u = u + W[i] * self.yr[(t - b) % 16]
        hr = np.stack([fmac(hr[:, i], v, ac[i]) for i in range(S4)], 1)
        u16 = u.astype(F16)
        hr = hr + (sigma(u16) * u16).astype(F16).astype(F32)
        rec.update(ng=np.concatenate([ac, c]), ng_h=hr)
        return hr.transpose(1, 0, 2)

    def gdn(self, x, t, rec):
        P, N, V = self.P, self.N, self.plan.V
        x16 = x.astype(F16)                                                                               # [r][16]
        z0 = lambda n: np.zeros((N, N, n), F32)
        xb = x16[:, None, None]
        s = self.col(self.products(P.qkv.reshape(64, N, N, X).transpose(2, 1, 0, 3), xb, z0(64)))         # [c][64]
        sz = self.col(self.products(P.z.reshape(VH, N, N, X).transpose(2, 1, 0, 3), xb, z0(VH)))          # [c][32]
        # [64]
        sab = line_sum(self.sum["ard"], self.products(P.ab.reshape(64, N, X).transpose(1, 0, 2), x16[:, None],
            np.zeros((N, 64), F32)), self.oy)
        # short convolution
        if t == 0: self.hist[:] = 0
        # [c][64]
        c = P.conv.transpose(0, 2, 1)
        past = lambda b: self.hist[(t - b) % len(self.hist)].T
        pre = c[0] * past(3)
        pre = pre + c[1] * past(2)
        pre = pre + c[2] * past(1)
        y = (c[3] * s + pre).astype(F16)
        self.hist[t % len(self.hist)] = s.T
        qkv = (sigma(y) * y).astype(F16)
        q, k, v = qkv[:, :16], qkv[:, 16:32], qkv[:, 32:].astype(F32)  # [c = dim][head]
        # sums over the mid row
        qf, kf = q.astype(F32), k.astype(F32)
        g = sab * P.cz
        # decay 32, beta 32: one PE's value each
        one = np.concatenate([exp2(softplus(g[:32] + P.dt) * P.ca), sigmoid(g[32:])])
        mp = np.zeros((N, 112), F32)
        mp[:, :16], mp[:, 16:32], mp[:, 32:48] = qf * qf, kf * kf, qf * kf
        HG = head_gates(N)
        for i in range(64): mp[i // HG, 48 + i] = one[i]
        ms = line_sum(self.sum["mrd"], mp, self.ox)
        rv = rsq(ms[:32] + EPS)
        dec, beta = ms[48:80], ms[80:112]
        rk, sqf = rv[16:], rv[:16] * F32(1 / math.sqrt(N))
        kqs = (ms[32:48] * rk) * sqf
        two = lambda a: np.repeat(a, 2, -1)
        # the state
        if t == 0: self.S[V - 1] = 0  # the version position 0 reads
        S0 = self.S[(t - 1) % V].copy()
        kr, qr = two(kf).T[:, :, None], two(qf).T[:, :, None]  # row r = dim r: [head][r][1]
        # [c][32]
        Sk = self.col(np.moveaxis(S0 * kr, 0, -1))
        Sq = self.col(np.moveaxis(S0 * qr, 0, -1))
        d = (v - Sk * (dec * two(rk))) * beta
        o = Sq * (dec * two(sqf)) + d * two(kqs)
        ro = rsq(line_sum(self.sum["mrd"], o * o, self.ox) * F32(1 / N) + EPS)
        gz = (sigma((sz * P.cz).astype(F16), up=True) * P.wn.astype(F16)[:, None]).astype(F16)
        out = ((o * ro).astype(F16) * gz).astype(F16)
        up = d * two(rk)                                                                                   # [c][head]
        self.S[t % V] = dec[:, None, None] * S0 + kr * up.T[:, None, :]
        O = P.out.reshape(N, X, VH, N).transpose(0, 3, 1, 2)  # [r][c][16][head]
        yv = self.row(self.products(O, out[None, :, None], np.zeros((N, N, X), F32)))
        rec.update(sc=np.concatenate([beta, dec, rk, sqf, kqs]), o=o, d=d, out=out, ro=ro, y0=yv)
        return yv

    def sparse(self, x, t, rec):
        P, N = self.P, self.N
        # [c][84]
        s = self.col(self.products(P.ain.reshape(84, N, N, X).transpose(2, 1, 0, 3), x.astype(F16)[:, None, None],
            np.zeros((N, N, 84), F32)))
        link = s[:, :50] * P.lw
        gz = sigma((s[:, 50:82] * P.cz).astype(F16), up=True)
        lu = np.asarray(self.pool(t, link), F16)
        out = (lu * gz).astype(F16)
        yv = self.row(self.products(P.out.reshape(N, X, VH, N).transpose(0, 3, 1, 2), out[None, :, None],
            np.zeros((N, N, X), F32)))
        rec.update(link=link, o=lu.astype(F32), d=gz.astype(F32), out=out, y0=yv)
        return yv

    def moe(self, x, rec):
        P, N = self.P, self.N
        x16 = x.astype(F16)
        z = np.empty(experts(N), F32)
        for j in range(N):
            if side(N, j):
                e = router_experts(N, j)
                z[e:e + 8] = line_sum(self.sum["ard"], self.products(P.router[e:e + 8].reshape(8, N, X).transpose(1, 0,
                    2), x16[:, None], np.zeros((N, 8), F32)), self.oy)
        sg = line_sum(self.sum["nrd"], fold((P.gate.reshape(N, X) * x16).astype(F16).astype(F32)), self.oy)
        p0 = sigmoid(sg * P.cg)
        z = tagged(z)
        ids = top8(z)
        left = z.copy()
        left[ids] = F32(-3e38)
        ex = exps((z[ids] - z[ids[0]]) * P.cr)
        s = ex[0]
        for v in ex[1:]: s = s + v
        p = np.concatenate([[p0], ex * inverse(s)]).astype(F32)
        sl = np.r_[0, 1 + ids % (len(P.gu) - 1)]
        # gate and up: sums of (code + 8) x 2^-20 that start with -8 2^-20 sum x, then the tile's scale
        u = F16(2.0 ** -20)
        # [r][c][slice][gate, up][channel][16]
        a = P.gu[sl].reshape(9, 2, N, CH, N, X).transpose(4, 2, 0, 1, 3, 5).astype(F16) * u
        start = fold(x16.astype(F32)) * F32(-8 * 2.0 ** -20)
        acc = self.products(a, x16[:, None, None, None, None],
            np.broadcast_to(start[:, None, None, None, None], (N, N, 9, 2, CH)).astype(F32))
        acc = acc * P.gu_s[sl].transpose(3, 2, 0, 1).astype(F32)[..., None]
        t = self.col(acc)  # [c][slice][2][4]
        g16, u16 = t[:, :, 0].astype(F16), t[:, :, 1].astype(F16)
        # [c][slice][channel]
        act = (sigma(g16) * g16).astype(F16)
        act = (act * u16).astype(F16)
        act = (act * p.astype(F16)[None, :, None]).astype(F16)
        # down
        ac = (act[None] * P.dn_s[sl].transpose(1, 2, 0)[..., None]).astype(F16)  # [r][c][slice][channel]
        # [channel][slice]
        f = np.swapaxes(ac, 2, 3).reshape(N, N, 36).astype(F32)
        f = f[..., :18] + f[..., 18:]
        f = f[..., :9] + f[..., 9:]
        tt = f[..., 0]
        for k in range(1, 9): tt = tt + f[..., k]
        b = P.dn[sl].reshape(9, N, X, N, CH).transpose(1, 3, 2, 4, 0).astype(F16) * u  # [r][c][16][channel][slice]
        acc = self.products(b.reshape(N, N, X, 36), np.swapaxes(ac, 2, 3).reshape(N, N, 1, 36),
            np.broadcast_to((tt * F32(-8 * 2.0 ** -20))[..., None], (N, N, X)).astype(F32))
        y = self.row(acc)
        rec.update(z=left, ids=ids, p=p, act=act, y1=y)
        return y

    def draft(self, e, tag):
        """a pass of the drafting layer (csl/stream.csl, DRAFT): e [N][16] the embedding's values of the stream rows;
        tag: bits 19 .. 0 the position p, bit 30 the kept streams instead of layer 39's (self.ring[p mod 8], [4][D],
        which the test fills as the ring lane does), bit 29 an answer (the final mixer runs, the streams are kept).
        -> h, rec"""
        P, N, d = self.P, self.N, self.P.dr
        p, ans = tag & 0xFFFFF, bool(tag >> 29 & 1)
        if not hasattr(self, "ring"): self.ring, self.kept = np.zeros((8, S4, X * N), F32), np.zeros((S4, X * N), F32)
        # [r][s][16], [r][16]
        hr = (self.kept if tag >> 30 & 1 else self.ring[p % 8]).reshape(S4, N, X).astype(F32).transpose(1, 0, 2)
        e = np.asarray(e, F32).reshape(N, X)
        # router PE: [e^2, h^2]
        f = fold(hr * hr)
        s = line_sum(self.sum["nrd"], np.stack([fold(e * e), ((f[:, 0] + f[:, 1]) + f[:, 2]) + f[:, 3]], 1), self.oy)
        M1 = F32(1 / (X * N))
        rn = np.array([rsqrt(s[0] * M1 + EPS), rsqrt((s[1] * M1) * F32(.25) + EPS)], F32)
        ep = ((e * rn[0]) * d.we.reshape(N, X)).astype(F16)
        hp = ((hr * rn[1]) * d.wh.reshape(S4, N, X).transpose(1, 0, 2)).astype(F16)
        fe, fh = (w.reshape(N, X, N, X).transpose(2, 0, 1, 3) for w in (d.fe, d.fh))  # [r][c][output][input]
        pe = self.products(fe, ep[:, None, None, :], np.zeros((N, N, X), F32))
        ph = self.products(fh[:, :, None], hp[:, None, :, None, :], np.zeros((N, N, S4, X), F32))
        t = self.col(np.concatenate([pe, ph.reshape(N, N, S4 * X)], 2))  # [c][80]
        x0 = np.stack([fmac(t[:, :X] * d.ce, t[:, X * (1 + s):X * (2 + s)], d.ch) for s in range(S4)])  # [s][c = r][16]
        h, rec = self.step(x0.reshape(S4, -1), p, fin=ans)
        rec.update(rn=rn, x0in=x0)
        if ans: self.kept = h.copy()
        return h, rec

    def step(self, h, t, idx=None, fin=True):
        """one position: h [4][D] f32 -> new h and what the device records. fin: the final mixer runs (if the layer has
        one)"""
        N = self.N
        h = h.reshape(S4, N, X).astype(F32)
        rec = {}
        P_sparse = self.P.ain is not None
        if self.P.ng is not None: h = self.ngram(h, idx, t, rec)
        for m, block in enumerate((lambda x: (self.sparse if P_sparse else self.gdn)(x, t, rec),
                lambda x: self.moe(x, rec))):
            x, inj = self.mix(m, h, rec)
            y = block(x)
            h = np.stack([fmac(h[s], y, inj[s]) for s in range(S4)])
        # the final mixer: x goes to the head, h stays
        if len(self.P.D) == 3 and fin:
            x, _ = self.mix(2, h, rec)
            rec["head"] = x.astype(F16)
        return h.reshape(S4, -1), rec


# ---------------------------------------------------------------- the published arithmetic, f64
class Exact:
    def __init__(self, L: GdnLayer):
        self.L, self.N = L, L.N
        self.S = {}
        self.u = {}
        col = lambda s, a, b: np.repeat(np.repeat(s, a, -2), b, -1)
        self.gu = L.gu * col(L.gu_s.astype(F64), CH, X)
        self.dn = L.dn * col(L.dn_s.astype(F64), X, CH)

    def mix(self, m, h):
        M = self.L.mix[m]
        sig = lambda x: 1 / (1 + np.exp(-x))
        n = h / np.sqrt((h * h).mean(1, keepdims=True) + 1e-6) * (1 + M.w.astype(F64))
        u = np.tensordot(M.down.astype(F64), n, 2) / S4
        x = (sig(np.tensordot(M.up.astype(F64), u * sig(u), 1)) * n).mean(0)
        return x, 2 * sig(np.tensordot(M.inject.astype(F64), n, 2) / S4)

    def step(self, h, t):
        L, N = self.L, self.N
        h = h.astype(F64)
        sig = lambda x: 1 / (1 + np.exp(-x))
        rec = {}
        x, inj = self.mix(0, h)
        rec["x0"] = x
        u = np.tensordot(L.qkv.astype(F64), x, 1)
        self.u[t] = u
        c = sum(L.conv[..., i] * (self.u[t - 3 + i] if t - 3 + i >= 0 else 0) for i in range(4))
        c = c * sig(c)
        q, k, v = c[:16], c[16:32], c[32:]
        q = np.repeat(q / np.sqrt((q * q).sum(1, keepdims=True) + 1e-6) / math.sqrt(N), 2, 0)
        k = np.repeat(k / np.sqrt((k * k).sum(1, keepdims=True) + 1e-6), 2, 0)
        ab = L.ab.astype(F64) @ x
        dec = np.exp(-np.exp(L.a_log.astype(F64)) * np.logaddexp(0, ab[:32] + L.dt))
        beta = sig(ab[32:])
        S = (self.S[t - 1] if t else np.zeros((VH, N, N))) * dec[:, None, None]
        d = (v - np.einsum("hkv,hk->hv", S, k)) * beta[:, None]
        S = S + k[:, :, None] * d[:, None]
        self.S[t] = S
        o = np.einsum("hkv,hk->hv", S, q)
        o = o / np.sqrt((o * o).mean(1, keepdims=True) + 1e-6) * L.norm * sig(np.tensordot(L.z.astype(F64), x, 1))
        y = np.tensordot(L.out.astype(F64), o, 2)
        rec["y0"] = y
        h = h + inj[:, None] * y
        x, inj = self.mix(1, h)
        rec["x1"] = x
        z = L.router.astype(F64) @ x
        ids = np.argsort(-z, kind="stable")[:8]
        p = np.exp(z[ids] - z[ids[0]])
        p /= p.sum()
        y = 0
        for e, w in [(0, sig(L.gate.astype(F64) @ x))] + [(1 + i % L.held, a) for i, a in zip(ids, p)]:
            g, w2 = self.gu[e, 0] @ x, self.gu[e, 1] @ x
            y = y + w * (self.dn[e] @ (g * sig(g) * w2))
        rec.update(y1=y, ids=ids)
        return h + inj[:, None] * y, rec
