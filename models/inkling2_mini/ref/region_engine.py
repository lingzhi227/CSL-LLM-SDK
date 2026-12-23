"""The region's twin: every f32 / f16 operation of csl/{stream,root,cell,mid}.csl in their order, so the device must agree bit for bit. numpy.

Works on the weights (gen/pack.py records), not on the packed cell words, so a packing error shows up as a mismatch with the device.
"""
import numpy as np

from models.inkling2_mini.host.arith import F16, F32, U32, differ, exps, exps_any, fmac, fold, inverse, keys, line_sum, rsqrt, tanh16        # noqa: F401
from ..gen import formats as fm
from ..gen import pack
from ..gen.region import X
from ..gen.pack import ORDER, Attention, Experts

EPS, NS, H_ = F32(1e-6), 6, 5


def total8(v):
    """csl/mixing.csl total: 8 numbers by halving"""
    return fold(np.asarray(v, F32))


def products(tile, xs, acc=None):
    """tile [.., input, output], xs [.., input], both f16 values -> [.., output]"""
    tile, xs = np.asarray(tile, F32), np.asarray(xs, F32)
    out = np.zeros(np.broadcast_shapes(tile.shape[:-2], xs.shape[:-1]) + tile.shape[-1:], F32) if acc is None else acc
    for i in range(tile.shape[-2]): out = out + tile[..., i, :] * xs[..., i, None]
    return out


class Root:
    """csl/mixing.csl and the state csl/root.csl carries with a visit"""

    def __init__(self, D, G=None):
        self.D, self.M1, self.LS = D, F32(1.0 / D), F32(1.4426950408889634 / np.sqrt(D))
        self.G = np.zeros((NS, 8), F32) if G is None else np.array(G, F32).reshape(NS, 8)

    def norm(self, c):
        t = self.G[0] * c[0]
        for i in range(1, NS): t = fmac(t, self.G[i], c[i])
        return rsqrt(F32(F32(total8(t * c) * self.M1) + EPS))

    def run(self, part, nq, J, start, gated, nm):
        """-> C [nq][8], ru [nq], M [nm][2], rm [nm], rx"""
        x = 4 if start else 5
        hs = part[:6]
        self.G[x, :6] = hs; self.G[:, x] = hs
        rx = rsqrt(F32(F32(hs[x] * self.M1) + EPS))
        n = J + 1 if start else J
        mask = np.array([0 if j < n else -1000 for j in range(5)] + [-1000 if start else 0, -1000, -1000], F32)
        C, ru = np.zeros((nq, 8), F32), np.zeros(nq, F32)
        for k in range(nq):
            e = np.zeros(8, F32)
            e[:6] = part[6 + 6 * k:12 + 6 * k] * self.LS
            e[5] = e[5] * rx
            e = e + mask
            y = exps(e - e.max())
            c = y * inverse(total8(y))
            c[5] = c[5] * rx
            C[k], ru[k] = c, self.norm(c)
        self.rx = rx
        M, rm = self.messages(part[6 + 6 * nq:].reshape(-1, 2), nm, start) if gated else (np.zeros((nm, 2), F32), np.zeros(nm, F32))
        return C, ru, M, rm, rx

    def messages(self, ms, nm, start):
        M, rm, G, rx = np.zeros((nm, 2), F32), np.zeros(nm, F32), self.G, self.rx if start else F32(1)
        for k in range(nm):
            x = np.maximum((ms[k, 0] - ms[k, 1] * rx) * self.LS, F32(-120))
            e = exps(-x)
            ma = inverse(F32(1) + e)
            mb = ma * e
            if start: mb = mb * rx
            s1, s2 = G[3, 3] * ma + G[3, 4] * mb, G[3, 4] * ma + G[4, 4] * mb
            M[k], rm[k] = (ma, mb), rsqrt(F32(F32((s1 * ma + s2 * mb) * self.M1) + EPS))
        return M, rm

    def early(self, part2, nq, J, nm):
        """csl/mixing.csl early, late: the same in two parts"""
        self.E, self.m0, self.s0, self.q0 = np.zeros((nq, 8), F32), np.zeros(nq, F32), np.zeros(nq, F32), np.zeros(nq, F32)
        for k in range(nq):
            if J == 0: continue
            x = np.full(8, -1000, F32)
            x[:J] = part2[6 * k:6 * k + J] * self.LS
            self.m0[k] = x[:J].max()
            e = self.E[k] = exps(x - self.m0[k])
            self.s0[k] = total8(e)
            t = self.G[0] * e[0]
            for i in range(1, J): t = fmac(t, self.G[i], e[i])
            self.q0[k] = total8(t * e)
        self.msg = self.messages(part2[6 * nq:].reshape(-1, 2), nm, False) if nm else None

    def late(self, part, nq, keep):
        """-> C [nq][8], ru [nq], rx"""
        hs = part[:6]
        if keep: self.G[5, :6] = hs; self.G[:, 5] = hs
        rx = self.rx = rsqrt(F32(F32(hs[5] * self.M1) + EPS))
        C, ru = np.zeros((nq, 8), F32), np.zeros(nq, F32)
        for k in range(nq):
            x = np.minimum(F32(F32(F32(part[6 + k] * self.LS) * rx) - self.m0[k]), F32(120))
            y = exps(np.array([x], F32))[0]
            i = inverse(F32(self.s0[k] + y))
            c5 = F32(F32(y * i) * rx)
            C[k, :5] = self.E[k, :5] * i; C[k, 5] = c5
            t = hs[:5] * self.E[k, :5]
            d = F32(F32(F32(t[0] + t[4]) + t[2]) + F32(t[1] + t[3]))
            q = F32(F32(self.q0[k] * i) * i)
            q = F32(q + F32(F32(c5 * F32(2)) * F32(d * i)))
            q = F32(q + F32(F32(c5 * c5) * hs[5]))
            ru[k] = rsqrt(F32(F32(q * self.M1) + EPS))
        return C, ru, rx

    def scale(self, f, x):
        G = self.G
        if f != x: G[f, :6] = G[x, :6]; G[f, f] = G[x, x]; G[:, f] = G[f, :6]
        G[f, :6] = G[f, :6] * self.rx
        G[:, f] = G[:, f] * self.rx


class Stream:
    """the residual states of one visit: S [6][H][16]"""

    def __init__(self, plan, S, tag):
        self.plan, self.S, self.tag = plan, np.array(S, F32).reshape(NS, plan.H, X), int(tag)

    @property
    def pos(self): return self.tag & 0xFFFFF
    @property
    def pass_(self): return (self.tag >> 20) & 3


def activation(sums, r, p, tabs):
    """csl/act.csl: sums [W][e 8][8], r [8] f32, p [8] f16 -> [W][c 4][e 8] f16"""
    t = sums * r[None, :, None]
    g, v = t[..., :4], t[..., 4:]
    g = np.maximum(-np.maximum(g, F32(-16)), F32(-16)); v = np.maximum(-np.maximum(v, F32(-128)), F32(-128))
    qi = lambda f: np.clip(np.rint(f), -32768, 32767).astype(np.int32) >> 3
    tg, tv = tabs[4096 + qi(g * F32(2048))], tabs[8192 + qi(np.abs(v) * F32(256))]
    a = (g.astype(F16) * tg) * (v.astype(F16) * tv)
    return a.transpose(0, 2, 1) * p.astype(F16)[None, None]


def _sigmoid(z, bias):
    """csl/scores.csl"""
    d = F32(1) + exps_any(z * F32(-1.4426950408889634))
    y = ((np.uint32(0x7EF3) - (d.view(U32) >> np.uint32(16))) << np.uint32(16)).view(F32)
    for _ in range(3): y = y * (F32(2) - d * y)
    return y + np.asarray(bias, F32)


def scores_of_states(s, c, kr, bias):
    """s [4][6], c [6]"""
    z = s[:, 0] * F32(c[0] * kr)
    for i in range(1, 6): z = fmac(z, s[:, i], F32(c[i] * kr))
    return _sigmoid(z, bias)


def scores_of_x(s, t, bias): return _sigmoid(s * F32(t), bias)


def z_numbers(plan, gates, P, coefs, sc, mine):
    """The gate phase up to the gates' numbers: P [H][16][6] f16 (fabric order); gates [4]; coefs[g] [6]; mine: gates of the block. -> [len(mine)][2][H][16] f32 and z per column"""
    H, W, D = plan.H, plan.W, plan.D
    zsum = np.zeros((H, W, 6), F32)
    w = pack.rank_words(plan, gates, sc).view(F16)
    role = np.array([plan.role(j)[0] for j in range(W)])
    for j in range(W):
        if role[j] not in mine: continue
        u, m = products(P, w[:, j, 0:16]), products(P, w[:, j, 16:32])                        # (the states are the matrix, the weights the vector: [H][6])
        zsum[:, j] = np.concatenate([u[:, :4], m[:, 4:]], -1)
    s = line_sum(plan.lines["ard"].coll, zsum, plan.cell_y)                                    # [W][6]
    z = np.zeros(W, F32)
    for j in range(W):
        if role[j] not in mine: continue
        c = coefs[role[j]]
        y = c[0] * s[j, 0]
        for i in range(1, 6): y = y + c[i] * s[j, i]
        z[j] = y * F32(1 / sc.down)
    acc = np.zeros((W, H, len(mine), 32), F32)
    for j in range(W):
        if role[j] not in mine: continue
        acc[j, :, mine.index(role[j])] = products(w[:, j, None, 32:64], z[j:j + 1].astype(F16))
    n = line_sum(plan.lines["brd"].coll, acc.reshape(W, H, -1), plan.cell_x).reshape(H, len(mine), 2, 16)
    return n.transpose(1, 2, 0, 3), z


def gate_apply(u, m, fg, kf):
    """csl/stream.csl gate: u, m [H][16]; fg [2][H][16]"""
    f, g = tanh16(fg[0], kf) * u, tanh16(fg[1], kf) * m
    return (u + f) - g


def mix(S, c):
    """csl/stream.csl mix: the products of all six slots, rows 0 .. 2 += rows 3 .. 5, the rest in order"""
    y = S * np.asarray(c[:NS], F32)[:, None, None]
    y = y[:3] + y[3:]
    return (y[0] + y[1]) + y[2]


def block(plan, st: Stream, root: Root, L, sc, ctl, hist, band):
    """One block of a visit. hist: the application's store of totals, {position mod HK: [H][16]}; band(sums, factors, tag) -> [W][12] f16 for attention. Returns records."""
    H, W, D = plan.H, plan.W, plan.D
    ln, oy, ox = plan.lines, plan.cell_y, plan.cell_x
    moe = isinstance(L, Experts)
    gated = plan.gates and st.pass_ != 0
    J, full, bound = ctl & 7, bool(ctl & 8), bool(ctl & 16)
    start = gated and bool(ctl & 32)
    nq, nm = (3 if full else 1), (1 if moe else 3)
    raw = 4 if start else 5
    S = st.S
    if start: S[4] = S[H_]                                                                      # (the receiver of the bundle puts h of the pass before there)
    v = lambda a: np.asarray(a, F32).reshape(-1, H, X)
    norm, query = v(L.norm) * F32(pack.XS if moe else 1), v(L.query)
    msg = v(L.message) if L.message is not None else np.zeros((nm, H, X), F32)
    rec = {}
    # ---- the stream PEs' sums ----
    to_root = lambda rows: line_sum(ln["nrd"].coll, fold(np.stack(rows, 1)), oy)
    hs = [S[raw] * S[j] for j in range(NS)]
    gs = [S[j] * query[k] for k in range(nq) for j in range(NS)] + ([S[j] * msg[k] for k in range(nm) for j in (3, 4)] if gated else [])
    if start: C, ru, M, rm, rx = root.run(to_root(hs + gs), nq, J, start, gated, nm)
    else:
        root.early(to_root(gs), nq, J, nm if gated else 0)
        C, ru, rx = root.late(to_root(hs + [S[H_] * query[k] for k in range(nq)]), nq, bound)
        M, rm = root.msg if gated else (np.zeros((nm, 2), F32), np.zeros(nm, F32))
    rec.update(C=C.copy(), ru=ru, M=M, rm=rm, rx=rx)
    # ---- the packet of the states ----
    P = None
    if gated or moe:
        s = S * norm[0] if (moe and not gated) else S
        P = np.stack([s[j] for j in ORDER], -1).astype(F16)                                     # [H][16][6]
    # ---- mixed input, messages ----
    u = [mix(S, C[k if nq == 3 else 0]) for k in range(1 if moe else 3)]
    ms = [fmac(S[3] * M[k, 0], S[4], M[k, 1]) for k in range(nm)] if gated else None
    if start: st.S[4] = S[4] * rx
    elif bound: st.S[J] = S[H_] * rx
    yy = None
    if gated:
        mine = [3] if moe else [0, 1, 2]
        gates = [None] * 4
        if moe: gates[3] = L.gate
        else: gates[:3] = list(L.gates)
        coefs = {}
        for k, g in enumerate(mine):
            c, a = C[k if nq == 3 else 0], ru[k if nq == 3 else 0]
            coefs[g] = np.array([c[0] * a, c[1] * a, c[2] * a, c[5] * a, M[k, 0] * rm[k], M[k, 1] * rm[k]], F32)
        fg, z = z_numbers(plan, gates, P, coefs, sc, mine)
        rec.update(z=z, fg=fg)
        u = [gate_apply(u[k], ms[k], fg[k], plan.kf) for k in range(nm)]
        yy = line_sum(ln["nrd"].coll, np.stack([fold(y * y) for y in u], 1), oy)
        r = rsqrt(np.asarray(yy * root.M1, F32) + EPS)
    else: r = ru if (nq == 3 or moe) else np.repeat(ru, 3)
    if start: root.scale(4, 4)
    elif bound: root.scale(J, 5)
    x = np.stack([(u[k] * norm[k]).astype(F16) for k in range(len(u))])                          # [1 | 3][H][16]
    rec.update(x=x, r=r)
    if moe:
        # ---- router ----
        score = np.zeros(128, F32)
        rw = pack.router_words(plan, L, sc).view(F16).reshape(H, -1, 16, 4)
        kr = F32(1 / (sc.router * pack.XS))
        for i, j in enumerate([j for j in range(W) if plan.side(j)]):
            e0 = plan.router_experts(j)
            if gated: score[e0:e0 + 4] = scores_of_x(line_sum(ln["ard"].coll, products(rw[:, i], x[0]), oy), F32(r[0] * kr), L.bias[e0:e0 + 4])
            else:
                s = line_sum(ln["ard"].coll, np.concatenate([products(P, rw[:, i, :, e]) for e in range(4)], -1), oy).reshape(4, 6)
                score[e0:e0 + 4] = scores_of_states(s, np.array([C[0][k] * ru[0] for k in ORDER], F32), kr, L.bias[e0:e0 + 4])
        score = keys(score)
        ids = np.argsort(-score, kind="stable")[:8]
        sg = np.array([score[i] - F32(L.bias[i]) for i in ids], F32)
        s = sg[0]
        for a in sg[1:]: s = s + a
        p = sg * F32(inverse(s) * F32(8))
        E = fm.Nvfp4 if L.fmt == 4 else fm.Mxfp8
        n_ex = len(L.f13)
        ix = ids % n_ex
        f2 = (np.asarray(L.f2, F32) * F32(2.0 ** E.B_EXP * sc.exp_act))[ix]; f13 = (np.asarray(L.f13, F32) * F32(2.0 ** E.A_EXP / pack.XS))[ix]
        # ---- experts ----
        a, b = E.slices_a(L.w13, W, H), E.slices_b(L.w2, W, H)                                  # [E][H][W]..
        pick = lambda q: {k: np.moveaxis(q[k][ix], 0, 2) for k in q}                              # [H][W][e]..
        ta, sa = E.tile_a(pick(a))                                                               # [H][W][i 16][e][o], [H][W][e][o]
        acc = E.scaled_a(fm.products16(ta.reshape(H, W, 16, 64), x[0][:, None]), sa.reshape(H, W, 64))
        sums = line_sum(ln["ard"].coll, acc, oy)                                                # [W][64]
        act = activation(sums.reshape(W, 8, 8), f13 * r[0], (p * f2).astype(F16), pack.act_tables())
        tb = E.tile_b(pick(b))                                                                   # [H][W][c 4][e][o 16]
        acc_b = products(tb.reshape(H, W, 32, 16), act.reshape(1, W, 32))                         # [H][W][16]
        rec.update(score=score, ids=ids, p=p, sums=sums, act=act)
    else:
        w = pack.attention_words(L, W, H, sc).view(F16)
        acc = np.concatenate([products(w[..., :384].reshape(H, W, 16, 24), x[0][:, None]), products(w[..., 384:448].reshape(H, W, 16, 4), x[1][:, None]),
                              products(w[..., 448:512].reshape(H, W, 16, 4), x[2][:, None])], -1)
        sums = line_sum(ln["ard"].coll, acc, oy)                                                # [W][32]
        o = band(sums, r, st.tag)                                                                # [W][12] f16
        acc_b = products(w[..., 512:].reshape(H, W, 12, 16), o[None])
        rec.update(sums=sums, o=o)
    tot = line_sum(ln["brd"].coll, acc_b.transpose(1, 0, 2), ox)                                 # [H][16]
    # ---- the convolution over the positions, the new sum ----
    c = pack.conv_constants(L.conv, sc.exp_act if moe else sc.o).reshape(4, H, X)
    z0 = np.zeros((H, X), F32)
    HK = 16                                                                                     # csl/stream.csl older: a ring of HK totals per application, cleared at position 0, read at the positions mod HK, as the device;
    if st.pos == 0: hist.clear()                                                                # after a jump it holds what the visits before left there, not zeros
    old = lambda g: hist.get((st.pos - g) % HK, z0)
    y = old(3) * c[0]
    y = y + old(2) * c[1]
    y = y + old(1) * c[2]
    y = y + tot * c[3]
    hist[st.pos % HK] = tot
    st.S[H_] = y if bound else st.S[H_] + y
    rec.update(total=tot)
    return rec


def last_mixing(plan, st, root, query, J):
    """csl/stream.csl last_mixing: u takes the place of h"""
    S, q = st.S, np.asarray(query, F32).reshape(plan.H, X)
    part = line_sum(plan.lines["nrd"].coll, fold(np.stack([S[5] * S[j] for j in range(NS)] + [S[j] * q for j in range(NS)], 1)), plan.cell_y)
    C, *_ = root.run(part, 1, J, False, False, 0)
    st.S[H_] = mix(S, C[0])


def visit(plan, blocks, scs, ctl, S, tag, G, hists, band, last=None):
    """All blocks of a visit. hists[site] a dict per application (site = pass * NB + block); last: the query of the model's last mixing. Returns (bundle states, root's G, tag, records)."""
    st, root = Stream(plan, S, tag), Root(plan.D, G)
    recs = []
    with np.errstate(over="ignore", invalid="ignore"):
        for b, (L, sc) in enumerate(zip(blocks, scs)):
            recs.append(block(plan, st, root, L, sc, ctl[b], hists.setdefault((st.pass_ if plan.gates else 0) * plan.NB + b, {}), band))
        G = root.G.copy()
        if ctl[-1] & 128: last_mixing(plan, st, root, last, ctl[-1] & 7)
    return st.S, G, st.tag, recs


class Band:
    """band and ring of a region (ref/pool_engine.py), as the `band` of `visit`: one step per attention block, in the order of the visits"""

    def __init__(self, plan, blocks, scs):
        from .pool_engine import Head
        a = [(L, 1 / s.att) for L, s in zip(blocks, scs) if isinstance(L, Attention)]
        self.LA, self.passes, self.n = len(a), plan.pool.passes, 0
        self.heads = [Head(plan.pool, [L for L, _ in a], [k for _, k in a], g) for g in range(plan.W // pack.GROUP)]

    def __call__(self, sums, r, tag):
        layer, G = self.n % self.LA, pack.GROUP
        self.n += 1
        app = ((int(tag) >> 20) & 3) * self.LA + layer if self.passes > 1 else layer
        return np.concatenate([h.step(app, layer, int(tag) & 0xFFFFF, r, sums[G * g:G * g + G])[0] for g, h in enumerate(self.heads)])


def stub_band(sums, r, tag):
    """csl/stub.csl"""
    W = sums.shape[0]
    a = sums[:, :12] * r[0]
    b = np.repeat(sums[:, 24:27], 4, 1) * r[1]
    c = np.repeat(sums[:, 28:31], 4, 1) * r[2]
    return ((a + b) + c).astype(F16)
