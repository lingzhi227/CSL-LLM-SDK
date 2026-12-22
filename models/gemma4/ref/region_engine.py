"""The region's twin: every f32 / f16 operation of csl/{stream,router,cell,mid}.csl in their order, so the device must agree bit for bit.

Works on the codes and steps (gen/pack.FeedForward), not on the packed cell words, so a packing error shows up as a mismatch with the device. numpy; f32 and f16 arithmetic round to
nearest even as the PE's does (f16 sums and products computed in f32 and rounded once more are exact: 24 >= 2 * 11 + 2).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import reduction_feeds                                                  # noqa: E402
from models.gemma4.gen.pack import (CH, ED, EX, GELU_S, GF, GW, K, X, FeedForward, FullAttention, WindowAttention, attn_a, attn_b, column_slice,      # noqa: E402
                                     ff_rows, full_a, full_b, full_slice, gelu_table, step16)

F32, F16, F64, U32 = np.float32, np.float16, np.float64, np.uint32
EPS = F32(1e-6)
sys.setrecursionlimit(10000)


def line_sum(coll, parts, offsets):
    """The root's f32 sum of a reduce line. parts [participants, ...]; offsets[p] = offset of participant p on the line."""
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


def fmac(a, b, s):
    """a + b s with one rounding (@fmacs); exact products of f32 in f64, the sum's double rounding is below what can occur twice in a row"""
    return (np.asarray(a, F64) + np.asarray(b, F64) * F64(s)).astype(F32)


def rsqrt(x):
    y = np.array(0x5F3759DF - (int(np.array(x, F32).view(U32)) >> 1), U32).view(F32)[()]
    half = F32(x * F32(0.5))
    for _ in range(4):
        yy = F32(y * y); hyy = F32(half * yy); c = F32(F32(1.5) - hyy); y = F32(y * c)
    return y


def inverse(x):
    """csl/router.csl inverse"""
    y = np.array(0x7EF311C7 - int(np.array(x, F32).view(U32)), U32).view(F32)[()]
    for _ in range(4): a = F32(x * y); b = F32(F32(2.0) - a); y = F32(y * b)
    return y


def exps(x):
    """csl/router.csl exps: exp of numbers <= 0"""
    x = np.maximum(np.asarray(x, F32) * F32(1.4426950408889634), F32(-126.0))
    n = np.rint(x)
    x = x - n.astype(F32)
    y = x * F32(0.0551716610789299)
    for c in (0.2426111251115799, 0.6932609677314758): y = (y + F32(c)) * x
    y = y + F32(0.9999280571937561)
    return (y.view(U32) + (n.astype(np.int64) << 23).astype(np.int64).astype(U32)).view(F32)


def fold(p):
    """sums over the last axis (16) by halving"""
    for n in (8, 4, 2, 1): p = p[..., :n] + p[..., n:2 * n]
    return p[..., 0]


def top8(z):
    """ids in rank order, as the tournament of csl/router.csl finds them"""
    key = ((z.view(U32) & U32(0xFFFFFF80)) | (127 - np.arange(EX)).astype(U32)).view(F32).copy()
    return np.argsort(-key, kind="stable")[:K]


def activations(sums, r):
    """Mid PEs: sums [W, 96] in batches of [e 4][gate 4 | up 4] -> own activations [W, 3, k 2, e 4, q 2] f16, before the experts' weights."""
    W = sums.shape[0]
    s = (sums * r).reshape(W, 3, 4, 2, 4)
    gate, up = s[:, :, :, 0], s[:, :, :, 1]
    q = np.clip(np.rint(gate * GELU_S), -32768, 32767).astype(np.int32)
    y = gelu_table().view(F16)[(q >> 3) + 4096] * gate.astype(F16)
    act = (y * up.astype(F16)).reshape(W, 3, 4, 2, 2).transpose(0, 1, 3, 2, 4).copy()
    act[:, 0, :, 3] *= F16(0)
    return act


def ff_block(plan, L: FeedForward, h, a, o2):
    """One feed-forward block. h, a [hidden] f32, o2 [H] f32: the hidden vector, the attention output before its norm factor, its rows' sums of squares (csl/stream.csl).
    Returns the new h and what the device records."""
    H, W, D = L.H, L.W, 16 * L.H
    ln, oy, ox = plan.lines, plan.cell_y, plan.cell_x
    M1 = F32(1.0 / D)
    h, a = h.reshape(H, X), a.reshape(H, X)
    xh, xa = h.astype(F16).astype(F32), a.astype(F16).astype(F32)
    # ---- first round trip: norms, router ----
    part = np.stack([o2, fold(h * h), fold(h * a), fold(a * a)], 1)
    S = line_sum(ln["nrd"].coll, part, oy)
    rp = rsqrt(F32(F32(S[0] * M1) + EPS))
    x = F32(S[2] * rp); y = F32(S[3] * rp); yy = F32(y * rp)
    s2 = F32(F32(S[1] + x) + x)
    r = rsqrt(F32(F32(F32(s2 + yy) * M1) + EPS))
    z = np.empty(EX, F32)
    for j in range(W):
        if not plan.side(j): continue
        e0 = plan.router_experts(j)
        w = L.router[e0:e0 + 4].astype(F16).astype(F32).reshape(4, H, X)
        pa, pb = np.zeros((H, 4), F32), np.zeros((H, 4), F32)
        for c in range(X):
            pa = pa + w[:, :, c].T * xh[:, c:c + 1]
            pb = pb + w[:, :, c].T * xa[:, c:c + 1]
        t = line_sum(ln["ard"].coll, np.concatenate([pa, pb], 1), oy)
        z[e0:e0 + 4] = fmac(t[:4], t[4:], rp)
    ids = top8(z)
    t = F32(F32(L.router_c) * r)
    p = exps([F32(F32(z[i] - z[ids[0]]) * t) for i in ids])
    s = p[0]
    for v in p[1:]: s = F32(s + v)
    inv = inverse(s)
    p = np.array([F32(F32(v * inv) * F32(L.router_s[i])) for v, i in zip(p, ids)], F32)
    # ---- the block's input ----
    h = fmac(h, a, rp)
    xd, xe = ((h * L.w1.reshape(H, X)).astype(F16).astype(F32), (h * L.w2.reshape(H, X)).astype(F16).astype(F32))
    # ---- A phase: 3 batches of 4 slices, sums [e 4][o 8]. Experts: sums of (code + 8) x that start with -8 sum x (all times 2^-20: exact) ----
    x8 = -8 * fold(xe)
    rows = ff_rows(W)
    ex = len(L.gu) - ED
    batches = [[0, 1, 2, 3], [ED + i % ex for i in ids[:4]], [ED + i % ex for i in ids[4:]]]
    blk = np.arange(H) * X // 32
    acc = np.empty((H, W, 3, 4, 8), F32)
    for b, sl in enumerate(batches):
        xs = xd if b == 0 else xe
        for e, i in enumerate(sl):
            c = L.gu[i][rows].astype(F32).reshape(W, 8, H, X)
            v = np.zeros((H, W, 8), F32) if b == 0 else np.broadcast_to(x8[:, None, None], (H, W, 8))
            if b: c = c + F32(8)
            for n in range(X):
                v = v + c[:, :, :, n].transpose(2, 0, 1) * xs[:, n][:, None, None]
            acc[:, :, b, e] = v * (step16(L.gu_s[i][rows], 20)[:, :, blk].transpose(2, 0, 1).astype(F32) * F32(2.0 ** -20))
    sums = line_sum(ln["ard"].coll, acc.reshape(H, W, 96), oy)                       # [W, 96]
    # ---- mid PEs ----
    act = activations(sums, r)                                                        # [W, 3, k 2, e 4, q 2]
    act[:, 1:] = act[:, 1:] * p.astype(F16).reshape(1, 2, 1, 4, 1)
    own = act.reshape(W, 3, 16)
    pkt = np.concatenate([own[0::2], own[1::2]], -1)                                   # [pairs, 3, 32]: [k 4][e 4][c' 2]
    pkt = np.repeat(pkt, 2, 0)                                                         # [W, 3, 32]
    # ---- B phase ----
    half = 8 * (np.arange(W) % 2)
    ch = 8 * (np.arange(W) // 2)
    outs = X * np.arange(H)[:, None, None] + half[None, :, None] + np.arange(8)[None, None]
    tot = np.zeros((W, H, 32), F32)
    for b, sl in enumerate(batches):
        tiles = []
        for i in sl:
            c = L.down[i][outs[..., None], (ch[:, None] + np.arange(8))[None, :, None, :]].astype(F32)                 # [H, W, r 8, c 8]
            s = step16(L.down_s[i][outs, (ch // 32)[None, :, None]]).astype(F32)
            tiles.append((c * s[..., None]).astype(F16).astype(F32))
        at = 0 if b == 0 else 16
        idx = at + half[:, None, None] + np.arange(8)[None, None]                       # [W, 1, 8]
        cur = np.take_along_axis(tot, np.broadcast_to(idx, (W, H, 8)), 2)
        for k in range(4):
            for e in range(4):
                for c1 in range(2):
                    xv = pkt[:, b, 8 * k + 2 * e + c1].astype(F32)
                    cur = cur + tiles[e][:, :, :, 2 * k + c1].transpose(1, 0, 2) * xv[:, None, None]
        np.put_along_axis(tot, np.broadcast_to(idx, (W, H, 8)), cur, 2)
    total = line_sum(ln["brd"].coll, tot, ox)                                          # [H, 32]
    # ---- second round trip: the three post norms ----
    d, m = total[:, :16], total[:, 16:]
    u, v = d * L.v1.reshape(H, X).astype(F32), m * L.v2.reshape(H, X).astype(F32)
    S = line_sum(ln["nrd"].coll, np.stack([fold(q) for q in (d * d, m * m, u * u, u * v, v * v)], 1), oy)
    rd, rm = rsqrt(F32(F32(S[0] * M1) + EPS)), rsqrt(F32(F32(S[1] * M1) + EPS))
    uu, uv, vv = F32(F32(S[2] * rd) * rd), F32(F32(S[3] * rd) * rm), F32(F32(S[4] * rm) * rm)
    ry = rsqrt(F32(F32(F32(F32(F32(uu + uv) + uv) + vv) * M1) + EPS))
    cu, cv = F32(ry * rd), F32(ry * rm)
    wp, sc = L.wp.reshape(H, X).astype(F32), F32(L.s)
    out = fmac(fmac(h * sc, u * wp * sc, cu), v * wp * sc, cv)
    return out.reshape(-1), dict(r_pa=rp, r=r, z=z, ids=ids, p=p, sums=sums, act=own.reshape(W, 48), total=total, cu=cu, cv=cv)


def attn_block(plan, L, h, t, caches):
    """One attention block, window or full, at position t. caches[g]: the cache of KV head g (ref/pool_engine.step, ref/fpool_engine.step); row t is written.
    Returns the output before its norm factor, a [hidden], its rows' sums of squares o2 [H], and records."""
    from models.gemma4.ref import fpool_engine as fe, pool_engine as pe, rope
    full = isinstance(L, FullAttention)
    inv = rope.inv_freq(full)
    H, W = plan.H, plan.W
    ln, oy, ox = plan.lines, plan.cell_y, plan.cell_x
    x = (h.reshape(H, X) * L.w_in.reshape(H, X).astype(F32)).astype(F16).astype(F32)
    c, st = (full_a if full else attn_a)(L, W)
    NO = c.shape[1]
    w = c.astype(F32).reshape(W, NO, H, X)
    acc = np.zeros((H, W, NO), F32)
    for n in range(X):
        acc = acc + w[:, :, :, n].transpose(2, 0, 1) * x[:, n][:, None, None]
    acc = acc * (step16(st, 20)[:, :, np.arange(H) * X // 32].transpose(2, 0, 1).astype(F32) * F32(2.0 ** -20))
    sums = line_sum(ln["ard"].coll, acc, oy)                                            # [W, 64 | 96]
    NG = 8 if full else 4                                                               # groups of 8 channels per column
    pkt = np.zeros((W, 8 * NG), F16)
    gw, of = (GF, full_slice) if full else (GW, column_slice)
    for g in range(W // gw):
        order = sorted((j for j in range(gw * g, gw * g + gw) if of(j)), key=lambda j: of(j)[1])
        if full:
            o, _ = fe.step(plan.fpool, t, [fe.band_in(sums[j], t, s, inv) for s, j in enumerate(order)], caches[g], F32(L.wqk))
            for s, j in enumerate(order): pkt[j] = fe.packet(o, s)
        else:
            band = [pe.band_in(sums[j], t, s, inv) for s, j in enumerate(order)]
            o, _ = pe.step(plan.wpool, t, np.stack([b[0] for b in band]), np.stack([b[1] for b in band]), caches[g], F32(L.wqk))
            for s, j in enumerate(order): pkt[j] = o[:, pe.DIMS[s]].reshape(2, 2, 4, 2).transpose(2, 0, 1, 3).reshape(32)
    c, st = (full_b if full else attn_b)(L, W)                                          # [W, e, channel, hidden], [W, e, hidden]
    tiles = (c.astype(F32) * step16(st).astype(F32)[:, :, None, :]).astype(F16).astype(F32).reshape(W, NG, 8, H, X)
    tot = np.zeros((W, H, X), F32)
    for b in range(NG // 4):
        for k in range(4):
            for e in range(4):
                for c1 in range(2):
                    tot = tot + tiles[:, 4 * b + e, 2 * k + c1] * pkt[:, 32 * b + 8 * k + 2 * e + c1].astype(F32)[:, None, None]
    total = line_sum(ln["brd"].coll, tot, ox)                                             # [H, 16]
    a = total * L.w_pa.reshape(H, X).astype(F32)
    return a.reshape(-1), fold(total * total), dict(sums=sums, packet=pkt, total=total)


def run_region(plan, blocks, h, t=0, caches=None):
    """All blocks of a region at position t. caches[n]: the KV heads' caches of its n-th attention block. Returns h and the blocks' records."""
    out, n = [], 0
    a, o2 = np.zeros(h.size, F32), np.zeros(plan.H, F32)
    for b in blocks:
        if not isinstance(b, FeedForward):
            a, o2, rec = attn_block(plan, b, h, t, caches[n]); n += 1
        else:
            h, rec = ff_block(plan, b, h, a, o2)
            a, o2 = np.zeros(h.size, F32), np.zeros(plan.H, F32)
        out.append(rec)
    return h, out


def empty_caches(blocks, positions):
    """Caches for `positions` positions of every attention block."""
    from models.gemma4.ref import fpool_engine as fe
    win = lambda: dict(K=np.zeros((positions, 16, 16), F16), V=np.zeros((positions, 16, 16), F16), fk=np.ones(positions, F32), fv=np.ones(positions, F32))
    return [[fe.empty(positions) if isinstance(b, FullAttention) else win() for _ in range(b.groups)] for b in blocks if not isinstance(b, FeedForward)]
