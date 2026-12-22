"""The region's twin: every f32 / f16 operation of csl/{stream,norm,cell,mid}.csl in their order, so the device must agree bit for bit.

Works on the codes, steps and mins (gen/pack.Mat), not on the packed cell words, so a packing error shows up as a mismatch with the device. numpy; f32 and f16 arithmetic round to nearest
even as the PE's does (f16 sums and products computed in f32 and rounded once more are exact: 24 >= 2 * 11 + 2).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import reduction_feeds                                    # noqa: E402
from models.muse.gen import pack, qtile                                                  # noqa: E402
from models.muse.gen.pack import GATE, SIG, Layer, Mat, Scales, attn_rows, sigma_table   # noqa: E402

F32, F16, F64, U32 = np.float32, np.float16, np.float64, np.uint32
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


def fold(p):
    """sums over the last axis by halving: s[:n] += s[n:2n]"""
    p = np.array(p, F32)
    n = p.shape[-1] // 2
    while n > 0:
        p = p[..., :n] + p[..., n:2 * n]
        n //= 2
    return p[..., 0]


def mean16(x):
    """a packet's mean: f16 values [.., n] -> f16"""
    return (fold(x.astype(F32)) * F32(0.0625)).astype(F16)


def sigma(v):
    """v = g 2^GATE -> f32(sigma(g) 2^SIG), csl/mid.csl"""
    q = np.clip(np.rint(v), -32768, 32767).astype(np.int32)
    t = sigma_table()[(q >> 6) + 512]
    t0, t1 = (t & 0xFFFF).astype(np.uint16).view(F16), (t >> 16).astype(np.uint16).view(F16)
    return ((q & 63).astype(F16) * t1 + t0).astype(F32)


def tile_sums(m: Mat, outs, in0, n, xs, mean):
    """csl/qtile.csl sums and mins of tiles with outputs outs [.., O] and inputs in0 [..] .. + n; xs [.., n] f16, mean [..] f16 -> [.., O] f32"""
    outs = np.asarray(outs); in0 = np.broadcast_to(np.asarray(in0), outs.shape[:-1])
    c = m.c[outs[..., None, :], (in0[..., None] + np.arange(n))[..., :, None]]
    nb = 2 if m.bits == 6 and n > 16 else 1
    s = np.stack([m.step16()[outs, (in0 // m.block + b)[..., None]] for b in range(nb)], -2)
    mm = m.min16()[outs, (in0 // 32)[..., None]] if m.bits < 6 else None
    return qtile.sums(c, m.bits, s, mm, np.broadcast_to(xs, (*outs.shape[:-1], n)), np.broadcast_to(mean, outs.shape[:-1]))


def cells_sums(t: pack.Cells, xs, mean):
    """the same for all cells at once: xs [H | 1, columns | 1, inputs] f16, mean [H | 1, columns | 1] -> [H, columns, outputs]"""
    P = t.c.shape[:2]
    return qtile.sums(t.c, t.bits, t.s, t.m, np.broadcast_to(xs, (*P, t.c.shape[2])), np.broadcast_to(mean, P))


def start(h, pre):
    """stream PEs: x' [H, 32] f16 and its mean [H]"""
    x = (h * pre).astype(F16)
    return x, mean16(x)


def block(plan, l, L: Layer, kind, h, z: Scales, r_pre, consts, attention=None, cells=None):
    """cells: gen/pack.layer_cells of the layer (production shapes; without it the tiles are gathered from the matrices one by one).
    One block. h [H, 32] f32. kind "a" (attention) or "m". attention(sums [W, 16] f32, r_pre) -> f16 [W, 8], the band's answer (None: zeros).
    Returns the new h, the next block's r_pre, and what the device records."""
    s = plan.shape
    H, W, D = s.H, s.W, 32 * s.H
    ln, oy, ox = plan.lines, plan.cell_y, plan.cell_x
    M1 = F32(1.0 / D)
    b = 2 * l + (kind == "m")
    pre, post = consts["stream"][:, b, :32], consts["stream"][:, b, 32:]
    x, mx = start(h, pre)
    # ---- A
    in0 = 32 * np.arange(H)
    if cells is not None:
        acc = np.zeros((H, W, 64 if kind == "m" else 16), F32)
        for i, at in (((0, 0), (1, 32)) if kind == "m" else ((3, 0), (4, 8), ("k", 0), ("v", 0))):
            cols, t = cells[i]
            acc[:, cols, at:at + t.c.shape[3]] = cells_sums(t, x[:, None], mx[:, None])
    elif kind == "m":
        ch = np.arange(32 * W).reshape(W, 32)
        o = np.broadcast_to(ch[None], (H, W, 32)); i0 = np.broadcast_to(in0[:, None], (H, W))
        xs, ms = np.broadcast_to(x[:, None], (H, W, 32)), np.broadcast_to(mx[:, None], (H, W))
        acc = np.concatenate([tile_sums(L.gate, o, i0, 32, xs, ms), tile_sums(L.up, o, i0, 32, xs, ms)], -1)
    else:
        acc = np.zeros((H, W, 16), F32)
        for j in range(W):
            at = 0
            for name, rows, first in attn_rows(s, j):
                if first is not None: continue
                acc[:, j, at:at + len(rows)] = tile_sums(getattr(L, name), np.broadcast_to(rows, (H, len(rows))), in0, 32, x, mx)
                at += len(rows)
    sums = line_sum(ln["ard"].coll, acc, oy)                                               # [W, 64 | 16]
    # ---- mid PEs
    k = consts["mid"].reshape(-1, 3)[l]
    if kind == "m":
        v = sums[:, :32] * F32(k[0] * r_pre)
        t = sums[:, 32:] * F32(k[1] * r_pre)
        pkt = ((t * v) * sigma(v)).astype(F16)
    else:
        pkt = np.zeros((W, 8), F16)
        if attention is not None:
            oo = attention(sums, r_pre)
            q = np.array([pack.role_of(s, j) == 1 for j in range(W)])
            v = sums[:, 8:] * F32(k[2] * r_pre)
            pkt[q] = (oo.astype(F32) * sigma(v) * F32(2.0 ** -SIG)).astype(F16)[q]
    mp = mean16(pkt)
    # ---- B
    outs = 32 * np.arange(H)[:, None] + np.arange(32)
    tot = np.zeros((W, H, 32), F32)
    if cells is not None:
        cols, t = cells[2 if kind == "m" else 5]
        tot[cols] = cells_sums(t, pkt[None, cols], mp[None, cols]).transpose(1, 0, 2)
    elif kind == "m":
        o = np.broadcast_to(outs[None], (W, H, 32)); i0 = np.broadcast_to(32 * np.arange(W)[:, None], (W, H))
        tot[:] = tile_sums(L.down, o, i0, 32, np.broadcast_to(pkt[:, None], (W, H, 32)), np.broadcast_to(mp[:, None], (W, H)))
    else:
        for j in range(W):
            for name, rows, first in attn_rows(s, j):
                if first is not None: tot[j] = tile_sums(L.o, outs, np.full(H, first), 8, pkt[j], mp[j])
    total = line_sum(ln["brd"].coll, tot, ox)                                              # [H, 32]
    # ---- the round trip to the norm PE
    a = total * post
    S = line_sum(ln["nrd"].coll, fold(total * total), oy)
    rp = rsqrt(F32(F32(F32(S * consts["norm"][b]) * M1) + F32(1e-8)))
    new = fmac(h, a, rp)
    return new, first_r(plan, new), dict(sums=sums, packet=pkt, total=total, norms=[rp, r_pre, S, line_sum(ln["nrd"].coll, fold(h * h), oy)])


def head_block(plan, m: Mat, w_out, h, valid, fast=False):
    """csl/cell.csl head, csl/mid.csl argmax: m = the head's matrix [W plan.head, hidden] (5 bits, padded with zero rows behind the vocabulary), w_out [hidden] f32 = the output norm's weights times
    2^-XS, valid [W] tokens of every column; fast: all cells at once. Returns (token, M, logits [W, HEAD])."""
    s, T = plan.shape, plan.head
    x, mx = start(h, np.asarray(w_out, F32).reshape(s.H, 32))
    parts = [(k, min(32, T - k)) for k in range(0, T, 32)]
    out = []
    for k, n in parts:
        acc = np.zeros((s.H, s.W, n), F32)
        if fast: acc = cells_sums(pack.a_cells(m, np.arange(s.W)[:, None] * T + k + np.arange(n), s.H), x[:, None], mx[:, None])
        for j in range(0 if fast else s.W):
            o = np.broadcast_to(np.arange(j * T + k, j * T + k + n), (s.H, n))
            acc[:, j] = tile_sums(m, o, 32 * np.arange(s.H), 32, x, mx)
        out.append(line_sum(plan.lines["ard"].coll, acc, plan.cell_y))
    y = np.concatenate(out, 1)
    for j in range(s.W): y[j, valid[j]:] = F32(-3.0e38)
    return int(np.argmax(y.reshape(-1))), y.max(), y


def first_r(plan, h):
    """r_pre of a block whose input is h"""
    S = line_sum(plan.lines["nrd"].coll, fold(h * h), plan.cell_y)
    return rsqrt(F32(F32(S * F32(1.0 / (32 * plan.H))) + F32(1e-5)))


def run_region(plan, layers, h, z: Scales, attention=None, cells=None):
    """All blocks of a region for one position. h [H, 32] f32. attention(l, sums, r_pre) or None; cells: function of the layer number -> gen/pack.layer_cells. Returns h and the blocks' records."""
    consts = dict(stream=pack.stream_constants(plan.shape, layers, z), norm=pack.norm_constants(layers, z), mid=pack.mid_constants(layers, z))
    r, out = first_r(plan, h), []
    for l, L in enumerate(layers):
        ce = cells(l) if cells else None
        for kind in "am":
            h, r, rec = block(plan, l, L, kind, h, z, r, consts, (lambda s, rp, l=l: attention(l, s, rp)) if attention and kind == "a" else None, ce)
            out.append(rec)
    return h, out
