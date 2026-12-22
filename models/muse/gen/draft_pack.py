"""Weights of the drafter's cells and constants of its other PEs, from the GGUFs (docs/drafter.md sections 2, 3 and 5). numpy only.

A cell holds tiles: packed codes [inputs][outputs], then steps and mins in f16. Decoded element: t = c 2^(16-b). Values on the fabric: x' = f16(x 2^-XS), XS of the packet's kind. A tile's blocks (16 or 32 inputs):
    z = f16(f16 sum over the block's inputs of t x'  times s),   y += z,   s = f16(S 2^(b - 16 + XS + E));    then per K-quant block with mins  y += m (sum of its x'),  m = f16(-M' 2^(XS + E))
so every sum y (f32) carries 2^E. The packed forms of the codes: csl/dtile.csl.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from models.muse.gen import pack
from models.muse.gen.draft_shape import PART, PROD, XD, DraftShape, cell_size
from models.muse.gen.pack import Mat
from models.muse.ref import rope

F16, F32, F64, U16, U32 = np.float16, np.float32, np.float64, np.uint16, np.uint32


@dataclass
class Scales:
    """Powers of two, from the ranges on real text (experiments/draft_ranges.py; a product c 2^(16-b) x' and a block's sum stay below 65,504, with a factor of 2.5 or more to the largest value seen).
    The hidden values travel as x' = f16(f16(h) f16(w 2^-X)), not divided by the RMS of h: the norm's factor is applied to the sums by the row PEs. So every norm has its own X: X[n - 1] of norm n = 1 .. 2 NL + 1
    (attention and MLP of every layer in turn, output). Sums of a tile on x' carry 2^(G - X)."""
    E: int = 4                               # sums of o and down: up to 400
    EF: int = 2                              # sums of the projection: up to 2,300
    XC: int = 12                             # features h w: up to 1,600
    XF: int = 13                             # the target's hidden vectors: up to 3,300 at position 0
    XO: int = 8                              # attention output: up to 21
    XM: int = 8                              # activations: up to 102
    G: int = 14                              # gate, up, q, k, v
    GV: int = 12                             # vocabulary: scores up to 75 times the RMS of h, up to 27
    KEY: int = 6                             # a score's key in the maximum over the rows is round(score 2^KEY), 13 bits; the winners lie between 27 and 75
    X: tuple = (2, 5, 6, 6, 8, 7, 9, 8, 9, 9, 9)

    @staticmethod
    def same(NL, X=5):
        """for random models: the same X for all norms"""
        return Scales(X=(X,) * (2 * NL + 1))


@dataclass
class Layer:
    gate: Mat; up: Mat; down: Mat; q: Mat; k: Mat; v: Mat; o: Mat
    n_in: np.ndarray; n_ff: np.ndarray       # [D], the norms before the two sub-blocks
    qn: np.ndarray; kn: np.ndarray           # [hd]


@dataclass
class Model:
    """Matrices [outputs, inputs]. head: the rows of the short vocabulary, ids: their tokens. mask: the mask token's embedding; e_rms: factor of the embedding that the bus brings (it was divided by its RMS)"""
    fc: Mat
    n_enc: np.ndarray
    layers: List[Layer]
    n_out: np.ndarray
    head: Mat
    ids: np.ndarray
    mask: np.ndarray
    e_rms: float


# ---- packed codes: c [.., n] signed -> [.., words] u16
def words(n: int, b: int) -> int: return {4: n // 4, 5: n // 3, 6: 3 * (n // 8)}[b]


def pack_codes(c: np.ndarray, b: int) -> np.ndarray:
    n = c.shape[-1]
    u = (c.astype(np.int32) & (2 ** b - 1)).astype(U32)
    if b < 6:
        k = {4: 4, 5: 3}[b]
        assert n % k == 0
        f = u.reshape(*u.shape[:-1], k, n // k)
        return sum(f[..., i, :] << (16 - b * (i + 1)) for i in range(k)).astype(U16)
    assert n % 8 == 0
    f = u.reshape(*u.shape[:-1], 8, n // 8)
    c6, c7 = f[..., 6, :], f[..., 7, :]
    low = [c6 >> 2, c7 >> 2, (c6 & 3) << 2 | c7 & 3]
    return np.concatenate([(f[..., p, :] << 10 | f[..., 3 + p, :] << 4 | low[p]) for p in range(3)], -1).astype(U16)


def pack_qkv(c: np.ndarray) -> np.ndarray:
    """c [.., 64, 24]: q and k 4-bit, v 6-bit codes"""
    sh = c.shape[:-2]
    top = c.astype(np.int32).copy()
    top[..., 16:] >>= 2
    lo = (c[..., 16:].astype(np.int32) & 3).astype(U32).reshape(*sh, 8, 64)
    return np.concatenate([pack_codes(top.reshape(*sh, 64 * 24), 4), sum(lo[..., g, :] << (14 - 2 * g) for g in range(8)).astype(U16)], -1)


# ---- tiles of all cells
@dataclass
class Tile:
    """One kind of tile in all cells of some rows. c [R, W, inputs, outputs] signed codes; bits: per output; size: inputs per block; s [R, W, blocks, outputs] f16; m [R, W, K-quant blocks, outputs] f16 or None"""
    c: np.ndarray
    bits: np.ndarray
    size: int
    s: np.ndarray
    m: np.ndarray

    def decoded(t) -> np.ndarray: return (t.c.astype(F32) * np.exp2(16 - t.bits).astype(F32)).astype(F16)

    def words(t) -> np.ndarray:
        """[R, W, words] u16"""
        sh = t.c.shape[:2]
        flat = lambda a: a.reshape(*sh, -1).view(U16)
        if len(set(t.bits.tolist())) > 1:                                # qkv: the steps of q and k stand once per 32 inputs
            return np.concatenate([pack_qkv(t.c), flat(np.ascontiguousarray(t.s[:, :, ::2, :16])), flat(np.ascontiguousarray(t.m[..., :16])), flat(np.ascontiguousarray(t.s[..., 16:]))], -1)
        return np.concatenate([pack_codes(t.c.reshape(*sh, -1), int(t.bits[0])), flat(t.s)] + ([] if t.m is None else [flat(t.m)]), -1)


def step16(m: Mat, XS, E): return np.ldexp(m.S.astype(F64), m.bits - 16 + XS + E).astype(F16)
def min16(m: Mat, XS, E): return None if m.M is None else (-np.ldexp(m.M.astype(F64), XS + E)).astype(F16)


def from_column(m: Mat, rows: np.ndarray, half, XS, E) -> Tile:
    """inputs: the 64 hidden values of the column (half: 32 of them; None: all); outputs: matrix rows [R, O]"""
    R, O = rows.shape
    W, nb = m.c.shape[1] // XD, XD // m.block
    f = lambda a, k: a[rows.reshape(-1)].reshape(R, O, W, k).transpose(0, 2, 3, 1)           # [R, W, k, O]
    cut = (lambda a: a) if half is None else (lambda a: a[:, :, half * a.shape[2] // 2:(half + 1) * a.shape[2] // 2])
    c = np.ascontiguousarray(cut(f(m.c, XD)))
    s = np.ascontiguousarray(cut(f(step16(m, XS, E), nb)))
    mn = None if m.M is None else np.ascontiguousarray(cut(f(min16(m, XS, E), 2)))
    return Tile(c, np.full(O, m.bits), m.block, s, mn)


def to_column(m: Mat, cols: np.ndarray, size, outs, XS, E) -> Tile:
    """outputs: `outs` of the 64 hidden values of the column; inputs: matrix columns [R, I], runs of at most `size` inside one block"""
    R, I = cols.shape
    W, O = m.c.shape[0] // XD, len(range(XD)[outs])
    g = lambda a, idx: a.reshape(W, XD, -1)[:, outs][:, :, idx.reshape(-1)].reshape(W, O, *idx.shape).transpose(2, 0, 3, 1)      # [R, W, idx, O]
    first = cols[:, ::size]
    return Tile(np.ascontiguousarray(g(m.c, cols)), np.full(O, m.bits), size, np.ascontiguousarray(g(step16(m, XS, E), first // m.block)),
                None if m.M is None else np.ascontiguousarray(g(min16(m, XS, E), first // 32)))


def join(a: Tile, b: Tile) -> Tile:
    return Tile(np.concatenate([a.c, b.c], -1), np.concatenate([a.bits, b.bits]), a.size, np.concatenate([a.s, b.s], -1), np.concatenate([a.m, b.m], -1))


class Tiles:
    """The tiles of rows `rows` (default: all), made when they are asked for"""

    def __init__(t, s: DraftShape, M: Model, z: Scales, rows=None):
        t.s, t.M, t.z = s, M, z
        t.rows = np.arange(s.rows) if rows is None else np.asarray(rows)
        t.act = np.array([R for R in t.rows if s.head(R)], int)

    def source(t, k, half) -> Tile:
        """the k-th source (0, 1) of the rows that have it"""
        s = t.s
        first = np.array([s.sources_of(R)[k] * s.D + 32 * (R % s.H) for R in t.rows if len(s.sources_of(R)) > k])
        return to_column(t.M.fc, first[:, None] + np.arange(32), 32, slice(32 * half, 32 * half + 32), t.z.XF, t.z.EF)

    def mlp(t, l, half) -> Tile:
        ch, L = np.array([t.s.channels(R) for R in t.rows]), t.M.layers[l]
        X = t.z.X[2 * l + 1]
        return join(from_column(L.gate, ch, half, X, t.z.G - X), from_column(L.up, ch, half, X, t.z.G - X))

    def down(t, l) -> Tile:
        ch = np.array([t.s.channels(R) for R in t.rows])
        return to_column(t.M.layers[l].down, ch, 16, slice(None), t.z.XM, t.z.E)

    def qkv(t, l) -> Tile:
        """rows with a part of a head. Blocks of 16 inputs; the steps of q and k are repeated, the mins of v are zero"""
        s, L, z = t.s, t.M.layers[l], t.z
        hr = [s.head(R) for R in t.act]
        rq = np.array([[h * s.hd + d for d in s.qk_dims(r)] for h, r in hr])
        rk = np.array([[h // s.group * s.hd + d for d in s.qk_dims(r)] for h, r in hr])
        rv = np.array([[h // s.group * s.hd + d for d in s.v_dims(r)] for h, r in hr])
        q, k, v = (from_column(m, r, None, z.X[2 * l], z.G - z.X[2 * l]) for m, r in ((L.q, rq), (L.k, rk), (L.v, rv)))
        rep = lambda a: np.repeat(a, 2, 2)
        return Tile(np.concatenate([q.c, k.c, v.c], -1), np.concatenate([q.bits, k.bits, v.bits]), 16, np.concatenate([rep(q.s), rep(k.s), v.s], -1),
                    np.concatenate([q.m, k.m, np.zeros_like(q.m)], -1))

    def out(t, l) -> Tile:
        s = t.s
        cols = np.array([[h * s.hd + d for d in s.v_dims(r)] for h, r in (s.head(R) for R in t.act)])
        return to_column(t.M.layers[l].o, cols, 8, slice(None), t.z.XO, t.z.E)

    def vocab(t, part, half) -> Tile:
        """a part of 48 tokens of the rows that have so many"""
        return from_column(t.M.head, np.array([t.s.first_token(R) + PART * part + np.arange(PART) for R in t.rows if t.s.parts(R) > part]), half, t.z.X[-1], t.z.GV - t.z.X[-1])


# ---- cell memory
def cell_words(s: DraftShape, M: Model, z: Scales, rows=None) -> np.ndarray:
    """[R, W, cell_size + 2] u16: the tiles, then the cell's role"""
    t = Tiles(s, M, z, rows)
    out = np.zeros((len(t.rows), s.W, cell_size(s) + 2), U16)
    out[..., -2:] = cell_roles(s, t.rows)[..., None].view(U16)
    at = np.zeros(len(t.rows), int)

    def put(who, w):                                                             # w: the tile of the rows `who` (a mask), in their order
        g = np.flatnonzero(who)
        for a in np.unique(at[g]): out[g[at[g] == a], :, a:a + w.shape[2]] = w[at[g] == a]
        at[g] += w.shape[2]
    every, active = np.ones(len(t.rows), bool), np.array([s.head(R) is not None for R in t.rows])
    for k in (0, 1):
        who = np.array([len(s.sources_of(R)) > k for R in t.rows])
        for h in (0, 1):
            if who.any(): put(who, t.source(k, h).words())
    for l in range(s.NL):
        if active.any(): put(active, t.qkv(l).words()); put(active, t.out(l).words())
        for h in (0, 1): put(every, t.mlp(l, h).words())
        put(every, t.down(l).words())
    for k in range(max(s.va, s.vi)):
        who = np.array([s.parts(R) > k for R in t.rows])
        for h in (0, 1):
            if who.any(): put(who, t.vocab(k, h).words())
    assert (at == [cell_size(s, R) for R in t.rows]).all()
    return out


def cell_roles(s: DraftShape, rows=None) -> np.ndarray:
    """[R, W] u32, csl/dcell.csl role"""
    rows = np.arange(s.rows) if rows is None else np.asarray(rows)
    i = rows % s.H
    two = np.array([len(s.sources_of(R)) == 2 for R in rows])
    mine = two[:, None] & (i[:, None] // 2 == np.arange(s.W))
    part = np.array([s.parts(R) for R in rows])
    return ((np.array([s.head(R) is not None for R in rows]) + 2 * two + (part << 16))[:, None] + mine * (4 + 8 * (i % 2)[:, None])).astype(U32)


# ---- constants of the other PEs
def mid_weights(s: DraftShape, M: Model, z: Scales) -> np.ndarray:
    """[W, 2 NL + 2, 64] f16: the norms' weights in the order of their use (features, every layer's two, output) times the power of two of their packet"""
    f = [np.ldexp(M.n_enc.astype(F64), -z.EF - z.XC)] + [np.ldexp(n.astype(F64), -x) for n, x in zip([n for L in M.layers for n in (L.n_in, L.n_ff)] + [M.n_out], z.X)]
    return np.stack(f).astype(F16).reshape(len(f), s.W, XD).transpose(1, 0, 2)


def mid_scalars(M: Model, z: Scales) -> np.ndarray:
    """factor of the sums, of the anchor's embedding"""
    return np.array([2.0 ** -z.E, M.e_rms], F32)


def centre_scalars(s: DraftShape, z: Scales, eps=1e-5) -> np.ndarray:
    """r = 1 / sqrt(S k + e): [k of the features, k of the hidden values, e]"""
    return np.array([2.0 ** (-2 * z.EF) / s.D, 1.0 / s.D, eps], F32)


def row_layers(s: DraftShape, M: Model, z: Scales) -> np.ndarray:
    """[R, NL, 20] f32: the learned weights of the row's 8 dims of q, then of k (zeros where the row has no part of a head); factors of the attention sums of the block's and of the context's positions, of gate and up"""
    out = np.zeros((s.rows, s.NL, 20), F32)
    for l, L in enumerate(M.layers):
        ea, em = z.G - z.X[2 * l], z.G - z.X[2 * l + 1]
        out[:, l, 16:] = [2.0 ** -ea, 2.0 ** (z.XC - z.X[2 * l] - ea), 2.0 ** (pack.GATE - em), 2.0 ** (-em - pack.GATE - pack.SIG - z.XM)]
        for R in range(s.rows):
            if s.head(R): d = s.qk_dims(s.head(R)[1]); out[R, l, :16] = np.r_[L.qn[d], L.kn[d]]
    return out


def row_inv(s: DraftShape) -> np.ndarray:
    """[R, 4] f32: frequencies of the row's rope pairs"""
    return np.stack([rope.INV_FREQ[np.array(s.qk_dims(s.head(R)[1])[:4]) * (128 // s.hd)] if s.head(R) else np.zeros(4, F32) for R in range(s.rows)])


def row_scalars(z: Scales) -> np.ndarray:
    """csl/drow.csl: features, score, attention output"""
    return np.array([2.0 ** -z.XF, 2.0 ** (z.KEY - z.GV + z.X[-1]), 2.0 ** -z.XO], F32)


def row_ids(s: DraftShape, M: Model) -> np.ndarray:
    """[R, 48 parts] u32 token numbers, zeros behind the row's last part"""
    out = np.zeros((s.rows, PART * max(s.va, s.vi)), U32)
    for R in range(s.rows): n = PART * s.parts(R); out[R, :n] = M.ids[s.first_token(R):s.first_token(R) + n]
    return out


def uploads(s: DraftShape, M: Model, z: Scales) -> dict:
    """The symbol c32 of the PEs beside the cells. row [R, ..] csl/drow.csl: factors 7 | role | per layer 20 | frequencies 4 | up to a multiple of 8 | sigma table 1,024 | tokens; lane [R, 1] csl/dlane.csl: role;
    mid [W, ..] csl/dmid.csl: weights (f16) | the mask's embedding 64 | scalars 2; centre [4] csl/dctl.csl"""
    f = lambda a: np.ascontiguousarray(a).view(F32)
    role = f(cell_roles(s)[:, :1] & U32(0xFFFF0003))
    one = lambda v, n: np.tile(v, (n, 1))
    row = np.concatenate([one(np.r_[row_scalars(z), np.zeros(4, F32)], s.rows), role, row_layers(s, M, z).reshape(s.rows, -1), row_inv(s)], 1)
    return dict(lane=role, centre=np.r_[centre_scalars(s, z), F32(0)], mid=np.concatenate([f(mid_weights(s, M, z).reshape(s.W, -1)), M.mask.reshape(s.W, XD), one(mid_scalars(M, z), s.W)], 1),
                row=np.concatenate([row, np.zeros((s.rows, -row.shape[1] % 8), F32), one(f(pack.sigma_table()), s.rows), f(row_ids(s, M))], 1))


# ---- from the files
def layer_from(g, l) -> Layer:
    b = f"blk.{l}."
    m = lambda n: pack.mat(g, b + n + ".weight")
    v = lambda n: g.vector(b + n + ".weight").astype(F32)
    return Layer(m("ffn_gate"), m("ffn_up"), m("ffn_down"), m("attn_q"), m("attn_k"), m("attn_v"), m("attn_output"), v("attn_norm"), v("ffn_norm"), v("attn_q_norm"), v("attn_k_norm"))


def short_list(s: DraftShape, vocab=202048, special=200000) -> np.ndarray:
    """the tokens with the smallest numbers (they were merged first) and the special ones"""
    return np.r_[np.arange(s.vocab - (vocab - special)), np.arange(special, vocab)]


def model_from(target, drafter, ids, mask_token, e_rms, s: DraftShape = PROD) -> Model:
    """target, drafter: ref/gguf.GGUF of the two files"""
    e = pack.mat(target, "output.weight")
    return Model(pack.mat(drafter, "fc.weight"), drafter.vector("enc.output_norm.weight").astype(F32), [layer_from(drafter, l) for l in range(s.NL)], drafter.vector("output_norm.weight").astype(F32),
                 Mat(e.bits, e.c[ids], e.S[ids], e.M[ids]), np.asarray(ids), target.f32("token_embd.weight", mask_token, mask_token + 1)[0], e_rms)
