"""Weights of the wafer from the GGUF: cell words, constants of the stream, norm and mid PEs (docs/design.md sections 4 to 6). numpy only.

Everything here is in the official order of rows. A matrix is `Mat`: signed codes [outputs, inputs], steps S and centred mins M' per block: w = S c - M'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from models.muse.gen import qtile
from models.muse.gen.shape import PROD, Shape

F16, F32, F64, U16, U32 = np.float16, np.float32, np.float64, np.uint16, np.uint32
E = 13                                  # the sums of the cells carry 2^E
MEAN = 4                                # a packet's mean is its sum / 2^MEAN
GATE, SIG = 11, 15                      # csl/mid.csl: fixed point of the gates, scale of the sigma table


@dataclass
class Mat:
    bits: int
    c: np.ndarray                       # i8 [outputs, inputs]
    S: np.ndarray                       # f32 [outputs, inputs / block]
    M: Optional[np.ndarray]             # f32 [outputs, inputs / 32], None for 6 bits

    @property
    def block(s): return 16 if s.bits == 6 else 32

    def f32(s, rows=slice(None)) -> np.ndarray:
        w = np.repeat(s.S[rows], s.block, 1) * s.c[rows].astype(F32)
        return w if s.M is None else w - np.repeat(s.M[rows], 32, 1)

    def step16(s, rows=slice(None)): return np.ldexp(s.S[rows].astype(F64), E - qtile.lsb(s.bits)).astype(F16)
    def min16(s, rows=slice(None)): return (-np.ldexp(s.M[rows].astype(F64), E + MEAN)).astype(F16)


def mat(g, name, rows=None) -> Mat:
    """From a GGUF (ref/gguf.py). rows: GGUF rows in the order wanted."""
    c = g.codes(name)
    bits = {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6}[c.type]
    per = 256 // c.blocks
    S = np.repeat(c.d.astype(F32), per, 1) * c.ls.astype(F32)
    M = None if c.lm is None else (np.repeat(c.dmin.astype(F64), per, 1) * c.lm - S.astype(F64) * 2 ** (bits - 1)).astype(F32)
    code = (c.code.astype(np.int16) - 2 ** (bits - 1)).astype(np.int8)
    m = Mat(bits, code, S, M)
    return m if rows is None else Mat(bits, m.c[rows], m.S[rows], None if M is None else M[rows])


@dataclass
class Layer:
    """One layer: matrices in the official order, norm weights as 1 + w."""
    is_global: bool
    gate: Mat; up: Mat; down: Mat; q: Mat; ag: Mat; k: Mat; v: Mat; o: Mat
    n_in: np.ndarray; n_pa: np.ndarray; n_ff: np.ndarray; n_pf: np.ndarray          # input, post attention, pre feed-forward, post feed-forward

    @property
    def mats(s): return (s.gate, s.up, s.down, s.q, s.ag, s.o)


def layer_from(g, l: int) -> Layer:
    from models.muse.ref.gguf import rope_pairs
    b = f"blk.{l}."
    inv = lambda n, heads: np.argsort(rope_pairs(g.shape(b + n)[0], heads))
    return Layer(l % 4 == 3, mat(g, b + "ffn_gate.weight"), mat(g, b + "ffn_up.weight"), mat(g, b + "ffn_down.weight"), mat(g, b + "attn_q.weight", inv("attn_q.weight", 32)), mat(g, b + "attn_gate.weight"),
                 mat(g, b + "attn_k.weight", inv("attn_k.weight", 2)), mat(g, b + "attn_v.weight"), mat(g, b + "attn_output.weight"),
                 *(g.vector(b + n + ".weight").astype(F32) for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")))


# ---- which rows and inputs a column's attention tiles hold ----
def attn_rows(s: Shape, j: int):
    """[(matrix, rows, first input | None)] of column j, tile 3, 4, 5 in order"""
    r = s.role(j)
    HD = 16 * s.ns
    if r is None: return []
    if r[0] == "q":
        _, g, c, h, e = r
        a = (g * s.nh + h) * HD
        return [("q", [a + d for d in s.q_dims(c, e)], None), ("ag", [a + d for d in s.o_dims(c, e)], None), ("o", None, a + s.o_dims(c, e)[0])]
    _, g, c = r
    return [(r[0], [g * HD + d for d in (s.k_dims(c) if r[0] == "k" else s.v_dims(c))], None)]


def tile(m: Mat, outs, in0: int, n: int) -> np.ndarray:
    """Words of the tile with outputs `outs` (array [.., O]) and inputs in0 .. in0 + n - 1; in0 may be an array broadcast over the leading axes. -> [.., words]"""
    outs = np.asarray(outs); in0 = np.asarray(in0)
    ii = in0[..., None] + np.arange(n)
    c = m.c[outs[..., None, :], ii[..., :, None]]                                          # [.., inputs, outputs]
    w = [qtile.pack_codes(c, m.bits)]
    nb = 2 if m.bits == 6 and n > 16 else 1
    blk = in0 // m.block
    for b in range(nb): w.append(m.step16()[outs, (blk + b)[..., None]].view(U16))
    if m.bits < 6: w.append(m.min16()[outs, (in0 // 32)[..., None]].view(U16))
    return np.concatenate(w, -1)


def tiles(s: Shape, L: Layer, j: int, hidden) -> List[np.ndarray]:
    """The tiles of column j in cell memory order, each [H, words]; hidden: cell rows (array)"""
    h0 = 32 * np.asarray(hidden)
    ch = np.arange(32 * j, 32 * j + 32)
    o = [tile(L.gate, np.broadcast_to(ch, (len(h0), 32)), h0, 32), tile(L.up, np.broadcast_to(ch, (len(h0), 32)), h0, 32),
         tile(L.down, h0[:, None] + np.arange(32), np.full(len(h0), 32 * j), 32)]
    for name, rows, i0 in attn_rows(s, j):
        m = getattr(L, name)
        if i0 is None: o.append(tile(m, np.broadcast_to(rows, (len(h0), len(rows))), h0, 32))
        else: o.append(tile(m, h0[:, None] + np.arange(32), np.full(len(h0), i0), 8))
    return o


def tile_bits(L: Layer, role: int) -> List[int]:
    b = [L.gate.bits, L.up.bits, L.down.bits]
    return b + ([L.q.bits, L.ag.bits, L.o.bits] if role == 1 else [L.k.bits] if role == 2 else [])


def fmt_of(layers: List[Layer], role: int, at: int = 0):
    """(format words [6 per layer] of csl/cell.csl, u16; words of the cell) for columns of this role; the layers start at word `at` (behind the head)"""
    f = np.zeros((len(layers), 6), U16)
    sz = [(1024, 32, 32)] * 3 + ([(256, 8, 32), (256, 8, 32), (256, 32, 8)] if role == 1 else [(512, 16, 32)] if role == 2 else [])
    for l, L in enumerate(layers):
        for i, (b, (n, o, ni)) in enumerate(zip(tile_bits(L, role), sz)):
            assert at % 2 == 0 and at // 2 < 2 ** 14
            f[l, i] = at // 2 | (b - 4) << 14
            at += sum(qtile.words(n, b, o, ni))
    return f.reshape(-1), at


def cell_words(s: Shape, layers: List[Layer], nw: int, cols=None) -> np.ndarray:
    """[H, columns, nw] u16"""
    cols = range(s.W) if cols is None else cols
    out = np.zeros((s.H, len(cols), nw), U16)
    for k, j in enumerate(cols):
        w = np.concatenate([t for L in layers for t in tiles(s, L, j, np.arange(s.H))], 1)
        assert w.shape[1] <= nw, (j, w.shape[1], nw)
        out[:, k, :w.shape[1]] = w
    return out


# ---- the same for all cells at once (the real matrices); tests/check_pack.py compares the two ----
@dataclass
class Cells:
    """One kind of tile in all the cells that have it: codes [H, columns, inputs, outputs], steps [H, columns, blocks, outputs] f16, mins [H, columns, outputs] f16 or None"""
    bits: int
    c: np.ndarray
    s: np.ndarray
    m: Optional[np.ndarray]

    def words(t) -> np.ndarray:
        """[H, columns, words] u16"""
        w = [qtile.pack_codes(t.c, t.bits), t.s.reshape(*t.s.shape[:2], -1).view(U16)]
        return np.concatenate(w + ([] if t.m is None else [t.m.view(U16)]), -1)


def a_cells(m: Mat, rows, H) -> Cells:
    """inputs = the hidden values of the row (32), outputs = rows [columns, outputs]"""
    W, O = np.asarray(rows).shape
    r = np.asarray(rows).reshape(-1)
    nb = 2 if m.bits == 6 else 1
    f = lambda a, k: a[r].reshape(W, O, H, k).transpose(2, 0, 3, 1)
    return Cells(m.bits, np.ascontiguousarray(f(m.c, 32)), np.ascontiguousarray(f(m.step16(), nb)), None if m.bits == 6 else np.ascontiguousarray(f(m.min16(), 1)[:, :, 0]))


def b_cells(m: Mat, first, n, H) -> Cells:
    """inputs first[column] .. + n (inside one block if n < 32), outputs = the hidden values of the row"""
    first = np.asarray(first)
    ii = first[:, None] + np.arange(n)
    nb = 2 if m.bits == 6 and n > 16 else 1
    c = m.c.reshape(H, 32, -1)
    c = c[:, :, ii.reshape(-1)] if n < 32 else c
    blk = (first // m.block)[:, None] + np.arange(nb)
    st = m.step16().reshape(H, 32, -1)[:, :, blk.reshape(-1)].reshape(H, 32, len(first), nb).transpose(0, 2, 3, 1)
    mn = None if m.bits == 6 else np.ascontiguousarray(m.min16().reshape(H, 32, -1)[:, :, first // 32].transpose(0, 2, 1))
    return Cells(m.bits, np.ascontiguousarray(c.reshape(H, 32, len(first), n).transpose(0, 2, 3, 1)), np.ascontiguousarray(st), mn)


def layer_cells(s: Shape, L: Layer):
    """{tile number of csl/cell.csl: (columns, Cells)}; tile 3 twice, as 3 (query columns) and "k", "v" """
    ch = np.arange(32 * s.W).reshape(s.W, 32)
    allc = np.arange(s.W)
    by = {r: [j for j in range(s.W) if (s.role(j) or (None,))[0] == r] for r in ("q", "k", "v")}
    get = lambda r, i: np.array([attn_rows(s, j)[i][1] for j in by[r]])
    o0 = np.array([attn_rows(s, j)[2][2] for j in by["q"]])
    return {0: (allc, a_cells(L.gate, ch, s.H)), 1: (allc, a_cells(L.up, ch, s.H)), 2: (allc, b_cells(L.down, 32 * allc, 32, s.H)),
            3: (by["q"], a_cells(L.q, get("q", 0), s.H)), 4: (by["q"], a_cells(L.ag, get("q", 1), s.H)), 5: (by["q"], b_cells(L.o, o0, 8, s.H)),
            "k": (by["k"], a_cells(L.k, get("k", 0), s.H)), "v": (by["v"], a_cells(L.v, get("v", 0), s.H))}


def put_layer(out: np.ndarray, s: Shape, layers_bits, l: int, L: Layer, at0: int = 0):
    """The words of layer l into out [H, W, nw] (an array or a memory map). layers_bits: what fmt_of needs of every layer (the Layers, or objects with .bits of the same matrices)"""
    f = {r: fmt_of(layers_bits, r, at0)[0].reshape(-1, 6)[l] for r in (0, 1, 2)}
    role = np.array([role_of(s, j) for j in range(s.W)])
    for i, (cols, t) in layer_cells(s, L).items():
        w = t.words()
        cols = np.asarray(cols)
        for r in (0, 1, 2):
            k = np.flatnonzero(role[cols] == r)
            if not len(k): continue
            at = int(f[r][3 if i in ("k", "v") else i] & 0x3FFF) << 1
            out[:, cols[k], at:at + w.shape[2]] = w[:, k]


def cell_words_fast(s: Shape, layers: List[Layer], nw: int, head: Optional[np.ndarray] = None) -> np.ndarray:
    """head: words of the vocabulary head (head_words), in front of the layers"""
    out = np.zeros((s.H, s.W, nw), U16)
    at = 0
    if head is not None: at = head.shape[2]; out[:, :, :at] = head
    for l, L in enumerate(layers): put_layer(out, s, layers, l, L, at)
    return out


# ---- the vocabulary head (last region): T tokens per column, 32 at a time, the first words of every cell ----
EH = 9                                  # its steps and mins are larger than those of the layers: the logits carry 2^EH


def head_mat(m: Mat, s: Shape, T: int) -> Mat:
    """The head's matrix with a scaling of its own (step16 and min16 use E) and zero rows up to W T"""
    n = s.W * T
    pad = lambda a: np.concatenate([a, np.zeros((n - len(a), *a.shape[1:]), a.dtype)])
    return Mat(m.bits, pad(m.c), pad(np.ldexp(m.S, EH - E)), None if m.M is None else pad(np.ldexp(m.M, EH - E)))


def head_words(s: Shape, m: Mat, T: int) -> np.ndarray:
    """[H, W, words] u16 of the padded matrix"""
    assert m.bits == 5
    o = []
    for k in range(0, T, 32):
        n = min(32, T - k)
        o.append(a_cells(m, np.arange(s.W)[:, None] * T + k + np.arange(n), s.H).words())
    return np.concatenate(o, -1)


def head_size(T: int) -> int: return sum(sum(qtile.words(32 * min(32, T - k), 5, min(32, T - k), 32)) for k in range(0, T, 32))


def head_columns(s: Shape, T: int, vocab: int) -> np.ndarray:
    """[first token, valid tokens] per column"""
    lo = np.arange(s.W) * T
    return np.stack([lo, np.clip(vocab - lo, 0, T)], 1).astype(U32)


def role_of(s: Shape, j: int) -> int:
    r = s.role(j)
    return 0 if r is None else 1 if r[0] == "q" else 2


# ---- constants of the other PEs ----
@dataclass
class Scales:
    """Powers of two: x' = f16(h (1 + w) 2^-XS); MLP activations times 2^CA; the attention output of the band times 2^CV."""
    XS: int = field(default_factory=lambda: 3 if qtile.SUM16 else 0)           # (f16 sums inside a tile: x' and the activations stay below about 1,000)
    CA: int = field(default_factory=lambda: 2 if qtile.SUM16 else 4)
    CV: int = 4


def stream_constants(s: Shape, layers: List[Layer], z: Scales) -> np.ndarray:
    """[H, blocks, pre 32 | post 32] f32"""
    out = []
    for L in layers:
        for pre, post, c in ((L.n_in, L.n_pa, z.CV), (L.n_ff, L.n_pf, z.CA)):
            p = np.ldexp(pre.astype(F64), -z.XS).astype(F32).reshape(s.H, 32)
            q = np.ldexp(post.astype(F64), -(E + c)).astype(F32).reshape(s.H, 32)
            out.append(np.concatenate([p, q], 1))
    return np.stack(out, 1)


def lane_constant(s: Shape, layer: int) -> np.ndarray:
    """[H, 2], behind the stream PEs' constants if there is a drafter: h goes there after the region's layer `layer` (csl/stream.csl)"""
    return np.broadcast_to(np.array([2 * layer + 1, 0], F32), (s.H, 2))


def norm_constants(layers: List[Layer], z: Scales) -> np.ndarray:
    """K0 per block: (2^-(E + c))^2"""
    return np.array([2.0 ** (-2 * (E + c)) for _ in layers for c in (z.CV, z.CA)], F32)


def mid_constants(layers: List[Layer], z: Scales) -> np.ndarray:
    """[Kg 2^GATE, Ku 2^-(GATE + SIG), Kg_attention 2^GATE] per layer"""
    k = [2.0 ** (z.XS - E + GATE), 2.0 ** (z.XS - E - GATE - SIG + z.CA), 2.0 ** (z.XS - E + GATE)]
    return np.tile(np.array(k, F32), len(layers))


def sigma_table() -> np.ndarray:
    """1,024 u32 words [t0 f16 (low half) | t1 f16 (high half)]: 2^SIG sigma(g) ~ t0 + (q & 63) t1 for q = g 2^GATE as i16, bin (q >> 6) + 512."""
    g = (np.arange(1025) - 512) * 64 / 2.0 ** GATE
    f = 2.0 ** SIG / (1.0 + np.exp(-g))
    t0 = f[:-1].astype(F16)
    t1 = ((f[1:] - f[:-1]) / 64.0).astype(F16)
    t0[0] = t1[0] = 0                                # the saturated bin: every gate below -16
    return t0.view(np.uint16).astype(U32) | (t1.view(np.uint16).astype(U32) << 16)


# ---- the embedding strip: NE columns with NT tokens each; a PE holds the 32 hidden values of its row of every token ----
def embedding_words(m: Mat, s: Shape, NE: int, NT: int, eps: float = 1e-5, rows=slice(None)) -> np.ndarray:
    """[H, NE, NT * 10] u16 (csl/emb.csl). m: the table [tokens, hidden], 4 bits; its rows are divided by their RMS (the norm without weights behind the official embedding)."""
    assert m.bits == 4
    V, D = m.c.shape
    n = NE * NT
    assert V <= n and D == 32 * s.H
    sq = np.zeros(V)
    for a in range(0, V, 8192):                                        # the RMS of the rows, from the exact values
        w = np.repeat(m.S[a:a + 8192].astype(F64), 32, 1) * m.c[a:a + 8192] - np.repeat(m.M[a:a + 8192].astype(F64), 32, 1)
        sq[a:a + 8192] = (w * w).mean(1)
    r = 1.0 / np.sqrt(sq + eps)
    step = np.zeros((n, s.H), F16); mn = np.zeros((n, s.H), F16); code = np.zeros((n, s.H, 8), U16)
    step[:V] = np.ldexp(m.S.astype(F64) * r[:, None], 8 - 12).astype(F16)
    mn[:V] = (-m.M.astype(F64) * r[:, None]).astype(F16)
    code[:V] = qtile.pack_codes(m.c.reshape(V, s.H, 1, 32), 4)
    out = np.concatenate([code, step[..., None].view(U16), mn[..., None].view(U16)], -1)            # [tokens, H, 10]
    return out.reshape(NE, NT, s.H, 10).transpose(2, 0, 1, 3).reshape(s.H, NE, NT * 10)[rows]


def embed(words: np.ndarray, NT: int, token: int) -> np.ndarray:
    """The twin of csl/emb.csl: hidden vector [H, 32] f32 of a token"""
    c, d = divmod(token, NT)
    w = words[:, c, 10 * d:10 * d + 10]
    k = np.stack([(w[:, :8] << np.uint16(4 * k)) & np.uint16(0xF000) for k in range(4)], 1).reshape(-1, 32)
    sm = w[:, 8:].copy().view(F16).astype(F32)
    return k.astype(np.int16).astype(F32) * (sm[:, 0] * F32(2.0 ** -8))[:, None] + sm[:, 1][:, None]
