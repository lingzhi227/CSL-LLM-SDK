"""Weights and constants of a region's blocks in the formats of csl/*.csl (docs/design.md sections 3 - 5). numpy.

`MoeLayer`, `AttnLayer`, `Embedding` and `Head` hold a block in the checkpoint's own terms (the experts' matrices as int8 codes with one scale per
channel and a power of two per channel and cell: int8cb, docs/design.md section 3). Any number of rows H (5 hidden values each) and columns W (4 channels each) works, so tests use corners of the real tensors. The functions
below take a region's list of blocks in order.
"""
from dataclasses import dataclass

import numpy as np

from models.deepseek_v2_lite.config import DSV2LITE as CFG
from models.deepseek_v2_lite.gen.shape import A_CODES, A_OUT, A_SLICE, B_CODES, B_IN, B_SLICE, D, GU, NH, PROD, QU

X, C = 5, 4                                          # hidden values per stream PE, channels per mid PE
EXPERTS, TOP_K, SHARED = CFG.experts, CFG.top_k, CFG.shared
KA, NSL = CFG.active, CFG.slices                     # slices that take part; slices of a layer: 0, 1 shared, 2 + e expert e
assert (A_CODES, B_CODES, A_SLICE, B_SLICE) == (X * C, X * C // 2, X * C + C, X * C // 2 + C // 2)
ATTN_WORDS = X * A_OUT + B_IN * X
F32, F16 = np.float32, np.float16

# The input of a matrix product is f16(h * scale * 2^-PRE) and the factor applied to its sums is r * 2^PRE. The largest |h * scale| seen is 1,720 (five
# transcripts, every layer: a factor 38 below the end of f16), so no shift is needed. GPT-OSS needed 6; here 6 would make most inputs of layer 0's MLP
# (median 0.002) subnormal.
PRE = 0
CODE = 8                                             # a decoded weight is code * 2^8
GATE = 11                                            # the mid PE keeps gates as g 2^11: its table has 2,048 steps per unit
SIG = 15                                             # and sigma(g) 2^15 in f16


def two(k) -> np.float32:
    return F32(2.0) ** F32(k)


def f16_exponent(w) -> int:
    """k such that the largest value of w 2^k is just below 2^16 (65,504 at most after the rounding to f16)."""
    m = float(np.abs(w).max())
    k = 15 - int(np.floor(np.log2(m))) if m > 0 else 0
    return k - (m * 2.0 ** k >= 65520)


def to_f16(w, k) -> np.ndarray:
    return np.ldexp(w, k).astype(F16)


# ----------------------------------------------------------------------------
# MLP blocks: mixture of experts, or the dense MLP of layer 0
# ----------------------------------------------------------------------------

EXP_SPAN = 15                                        # k = 0 .. 15: 4 bits of a byte


def int8cb(w):
    """(codes int8 [channels, hidden], scale f32 [channels], k u8 [channels, hidden / 5]) of w [channels, hidden] f32, hidden a multiple of 5:
    w ~ code s 2^-k with int8c's scale s = largest magnitude of the channel / 127 and, per channel and block of 5 hidden dims (one cell's), the
    largest k <= 15 that keeps the block's codes within 127. k = 0 gives int8c's codes. ref/formats.int8cb is the same in torch."""
    ch, hid = w.shape
    s = (np.abs(w).max(1) / F32(127.0)).astype(F32)
    y = (w / np.maximum(s, F32(1e-30))[:, None]).astype(F32).reshape(ch, hid // X, X)
    m = np.abs(y).max(-1)
    k = sum((np.rint(m * two(j)) <= 127).astype(np.int32) for j in range(1, EXP_SPAN + 1))
    q = np.rint(y * np.ldexp(F32(1), k)[..., None])                                 # an exact scaling
    assert np.abs(q).max() <= 127
    return q.reshape(ch, hid).astype(np.int8), s, k.astype(np.uint8)


def factor_byte(k) -> np.ndarray:
    """High byte of the f16 bits of 2^-k (k = 0 .. 15, 2^-15 is subnormal); the low byte is zero. A cell decodes it as a code's byte (byte << 8)."""
    b = np.ldexp(np.ones(np.shape(k), F32), -np.asarray(k, np.int32)).astype(F16).view(np.uint16)
    assert not (b & 0xFF).any()
    return (b >> 8).astype(np.uint16)


@dataclass
class MoeLayer:
    dense: bool                 # layer 0: 8 slices, no router
    norm: np.ndarray            # [hidden] f32, post_attention_layernorm (over d, if load_moe got one)
    router: np.ndarray          # [64, hidden] f32 (zeros: dense; times d)
    gate: np.ndarray            # [slices, channels, hidden] int8
    up: np.ndarray
    down: np.ndarray            # [slices, channels, hidden]: the transpose of the checkpoint's matrix
    gate_s: np.ndarray          # [slices, channels] f32
    up_s: np.ndarray
    down_s: np.ndarray
    gate_e: np.ndarray          # [slices, channels, hidden / 5] u8: k of the factor 2^-k of a channel's 5 hidden dims in a cell
    up_e: np.ndarray
    down_e: np.ndarray

    def factor(self, which, s) -> np.ndarray:
        """2^-k [channels, H, 1] f32 of a slice (which: gate, up, down)."""
        return np.ldexp(np.ones(1, F32), -getattr(self, which + "_e")[s].astype(np.int32))[..., None]

    @property
    def H(self): return self.norm.size // X           # stream PEs
    @property
    def W(self): return self.gate.shape[1] // C       # mid PEs
    @property
    def nsl(self): return self.gate.shape[0]

    @property
    def router_k(self): return f16_exponent(self.router)

    @property
    def weight(self):
        """What the slices' output is multiplied by besides the router's weight. The dense layer's slices 2 .. 7 go through the router with p = 1/64."""
        w = np.ones(self.nsl, F32)
        if self.dense:
            w[SHARED:] = EXPERTS
        return w

    @property
    def down_k(self) -> int:
        """The activations go out as a s_down 2^down_k, at most |a|."""
        return -int(np.ceil(np.log2(float(self.down_s.max()))))

    @property
    def cb(self) -> np.float32:                       # the stream PE's factor
        return two(-CODE - self.down_k)


def mlp_names(layer):
    """Names (prefix, rows) of the checkpoint matrices behind a layer's slices, in slice order. rows: the slice's channels of that matrix."""
    n, p = CFG.intermediate, f"model.layers.{layer}.mlp."
    if layer < CFG.first_moe:
        return [(p, slice(i * n, (i + 1) * n)) for i in range(KA)]
    return [(p + "shared_experts.", slice(i * n, (i + 1) * n)) for i in range(SHARED)] + [(f"{p}experts.{e}.", slice(0, n)) for e in range(EXPERTS)]


def pad_to(a, shape):
    if a.shape == tuple(shape):
        return a
    return np.pad(a, [(0, n - m) for n, m in zip(shape, a.shape)])


def load_moe(ck, layer, W=352, H=410, d=None) -> MoeLayer:
    """A layer, or its corner: the first 4 W channels of every slice and the first 5 H hidden dims (from ref/checkpoint.Checkpoint).
    d [hidden] (optional): finer steps for hidden dims with large activations: gate and up are coded as w d, and the stream PEs send x / d."""
    hid, inter = X * H, C * W
    d8 = np.ones(hid, F32) if d is None else pad_to(np.asarray(d, F32)[:hid], (hid,))
    names = mlp_names(layer)
    m = {k: np.empty((len(names), inter, hid), np.int8) for k in ("gate", "up", "down")}
    m.update({k + "_s": np.empty((len(names), inter), F32) for k in ("gate", "up", "down")})
    m.update({k + "_e": np.empty((len(names), inter, H), np.uint8) for k in ("gate", "up", "down")})
    for i, (p, rows) in enumerate(names):
        rows = slice(rows.start, rows.start + min(inter, CFG.intermediate))
        for k in ("gate", "up", "down"):
            name = p + f"{k}_proj.weight"
            w = ck.f32(name, slice(0, hid), rows).T if k == "down" else ck.f32(name, rows, slice(0, hid))
            w = pad_to(w, (inter, hid))
            m[k][i], m[k + "_s"][i], m[k + "_e"][i] = int8cb(w if k == "down" else w * d8)
    q = f"model.layers.{layer}."
    dense = layer < CFG.first_moe
    router = np.zeros((EXPERTS, hid), F32) if dense else pad_to(ck.f32(q + "mlp.gate.weight", slice(None), slice(0, hid)), (EXPERTS, hid))
    norm = pad_to(ck.f32(q + "post_attention_layernorm.weight", slice(0, hid)), (hid,))
    return MoeLayer(dense=dense, norm=norm / np.where(d8 > 0, d8, 1), router=router * d8, **m)


def moe_cell_words(L: MoeLayer) -> np.ndarray:
    """[H, W, 36 slices] u16: the A slices, then the B slices. A slice: its codes, then its factors' bytes (factor_byte) in the same two halves:
    A word 20 + q: gate[q] | up[q]; B word 10 + p: channel 2 p | channel 2 p + 1."""
    H, W, n = L.H, L.W, L.nsl
    out = np.empty((H, W, n * (A_SLICE + B_SLICE)), np.uint16)
    byte = lambda a: a.view(np.uint8).astype(np.uint16)
    for s in range(n):
        g, u = (byte(a[s]).reshape(W, C, H, X).transpose(2, 0, 3, 1) for a in (L.gate, L.up))          # [H, W, c, q]
        fg, fu = (factor_byte(a[s]).reshape(W, C, H).transpose(2, 0, 1) for a in (L.gate_e, L.up_e))    # [H, W, q]
        at = A_SLICE * s
        out[:, :, at:at + A_CODES] = ((g << 8) | u).reshape(H, W, A_CODES)
        out[:, :, at + A_CODES:at + A_SLICE] = (fg << 8) | fu
        d = byte(L.down[s]).reshape(W, C // 2, 2, H, X).transpose(3, 0, 1, 4, 2)                         # [H, W, p, o, n]
        fd = factor_byte(L.down_e[s]).reshape(W, C // 2, 2, H).transpose(3, 0, 1, 2)                     # [H, W, p, n]
        at = n * A_SLICE + B_SLICE * s
        out[:, :, at:at + B_CODES] = ((d[..., 0] << 8) | d[..., 1]).reshape(H, W, B_CODES)
        out[:, :, at + B_CODES:at + B_SLICE] = (fd[..., 0] << 8) | fd[..., 1]
    return out


def mid_table(L: MoeLayer) -> np.ndarray:
    """[W, slices, 8] f32 of the mid PEs: per slice [gate factor 4 | up factor 4].
    gate: sums r G = g 2^GATE;  up: sums r p U = u p s_down 2^(down_k - GATE - SIG)."""
    G = np.ldexp(L.gate_s.astype(np.float64), PRE - CODE + GATE)
    U = np.ldexp(L.up_s.astype(np.float64) * L.down_s * L.weight[:, None], PRE - CODE + L.down_k - GATE - SIG)
    f = lambda a: a.reshape(L.nsl, L.W, C).transpose(1, 0, 2)
    return np.concatenate([f(G), f(U)], 2).astype(F32)


def sigma_table() -> np.ndarray:
    """1,024 u32 words [t0 f16 (low half) | t1 f16 (high half)]: 2^SIG sigma(g) ~ t0 + (q & 63) t1 for q = g 2^GATE as i16, bin (q >> 6) + 512."""
    g = (np.arange(1025) - 512) * 64 / 2.0 ** GATE
    f = 2.0 ** SIG / (1.0 + np.exp(-g))
    t0 = f[:-1].astype(F16)
    t1 = ((f[1:] - f[:-1]) / 64.0).astype(F16)
    t0[0] = t1[0] = 0                                # the saturated bin: every gate below -16
    return t0.view(np.uint16).astype(np.uint32) | (t1.view(np.uint16).astype(np.uint32) << 16)


# ----------------------------------------------------------------------------
# Attention: MLA with the projections folded into the cells' tiles (docs/design.md section 5)
# ----------------------------------------------------------------------------

@dataclass
class AttnLayer:
    norm: np.ndarray            # [hidden] f32, input_layernorm
    q: np.ndarray               # [16, 128 + 64, hidden]: per head without, with rotary embedding
    kva: np.ndarray             # [latent + rotary, hidden]
    c_norm: np.ndarray          # [latent], gamma of the latent's RMSNorm
    kb: np.ndarray              # [16, 128, latent]: latent -> key of a head
    vb: np.ndarray              # [16, 128, latent]: latent -> value
    o: np.ndarray               # [hidden, 16, 128]
    rope: int                   # rotary dims (64)

    @property
    def H(self): return self.norm.size // X
    @property
    def lat(self): return self.c_norm.size

    def fused(self) -> dict:
        """{name: (f16 values w 2^k, k)}: q [16, latent, hidden] (gamma W_kb^T W_q), p [16, rotary, hidden], c [latent, hidden], k [rotary, hidden],
        M [16, latent, hidden] (the transpose of W_o W_vb gamma). Products in f64, rounded to f32 and then to f16."""
        if not hasattr(self, "_fused"):
            f8 = np.float64
            gam = self.c_norm.astype(f8)
            q = np.matmul((self.kb.astype(f8) * gam).transpose(0, 2, 1), self.q[:, :CFG.nope_dim].astype(f8)).astype(F32)
            M = np.matmul((self.vb.astype(f8) * gam).transpose(0, 2, 1), self.o.astype(f8).transpose(1, 2, 0)).astype(F32)
            w = dict(q=q, p=self.q[:, CFG.nope_dim:CFG.nope_dim + self.rope], c=self.kva[:self.lat], k=self.kva[self.lat:], M=M)
            self._fused = {n: (to_f16(v, f16_exponent(v)), f16_exponent(v)) for n, v in w.items()}
        return self._fused

    def k(self, name) -> int:
        """Exponent of a fused matrix: a sum of the A phase times r 2^(PRE - k) is the value."""
        return self.fused()[name][1]

    @property
    def cb(self) -> np.float32:
        return two(-self.k("M"))


def load_attn(ck, layer, H=410, shape=PROD) -> AttnLayer:
    """A layer, or the corner with 5 H hidden dims, 14 nl latent and 14 nr rotary dims."""
    hid = X * H
    lat, rope = min(CFG.latent, D * shape.nl), min(CFG.rope_dim, D * shape.nr)
    p = f"model.layers.{layer}."
    a = p + "self_attn."
    q = pad_to(ck.f32(a + "q_proj.weight", slice(None), slice(0, hid)), (NH * (CFG.nope_dim + CFG.rope_dim), hid)).reshape(NH, -1, hid)
    ca = ck.f32(a + "kv_a_proj_with_mqa.weight", slice(None), slice(0, hid))
    b = ck.f32(a + "kv_b_proj.weight", slice(None), slice(0, lat)).reshape(NH, CFG.nope_dim + CFG.v_dim, lat)
    o = ck.f32(a + "o_proj.weight", slice(0, hid))
    return AttnLayer(norm=pad_to(ck.f32(p + "input_layernorm.weight", slice(0, hid)), (hid,)), q=q,
                     kva=pad_to(np.concatenate([ca[:lat], ca[CFG.latent:CFG.latent + rope]]), (lat + rope, hid)),
                     c_norm=ck.f32(a + "kv_a_layernorm.weight", slice(0, lat)), kb=b[:, :CFG.nope_dim], vb=b[:, CFG.nope_dim:],
                     o=pad_to(o, (hid, o.shape[1])).reshape(hid, NH, CFG.v_dim), rope=rope)


def pick(a, idx, axis):
    """np.take with zeros where the index is -1 or beyond the end."""
    idx = np.asarray(idx)
    bad = (idx < 0) | (idx >= a.shape[axis])
    out = np.take(a, np.where(bad, 0, idx), axis)
    out[(slice(None),) * axis + (bad,)] = 0
    return out


def attn_roles(L: AttnLayer, W, shape) -> list:
    """Per mid PE j: the A outputs (matrix name, [(head, dim) or row] per sum) as (A [32, hidden] f16, B [32, hidden] f16) of its cells."""
    f = {n: v for n, (v, _) in L.fused().items()}
    hid = L.norm.size
    out = []
    for j in range(W):
        g, u = divmod(j, GU)
        kind = shape.kind(g)
        A, B = np.zeros((A_OUT, hid), F16), np.zeros((B_IN, hid), F16)
        if kind == "lat" and u < QU:
            dims = [D * g + 2 * u, D * g + 2 * u + 1]
            A[:] = pick(f["q"], dims, 1).transpose(1, 0, 2).reshape(A_OUT, hid)                        # [dim 2][head 16]
            B[:] = pick(f["M"], dims, 1).transpose(1, 0, 2).reshape(B_IN, hid)
        elif kind == "lat":
            A[:D] = pick(f["c"], shape.lat_dims(g, L.lat), 0)
        elif kind == "rot" and u < QU:
            i = 2 * shape.pair(g, u)
            A[:] = pick(f["p"], [i, i + 1], 1).transpose(1, 0, 2).reshape(A_OUT, hid)
        elif kind == "rot":
            A[:D] = pick(f["k"], shape.rot_dims(g - shape.nl, L.rope), 0)
        out.append((A, B))
    return out


def attn_cell_words(L: AttnLayer, W, shape) -> np.ndarray:
    """[H, W, 320] u16: A tile [input 5][output 32], B tile [input 32][output 5]."""
    H = L.H
    out = np.empty((H, W, ATTN_WORDS), np.uint16)
    n = X * A_OUT
    for j, (A, B) in enumerate(attn_roles(L, W, shape)):
        out[:, j, :n] = A.view(np.uint16).reshape(A_OUT, H, X).transpose(1, 2, 0).reshape(H, n)
        out[:, j, n:] = B.view(np.uint16).reshape(B_IN, H, X).transpose(1, 0, 2).reshape(H, n)
    return out


def band_consts(attn, W, shape, inv_freq) -> np.ndarray:
    """[W, 8 + NL] f32 of the band PEs (csl/band.csl): inverse frequencies, then per attention layer the factor of the sums (besides r).
    Queries carry the scale of the scores and log2 e, so that a score is the log2 of a weight."""
    out = np.zeros((W, 8 + len(attn)), F32)
    ys = CFG.score_scale * np.log2(np.e)
    inv = np.concatenate([np.asarray(inv_freq, F32), np.zeros(D, F32)])           # (pairs beyond the 32 do not exist)
    for j in range(W):
        g, u = divmod(j, GU)
        kind = shape.kind(g)
        if kind == "rot":
            out[j, :1 if u < QU else 7] = inv[shape.pair(g, u)] if u < QU else inv[7 * (g - shape.nl):][:7]
        if kind in ("lat", "rot"):
            n = ("q" if u < QU else "c") if kind == "lat" else ("p" if u < QU else "k")
            out[j, 8:] = [two(PRE - L.k(n)) * F32(ys if u < QU else 1) for L in attn]
    return out


# ----------------------------------------------------------------------------
# Embedding and vocabulary head
# ----------------------------------------------------------------------------

@dataclass
class Embedding:
    w: np.ndarray               # [vocab, hidden] BF16 bits (u16), hidden as in the checkpoint
    k: int                      # f16 2^k
    H: int


@dataclass
class Head:
    norm: np.ndarray            # [hidden] f32, the final norm
    w: np.ndarray               # [vocab, hidden] BF16 bits
    k: int
    H: int


def vocab_f16(L, rows) -> np.ndarray:
    """f16(w 2^k) [rows, 5 H] of some tokens."""
    from models.deepseek_v2_lite.ref.checkpoint import bf16_to_f32
    v = to_f16(bf16_to_f32(L.w[rows]), L.k)
    return pad_to(v, (v.shape[0], X * L.H))


def load_vocab(ck, kind, V=CFG.vocab, H=410):
    """kind 'e' or 'h'; the first V tokens."""
    from models.deepseek_v2_lite.ref.checkpoint import bf16_to_f32
    hid = X * H
    w = ck.tensor("model.embed_tokens.weight" if kind == "e" else "lm_head.weight")[:V, :hid]
    k = min(f16_exponent(bf16_to_f32(w[i:i + 8192])) for i in range(0, V, 8192))
    return Embedding(w, k, H) if kind == "e" else Head(pad_to(ck.f32("model.norm.weight", slice(0, hid)), (hid,)), w, k, H)


def vocab_cell_words(L, W, VC) -> np.ndarray:
    """[H, W, 5 VC] u16: embedding [token][5] or head [input 5][token]; column j holds tokens j VC .. ."""
    H, V = L.H, L.w.shape[0]
    out = np.zeros((H, W, VC, X), np.uint16)
    for j in range(W):
        n = min(VC, V - j * VC)
        if n > 0:
            out[:, j, :n] = vocab_f16(L, slice(j * VC, j * VC + n)).view(np.uint16).reshape(n, H, X).transpose(1, 0, 2)
    return (out if isinstance(L, Embedding) else out.transpose(0, 1, 3, 2)).reshape(H, W, X * VC)


def column_tokens(V, W, VC) -> np.ndarray:
    """[W, 2] u32 ctl of the mid PEs: first token id, number of valid tokens."""
    lo = np.arange(W) * VC
    return np.stack([lo, np.clip(V - lo, 0, VC)], 1).astype(np.uint32)


# ----------------------------------------------------------------------------
# A region's blocks
# ----------------------------------------------------------------------------

def region_cells(blocks, W, H, VC=0, shape=PROD) -> np.ndarray:
    """[H, W, words] u16 of the cells: MLP layers, attention layers, embedding, head (csl/cell.csl); an even number of words."""
    words = {MoeLayer: lambda b: b.nsl * (A_SLICE + B_SLICE), AttnLayer: lambda b: ATTN_WORDS, Embedding: lambda b: X * VC, Head: lambda b: X * VC}
    n = sum(words[type(b)](b) for b in blocks)
    out = np.zeros((H, W, n + n % 2), np.uint16)
    at = 0
    for kind in (MoeLayer, AttnLayer, Embedding, Head):
        for b in blocks:
            if type(b) is kind:
                v = moe_cell_words(b) if kind is MoeLayer else attn_cell_words(b, W, shape) if kind is AttnLayer else vocab_cell_words(b, W, VC)
                out[:, :, at:at + v.shape[2]] = v
                at += v.shape[2]
    return out


def stream_consts(blocks) -> tuple:
    """(c32 [H, 6 NB] f32, w [H, 320 LM] u16) of the stream PEs: per block [scale 5 | cb]; per MLP layer the router's columns [input 5][output 64]."""
    H = blocks[0].H
    per, w = [], []
    for L in blocks:
        s = np.zeros(X * H, F32) if isinstance(L, Embedding) else np.ldexp(L.norm, -PRE)
        cb = two(-L.k) if isinstance(L, Embedding) else F32(0) if isinstance(L, Head) else L.cb
        per += [s.reshape(H, X), np.full((H, 1), cb, F32)]
        if isinstance(L, MoeLayer):
            w.append(to_f16(L.router, L.router_k).view(np.uint16).reshape(EXPERTS, H, X).transpose(1, 2, 0).reshape(H, X * EXPERTS))
    return np.concatenate(per, 1).astype(F32), np.concatenate(w, 1) if w else np.zeros((H, 2), np.uint16)


def mid_consts(blocks, W) -> np.ndarray:
    """[W, LM 66 8] f32: the MLP layers' factors (the dense layer uses the first 8 slices)."""
    t = [pad_to(mid_table(L), (W, NSL, 2 * C)).reshape(W, -1) for L in blocks if isinstance(L, MoeLayer)]
    return np.concatenate(t, 1) if t else np.zeros((W, 1), F32)


def router_consts(blocks) -> np.ndarray:
    """Per MLP layer [kz, bias]: logit = (R x) r kz; bias is added to all 64 keys of the choice (the dense layer's are all zero without it)."""
    return np.array([[two(PRE - L.router_k), F32(L.dense)] for L in blocks if isinstance(L, MoeLayer)], F32).reshape(-1)
