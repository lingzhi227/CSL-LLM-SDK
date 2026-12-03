"""Weights and constants of a region's blocks in the formats of csl/*.csl. numpy.

`MoeLayer` and `AttnLayer` hold a block in the checkpoint's own terms (E2M1 codes and E8M0 exponents, or f32 values of the
BF16 weights). Any hidden and intermediate size that is a multiple of 32 and any number of KV groups work, so tests can use
a corner of the real tensors. The functions below take a region's list of blocks in order.
"""
from dataclasses import dataclass

import numpy as np

X, E, K = 8, 32, 4
S = np.float32(32768.0 / 7.0)                        # fixed-point steps per unit of gate / up (csl/mid.csl)
# The A-phase input is f16(h * scale * 2^-PRE) and the factor applied to its sums is r * 2^PRE. Without it the input overflows
# f16: the first token of every text carries an activation of 1.5e5 from layer 7 to 17 (channel 172), and the final
# norm's input reaches 1.8e5 (experiments/E1-numerics/ranges.py). 2^-6 leaves a factor 23 above the largest value seen.
PRE = 6
ROUTER_K = 18                                        # router weights are held as f16(w * 2^18): exact (experiments/E2)


@dataclass
class MoeLayer:
    norm: np.ndarray            # [hidden] f32, post_attention_layernorm
    router: np.ndarray          # [32, hidden] f32 (BF16 values)
    router_b: np.ndarray        # [32]
    gu: np.ndarray              # [32, 2 inter, hidden] u8 codes, rows interleaved gate, up
    gu_s: np.ndarray            # [32, 2 inter, hidden / 32] u8 exponents
    gu_b: np.ndarray            # [32, 2 inter] f32
    down: np.ndarray            # [32, hidden, inter] u8 codes
    down_s: np.ndarray          # [32, hidden, inter / 32]
    down_b: np.ndarray          # [32, hidden] f32

    @property
    def H(self): return self.norm.size // X           # stream PEs
    @property
    def W(self): return self.down.shape[2] // X       # mid PEs

    # base exponents: gate/up keeps k = s - s0 in 4 bits, down a 5-bit f16 exponent field s - s0 + 15
    @property
    def gu_s0(self): return int(self.gu_s.min())
    @property
    def down_s0(self): return int(self.down_s.min()) + 2


def load_moe(ck, layer, W=360, H=360) -> "MoeLayer":
    """A layer (or its first 8 H hidden x 8 W intermediate corner) from ref/checkpoint.Checkpoint."""
    from models.gptoss20b.ref.checkpoint import bf16_to_f32, unpack_codes
    hid, inter = 8 * H, 8 * W
    q = f"model.layers.{layer}."
    f = lambda name: bf16_to_f32(ck.tensor(q + name))
    d = dict(norm=f("post_attention_layernorm.weight")[:hid], router=f("mlp.router.weight")[:, :hid],
             router_b=f("mlp.router.bias"))
    for which, key, rows, cols in (("gate_up_proj", "gu", 2 * inter, hid), ("down_proj", "down", hid, inter)):
        name = q + f"mlp.experts.{which}"
        codes = np.empty((E, rows, cols), np.uint8)
        for e in range(E):
            codes[e] = unpack_codes(ck.tensor(name + "_blocks")[e, :rows, :cols // 32]).reshape(rows, cols)
        d[key] = codes
        d[key + "_s"] = np.array(ck.tensor(name + "_scales")[:, :rows, :cols // 32])
        d[key + "_b"] = bf16_to_f32(ck.tensor(name + "_bias"))[:, :rows]
    return MoeLayer(**d)


def gu_rows(W):
    """Checkpoint row of (mid PE j, output r): r 0..7 gate, 8..15 up of channel 8 j + (r & 7)."""
    ch = 8 * np.arange(W)[:, None] + np.arange(16)[None] % 8
    return 2 * ch + (np.arange(16)[None] >= 8)


def cell_words(L: MoeLayer) -> np.ndarray:
    """[H, W, 1760] u16: the cells' words of one MoE layer."""
    H, W = L.H, L.W
    out = np.zeros((H, W, E * (36 + 19)), np.uint16)
    rows = gu_rows(W)
    s0, d0 = L.gu_s0, L.down_s0
    assert int(L.gu_s.max()) - s0 <= 15 and int(L.down_s.max()) - d0 + 15 <= 30
    for e in range(E):
        # A codes: word 4c + q, nibble k from the top: input c, output r = 4k + q
        c = L.gu[e][rows].astype(np.uint16)                                        # [W, 16, 8H]
        c = c.reshape(W, 4, 4, H, 8).transpose(3, 0, 4, 2, 1)                      # [H, W, c, q, k]
        wd = (c[..., 0] << 12) | (c[..., 1] << 8) | (c[..., 2] << 4) | c[..., 3]
        out[:, :, 36 * e:36 * e + 32] = wd.reshape(H, W, 32)
        # A exponents: word q, nibble n: output 4n + q; the cell's inputs lie in block i // 4
        k = (L.gu_s[e][rows].astype(np.int32) - s0).astype(np.uint16)              # [W, 16, blocks]
        k = k[:, :, np.arange(H) // 4].reshape(W, 4, 4, H).transpose(3, 0, 2, 1)   # [H, W, q, n]
        out[:, :, 36 * e + 32:36 * e + 36] = (k[..., 0] << 12) | (k[..., 1] << 8) | (k[..., 2] << 4) | k[..., 3]
        # B codes: word 8c' + r, nibble k: input c = 2k + c', output r
        c = L.down[e].astype(np.uint16).reshape(H, 8, W, 4, 2).transpose(0, 2, 4, 1, 3)   # [H, W, c', r, k]
        wd = (c[..., 0] << 12) | (c[..., 1] << 8) | (c[..., 2] << 4) | c[..., 3]
        at = E * 36 + 19 * e
        out[:, :, at:at + 16] = wd.reshape(H, W, 16)
        # B exponents: word q, field n: output 3n + q (the ninth is padding)
        f = (L.down_s[e].astype(np.int32) - d0 + 15).astype(np.uint16)             # [8H, blocks]
        f = f[:, np.arange(W) // 4].reshape(H, 8, W).transpose(0, 2, 1)            # [H, W, r]
        f = np.concatenate([f, np.ones_like(f[..., :1])], axis=-1).reshape(H, W, 3, 3)
        out[:, :, at + 16:at + 19] = (f[:, :, 0] << 10) | (f[:, :, 1] << 5) | f[:, :, 2]
    return out


# ----------------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------------

GW, NH, SLICES = 45, 8, 4                            # gen/pool.py: columns of a KV group, query heads per group, slices of a head


def dims(c):
    """Dims of slice c of a 64-dim head, in the order of a PE's 16 values: rotary pairs (i, 8 + i) on one PE."""
    return np.r_[8 * c:8 * c + 8, 32 + 8 * c:40 + 8 * c]


def f16_exponent(w) -> int:
    """k such that w 2^k fits f16 with the largest value just below 2^16 (exact for this checkpoint: experiments/E2)."""
    return 15 - int(np.floor(np.log2(float(np.abs(w).max()))))


def to_f16(w, k) -> np.ndarray:
    x = np.ldexp(w, k).astype(np.float16)
    assert np.array_equal(np.ldexp(x.astype(np.float32), -k), w), "a weight is not exact in f16 2^k"
    return x


@dataclass
class AttnLayer:
    full: bool
    norm: np.ndarray            # [hidden] f32, input_layernorm
    q: np.ndarray               # [groups 512, hidden]
    k: np.ndarray               # [groups 64, hidden]
    v: np.ndarray               # [groups 64, hidden]
    o: np.ndarray               # [hidden, groups 512]
    q_b: np.ndarray
    k_b: np.ndarray
    v_b: np.ndarray
    o_b: np.ndarray
    sinks: np.ndarray           # [groups 8]

    @property
    def groups(self): return self.sinks.size // NH

    def roles(self, W):
        """Per mid PE j: (kind, rows): kind 0 q, 1 k, 2 v, 3 none; rows: its 16 outputs in that projection."""
        out = []
        for j in range(W):
            g, u = divmod(j, GW)
            if g >= self.groups or u >= 10 * SLICES:
                out.append((3, None))
                continue
            c, i = divmod(u, 10)
            out.append((0, 64 * (NH * g + i) + dims(c)) if i < 8 else (i - 7, 64 * g + dims(c)))
        return out


def load_attn(ck, layer, W=360, H=360) -> AttnLayer:
    from models.gptoss20b.ref.checkpoint import bf16_to_f32
    G, hid = W // GW, 8 * H
    p = f"model.layers.{layer}."
    f = lambda name: bf16_to_f32(ck.tensor(p + name))
    a = "self_attn."
    return AttnLayer(full=layer % 2 == 1, norm=f("input_layernorm.weight")[:hid], q=f(a + "q_proj.weight")[:512 * G, :hid],
                     k=f(a + "k_proj.weight")[:64 * G, :hid], v=f(a + "v_proj.weight")[:64 * G, :hid],
                     o=f(a + "o_proj.weight")[:hid, :512 * G], q_b=f(a + "q_proj.bias")[:512 * G], k_b=f(a + "k_proj.bias")[:64 * G],
                     v_b=f(a + "v_proj.bias")[:64 * G], o_b=f(a + "o_proj.bias")[:hid], sinks=f(a + "sinks")[:NH * G])


def attn_cell_words(L: AttnLayer, W) -> np.ndarray:
    """[H, W, 256] u16: A tile [input 8][output 16], B tile [input 16][output 8]."""
    H = L.norm.size // 8
    out = np.zeros((H, W, 256), np.uint16)
    w = [to_f16(x, f16_exponent(x)) for x in (L.q, L.k, L.v)]
    o = to_f16(L.o, f16_exponent(L.o))
    for j, (kind, rows) in enumerate(L.roles(W)):
        if kind < 3:
            out[:, j, :128] = w[kind][rows].reshape(16, H, 8).transpose(1, 2, 0).reshape(H, 128).view(np.uint16)
        if kind == 0:
            out[:, j, 128:] = o[:, rows].reshape(H, 8, 16).transpose(0, 2, 1).reshape(H, 128).view(np.uint16)
    return out


def band_consts(attn, W, inv_freq) -> np.ndarray:
    """[W, 8 + NL 17] f32 of the band PEs, for the region's attention blocks in order."""
    out = np.zeros((W, 8 + 17 * len(attn)), np.float32)
    for j in range(W):
        out[j, :8] = inv_freq[8 * (j % GW // 10 % 4):][:8]
    for n, L in enumerate(attn):
        fac = [np.float32(2.0) ** (PRE - f16_exponent(x)) for x in (L.q, L.k, L.v)]
        for j, (kind, rows) in enumerate(L.roles(W)):
            if kind < 3:
                out[j, 8 + 17 * n] = fac[kind]
                out[j, 9 + 17 * n:25 + 17 * n] = (L.q_b, L.k_b, L.v_b)[kind][rows]
    return out


# ----------------------------------------------------------------------------
# Embedding and vocabulary head (docs/design.md section 6b)
# ----------------------------------------------------------------------------

@dataclass
class Embedding:
    w: np.ndarray               # [vocab, hidden] BF16 bits (u16)
    k: int                      # f16 2^k


@dataclass
class Head:
    norm: np.ndarray            # [hidden] f32, the final norm
    w: np.ndarray               # [vocab, hidden] BF16 bits
    k: int


def vocab_f16(L, rows) -> np.ndarray:
    """f16(w 2^k) of some rows (78 of the checkpoint's 1.16 G values are not exact in f16: each off by < 1e-12 of the maximum, E2)."""
    from models.gptoss20b.ref.checkpoint import bf16_to_f32
    return np.ldexp(bf16_to_f32(L.w[rows]), L.k).astype(np.float16)


def load_vocab(ck, kind, V=201088, H=360):
    """kind 'e' or 'h'. Exponents as measured in E2 (largest value just below 2^16)."""
    from models.gptoss20b.ref.checkpoint import bf16_to_f32
    if kind == "e":
        return Embedding(ck.tensor("model.embed_tokens.weight")[:V, :8 * H], 9)
    return Head(bf16_to_f32(ck.tensor("model.norm.weight"))[:8 * H], ck.tensor("lm_head.weight")[:V, :8 * H], 19)


def vocab_cell_words(L, W, H, VC) -> np.ndarray:
    """[H, W, 8 VC] u16: embedding [token][8] or head [input 8][token]; column j holds tokens j VC .. ."""
    out = np.zeros((H, W, VC, 8), np.uint16)
    V = L.w.shape[0]
    for j in range(W):
        n = min(VC, V - j * VC)
        if n > 0:
            out[:, j, :n] = vocab_f16(L, slice(j * VC, j * VC + n)).view(np.uint16).reshape(n, H, 8).transpose(1, 0, 2)
    return (out if isinstance(L, Embedding) else out.transpose(0, 1, 3, 2)).reshape(H, W, 8 * VC)


def column_tokens(V, W, VC) -> np.ndarray:
    """[W, 2] u32 ctl of the mid PEs: first token id, number of valid tokens."""
    lo = np.arange(W) * VC
    return np.stack([lo, np.clip(V - lo, 0, VC)], 1).astype(np.uint32)


# ----------------------------------------------------------------------------
# A region's blocks
# ----------------------------------------------------------------------------

def region_cells(blocks, W, H, VC=0) -> np.ndarray:
    """[H, W, words] u16 of the cells: MoE layers, attention layers, embedding, head (csl/cell.csl)."""
    size = {MoeLayer: 1760, AttnLayer: 256, Embedding: 8 * VC, Head: 8 * VC}
    out = np.empty((H, W, sum(size[type(b)] for b in blocks)), np.uint16)
    at = 0
    for kind in (MoeLayer, AttnLayer, Embedding, Head):
        for b in blocks:
            if type(b) is kind:
                out[:, :, at:at + size[kind]] = (cell_words(b) if kind is MoeLayer else attn_cell_words(b, W) if kind is AttnLayer
                                                 else vocab_cell_words(b, W, H, VC))
                at += size[kind]
    return out


def stream_consts(blocks) -> tuple:
    """(c32 f32, w u16) of the stream PEs: per block [scale 8 | cb | bias 8 (attention)], then per MoE layer bias[32][8]."""
    H = next(b for b in blocks if not isinstance(b, Embedding)).norm.size // 8
    per, bias, w = [], [], []
    for L in blocks:
        moe = isinstance(L, MoeLayer)
        if isinstance(L, (Embedding, Head)):
            emb = isinstance(L, Embedding)
            per += [np.zeros((H, 8), np.float32) if emb else np.ldexp(L.norm, -PRE).reshape(H, 8),
                    np.full((H, 1), np.float32(2.0) ** -L.k if emb else 0, np.float32), np.zeros((H, 8), np.float32)]
            continue
        cb = np.float32(2.0) ** (L.down_s0 - 113 if moe else -f16_exponent(L.o))
        per += [np.ldexp(L.norm, -PRE).reshape(H, 8), np.full((H, 1), cb, np.float32),
                np.zeros((H, 8), np.float32) if moe else L.o_b.reshape(H, 8)]
        if moe:
            bias.append(L.down_b.reshape(E, H, 8).transpose(1, 0, 2).reshape(H, E * 8))
            w.append(np.ldexp(L.router, ROUTER_K).astype(np.float16).view(np.uint16).reshape(E, H, 8).transpose(1, 2, 0)
                     .reshape(H, 8 * E))
    return np.concatenate(per + bias, 1).astype(np.float32), np.concatenate(w, 1) if w else np.zeros((H, 2), np.uint16)


def mid_factor(L: MoeLayer) -> np.float32:
    return np.float32(S * np.float32(2.0) ** (L.gu_s0 - 113 + PRE))


def mid_consts(blocks, W) -> np.ndarray:
    """[W, NB + LM 512] f32 (the factor of an attention block is unused: its band PEs hold it)."""
    rows = gu_rows(W)
    moe = [L for L in blocks if isinstance(L, MoeLayer)]
    f = np.tile(np.array([mid_factor(L) if isinstance(L, MoeLayer) else 0 for L in blocks], np.float32), (W, 1))
    b = [(L.gu_b[:, rows] * S).transpose(1, 0, 2).reshape(W, E * 16) for L in moe]       # [W, expert, r]
    return np.concatenate([f] + b, 1).astype(np.float32)


def router_consts(blocks) -> np.ndarray:
    moe = [L for L in blocks if isinstance(L, MoeLayer)]
    return np.concatenate([np.concatenate([[np.float32(2.0) ** (PRE - ROUTER_K)], L.router_b]) for L in moe]).astype(np.float32)


def glu_table() -> np.ndarray:
    """1,024 u32 words: [t0 f16 (low half) | t1 f16 (high half)], g sigmoid(1.702 g) ~ t0 + (q & 63) t1 for the bin (q >> 6) + 512."""
    q = (np.arange(1025) - 512) * 64
    g = q / 32768.0 * 7.0
    f = g / (1.0 + np.exp(-1.702 * g))
    t0 = f[:-1].astype(np.float16)
    t1 = ((f[1:] - f[:-1]) / 64.0).astype(np.float16)
    t0[0] = t1[0] = 0                                # the saturated bin: every gate below -7
    return t0.view(np.uint16).astype(np.uint32) | (t1.view(np.uint16).astype(np.uint32) << 16)
