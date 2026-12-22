"""One layer of the model in the formats of csl/{cell,stream,mid,router}.csl. numpy.

`GdnLayer`, `SparseLayer`   the layer in the checkpoint's own terms (float weights; experts as integer codes and
scales), N x N cells: hidden 16 N, GDN heads of N dims, 4 N channels, rank 2 N.
`prepare`    the numbers the PEs compute with, still in the model's index order: f16 matrices, powers of two folded
into constants. ref/region_engine.py works on these.
`cells`, `stream`, `mid`, `router`   the same in the memory layout of the programs (host symbols). An error in a
layout shows as a difference between device and twin, one in `prepare` as one between twin and model.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

F16, F32, F64, U32, U16 = np.float16, np.float32, np.float64, np.uint32, np.uint16
X, CH, S4 = 16, 4, 4                                  # hidden values per row and stream, channels per column, streams
KH, VH = 16, 32                                       # query / key heads, value heads of a GDN
# sums a column of a sparse layer makes: [head][the column's two dims] (docs/qsa.md section 5), two spare ones behind
# them
SUMS = dict(iq=(0, 8), ik=(8, 10), q=(10, 42), k=(42, 46), v=(46, 50), gate=(50, 82))
EPS = F32(1e-6)


def router_cols(N): return min(16, N // 2)            # on each side of the stream column, 8 experts each
def experts(N): return 16 * router_cols(N)
def head_gates(N): return max(1, 64 // N)             # sums of a and b a column makes
# sums of a column for the attention block
def outputs(N, sparse=False): return 84 if sparse else 96 + head_gates(N) + head_gates(N) % 2
# their first part (csl/cell.csl: GDN q k v and the head gates, sparse the link's words; then z or the output gate)
def split_ao(N, sparse=False): return 50 if sparse else outputs(N) - 32
def side(N, j):
    """(side, distance) of a router column from the stream column, side 0 = west; None for the others."""
    d = N // 2 - j if j < N // 2 else j - N // 2 + 1
    return (int(j >= N // 2), d) if d <= router_cols(N) else None

def router_experts(N, j):
    """first of the 8 experts whose logits column j makes: the order in which the router PE receives them"""
    s, d = side(N, j)
    return experts(N) // 2 * s + 8 * (d - 1)


@dataclass
class Mix:
    w: np.ndarray               # [4][D] norm weight (the factor is 1 + w)
    down: np.ndarray            # [rank][4][D]
    up: np.ndarray              # [4][D][rank]
    inject: np.ndarray          # [to 4][from 4][D]


@dataclass
class GdnLayer:
    N: int
    mix: list                   # A, B
    qkv: np.ndarray             # [64 heads: q 16, k 16, v 32][dim N][D]
    z: np.ndarray               # [32][N][D]
    ab: np.ndarray              # [64: a 32, b 32][D]
    conv: np.ndarray            # [64][N][4], tap 3 = the newest position
    a_log: np.ndarray           # [32]
    dt: np.ndarray              # [32]
    norm: np.ndarray            # [N]
    out: np.ndarray             # [D][32][N]
    # i8 codes [slice][gate, up][channel 4 N][D]; slice 0 = the shared expert, then the experts held (tests: fewer than
    # the model has, taken modulo)
    gu: np.ndarray
    gu_s: np.ndarray            # f32 [slice][2][column N][row N]: one scale per tile of 4 channels x 16 hidden values
    dn: np.ndarray              # i8 [slice][D][4 N]
    dn_s: np.ndarray            # f32 [slice][row N][column N]
    router: np.ndarray          # [E][D]
    gate: np.ndarray            # [D] the shared expert's gate

    @property
    def D(self): return X * self.N
    @property
    def held(self): return len(self.gu) - 1


@dataclass
class Ngram:
    """the n-gram block before a layer's first mix (the model's layer 1): e, the 16 N values of the token's table rows
    -> keys and a value for every hidden value"""
    key: np.ndarray             # [4][D][16 N]
    value: np.ndarray           # [D][16 N]
    # norm weights [4][D] (the factors are 1 + w)
    wk: np.ndarray
    wq: np.ndarray
    wc: np.ndarray
    conv: np.ndarray            # [4][D][4], tap 3 = the newest, 3 positions apart
    book: np.ndarray            # [column][256][4]: the codebook of the table head whose values the column takes


@dataclass
class SparseLayer:
    """a layer whose attention is made by a pool: the region makes the raw sums and takes the result"""
    N: int
    mix: list
    ain: np.ndarray             # [84: SUMS][N column][D]
    out: np.ndarray             # [D][32: head 16, the column's dim 2][N column]
    # as above
    gu: np.ndarray
    gu_s: np.ndarray
    dn: np.ndarray
    dn_s: np.ndarray
    router: np.ndarray
    gate: np.ndarray
    draft: object = None        # the drafting layer's input (DraftIn)
    D = GdnLayer.D
    held = GdnLayer.held
    # mix: [A, B] or [A, B, the final mixer] (the model's last layer, the drafting layer: a third Mix whose inject is
    #   None)


@dataclass
class DraftIn:
    """the drafting layer's input (ref/model.py, draft_in): x0_s = Fe rms(e)(1 + we) + Fh rms(h)_s (1 + wh_s), the norm
    of h over all four streams"""
    # [D out][D in]
    fe: np.ndarray
    fh: np.ndarray
    # [D], [4][D]
    we: np.ndarray
    wh: np.ndarray


def quantize(w, tile_out, tile_in, bits=4):
    """codes i8 and one scale per tile [out / tile_out][in / tile_in] of w [.., out, in]: least squares over a few
    starts (tests; the production codes come from tools/quantize.py)"""
    hi = (1 << (bits - 1)) - 1
    lo = -hi - 1
    *lead, o, i = w.shape
    t = np.moveaxis(w.reshape(*lead, o // tile_out, tile_out, i // tile_in, tile_in), -3, -2).reshape(*lead,
        o // tile_out, i // tile_in, tile_out * tile_in).astype(F64)
    m = np.take_along_axis(t, np.abs(t).argmax(-1)[..., None], -1)
    best, bs = np.full(t.shape[:-1] + (1,), np.inf), np.ones(t.shape[:-1] + (1,))
    for k in range(20):
        s = np.where(m == 0, 1.0, m / (lo if k < 10 else hi) * (.6 + .05 * (k % 10)))
        q = np.clip(np.rint(t / s), lo, hi)
        cc = np.maximum((q * q).sum(-1, keepdims=True), 1e-30)
        s2 = (t * q).sum(-1, keepdims=True) / cc
        s2 = np.where(s2 == 0, 1.0, s2)
        q = np.clip(np.rint(t / s2), lo, hi)
        e = ((t - s2 * q) ** 2).sum(-1, keepdims=True)
        bs = np.where(e < best, s2, bs)
        best = np.minimum(e, best)
    q = np.clip(np.rint(t / bs), lo, hi).astype(np.int8)
    q = np.moveaxis(q.reshape(*lead, o // tile_out, i // tile_in, tile_out, tile_in), -2, -3).reshape(*lead, o, i)
    return q, bs[..., 0].astype(F32)


def random_ngram(N, seed=0):
    g = np.random.default_rng(seed + 77)
    D = X * N
    r = lambda *s, v=1.0: (g.standard_normal(s) * v).astype(F32)
    return Ngram(r(S4, D, D, v=1 / math.sqrt(D)), r(D, D, v=.5 / math.sqrt(D)), r(S4, D, v=.3), r(S4, D, v=.3),
        r(S4, D, v=.3), r(S4, D, 4, v=.4), r(N, 256, 4, v=.3))


def load_ngram(w, books):
    """the real one, before layer 1. books f32 [16][256][4] (tools/table.py)"""
    D, f = 2048, lambda n: np.asarray(w("layers.1.ple." + n), F32)
    return Ngram(f("key_proj.weight").reshape(4, D, D), f("value_proj.weight").reshape(D, D),
        *(f(f"norm_{k}.weight").reshape(4, D) for k in ("key", "query", "conv")), f("conv1d.weight").reshape(4, D, 4),
        books[np.arange(128) // 8])


def nibbles(b):
    """packed 4-bit codes [.., n] u8 -> int8 [.., 2 n]: input 2 i in the low half of byte i, two's complement
    (tools/quantize.py; ref/formats.expand)"""
    o = np.empty(b.shape[:-1] + (2 * b.shape[-1],), np.int8)
    o[..., 0::2] = ((b & 15) ^ 8).astype(np.int8) - 8
    o[..., 1::2] = ((b >> 4) ^ 8).astype(np.int8) - 8
    return o


def q4_slices(q, idx):
    """codes and scales of the slices idx of one file of tools/quantize.py, in the form of load_layer's `codes`"""
    n = len(idx)
    g = lambda k: q[k][idx]
    return nibbles(g("a")).reshape(n, 2, 512, 2048), g("sa").reshape(n, 2, 128,
        128).astype(F32), nibbles(g("b")), g("sb").astype(F32)


def codes_q4(path, layer, ex=256):
    """the codes of tools/quantize.py (data/q4: L<layer>.npz, shared.npz; the drafting layer: layer -1, mtp.npz and
    shared index 40) in the form of load_layer's `codes`: slice 0 the shared expert, then experts 0 .. ex - 1"""
    q = np.load(f"{path}/L{layer}.npz" if layer >= 0 else f"{path}/mtp.npz")
    sh = np.load(f"{path}/shared.npz")
    return tuple(np.concatenate(p) for p in zip(q4_slices(sh, [layer if layer >= 0 else 40]),
        q4_slices(q, list(range(ex)))))


def random_layer(N, seed=0, held=16, sparse=False, final=False, draft=False):
    """a small model's layer with weights of natural size; draft: the drafting layer (sparse, with the final mixer and
    its input)"""
    sparse, final = sparse or draft, final or draft
    g = np.random.default_rng(seed)
    D, R, C, E = X * N, 2 * N, CH * N, experts(N)
    r = lambda *s, v=1.0: (g.standard_normal(s) * v).astype(F32)
    mix = [Mix(r(S4, D, v=.3), r(R, S4, D, v=2 / math.sqrt(S4 * D)), r(S4, D, R, v=2 / math.sqrt(R)),
        r(S4, S4, D, v=2 / math.sqrt(S4 * D))) for _ in range(2)]
    ex = [r(held + 1, 2, C, D, v=1.5 / math.sqrt(D)), r(held + 1, D, C, v=1 / math.sqrt(C))]
    gu, gs = quantize(ex[0], CH, X)
    dn, ds = quantize(ex[1], X, CH)
    if final:
        mix.append(Mix(r(S4, D, v=.3), r(R, S4, D, v=2 / math.sqrt(S4 * D)), r(S4, D, R, v=2 / math.sqrt(R)), None))
    if sparse:
        a = r(84, N, D, v=1 / math.sqrt(D))
        a[82:] = 0
        dr = DraftIn(r(D, D, v=1 / math.sqrt(D)), r(D, D, v=1 / math.sqrt(D)), r(D, v=.2),
            r(S4, D, v=.2)) if draft else None
        return SparseLayer(N, mix, a, r(D, VH, N, v=1 / math.sqrt(VH * N)), gu, gs, dn, ds, r(E, D, v=3 / math.sqrt(D)),
            r(D, v=1 / math.sqrt(D)), dr)
    conv = r(64, N, 4, v=.2)
    conv[..., 3] += 1
    return GdnLayer(N, mix, r(64, N, D, v=1 / math.sqrt(D)), r(VH, N, D, v=1 / math.sqrt(D)),
        r(64, D, v=1 / math.sqrt(D)), conv, np.log(g.uniform(.02, 12, VH)).astype(F32), r(VH, v=2) - 3,
        (1 + r(N, v=.05)).astype(F32), r(D, VH, N, v=1 / math.sqrt(VH * N)), gu, gs, dn, ds,
        r(E, D, v=3 / math.sqrt(D)), r(D, v=1 / math.sqrt(D)))


def kv_dims(N):
    """[column][2]: the dims of a head of 2 N that a column makes (q, k, v, gate, output); the rotated pairs (i, i + N /
    4) sit in one column (gen/qsa.py has the same)"""
    n = N // 4
    return np.array([(j, j + n) if j < n else (2 * n + 2 * (j - n), 2 * n + 2 * (j - n) + 1) for j in range(N)])

def ix_dims(N):
    """[even column / 2][2]: the dims of an index vector of N"""
    n = N // 4
    return np.array([(8 * (j // 16) + (j % 16) // 2 + e * n if j // 16 < N // 32 else 2 * n + 16 * (j // 16 - N // 32)
        + 2 * ((j % 16) // 2) + e) for j in range(0, N, 2) for e in (0, 1)]).reshape(-1, 2)


def load_sparse(w, layer, codes, final=None):
    """A layer of the real model with sparse attention (3, 7, 11, ..; -1: the drafting layer, with its final mixer and
    its input); arguments as of load_layer. final: the prefix of the final mixer behind it ("hyper_connection_mixer."
    behind layer 39)"""
    N, D = 128, 2048
    p = f"layers.{layer}." if layer >= 0 else "mtp.layers.0."
    final = final or ("mtp.hyper_connection_mixer." if layer < 0 else None)
    g = lambda n: np.asarray(w(n), F32)
    dr = DraftIn(g("mtp.fc_embedding.weight"), g("mtp.fc_hidden.weight"), g("mtp.pre_fc_norm_embedding.weight"),
        g("mtp.pre_fc_norm_hidden.weight").reshape(S4, D)) if layer < 0 else None
    f = lambda n: np.asarray(w(p + n), F32)
    kd, xd = kv_dims(N), ix_dims(N)
    a = np.zeros((84, N, D), F32)
    put = lambda k, v: a.__setitem__(slice(*SUMS[k]), v)
    q = f("self_attn.q_proj.weight").reshape(16, 2, 256, D)[:, :, kd]  # [head][q, gate][column][2][D]
    put("q", q[:, 0].transpose(0, 2, 1, 3).reshape(32, N, D))
    put("gate", q[:, 1].transpose(0, 2, 1, 3).reshape(32, N, D))
    for k in "kv":
        put(k, f(f"self_attn.{k}_proj.weight").reshape(2, 256, D)[:, kd].transpose(0, 2, 1, 3).reshape(4, N, D))
    # [iq 4, ik][2][even column][D]
    x = f("self_attn.indexer.index_qk_proj.weight").reshape(5, 128, D)[:, xd].transpose(0, 2, 1, 3)
    a[:8, ::2], a[8:10, ::2] = x[:4].reshape(8, N // 2, D), x[4]
    o = f("self_attn.o_proj.weight").reshape(D, 16, 256)[:, :, kd].transpose(0, 1, 3, 2).reshape(D, 32, N)
    m = mixes(f)
    if final:
        g = lambda n: np.asarray(w(final + n), F32)
        m.append(Mix(g("hc_norm.weight").reshape(4, -1), g("input_mix_weight_down.weight").reshape(-1, 4, D),
            g("input_mix_weight_up.weight").reshape(4, D, -1), None))
    return SparseLayer(N, m, a, o, *codes, f("mlp.gate.weight"), f("mlp.shared_expert_gate.weight").reshape(-1), dr)


def mixes(f):
    return [Mix(f(k + "hc_norm.weight").reshape(4, -1), f(k + "input_mix_weight_down.weight").reshape(-1, 4, 2048),
        f(k + "input_mix_weight_up.weight").reshape(4, 2048, -1),
        f(k + "block_inject_weight.weight").reshape(4, 4, 2048))
        for k in ("attn_hyper_connection.", "mlp_hyper_connection.")]


def load_layer(w, layer, codes):
    """A GDN layer of the real model. w(name) -> float array (ref/model.Weights, or anything like it); codes = (gu,
    gu_s, dn, dn_s) as above."""
    N, D = 128, 2048
    p = f"layers.{layer}."
    f = lambda n: np.asarray(w(p + n), F32)
    g = "linear_attn."
    return GdnLayer(N, mixes(f), f(g + "in_proj_qkv.weight").reshape(64, N, D),
        f(g + "in_proj_z.weight").reshape(VH, N, D), np.concatenate([f(g + "in_proj_a.weight"),
        f(g + "in_proj_b.weight")]), f(g + "conv1d.weight").reshape(64, N, 4), f(g + "A_log").reshape(-1),
        f(g + "dt_bias").reshape(-1), f(g + "norm.weight").reshape(-1), f(g + "out_proj.weight").reshape(D, VH, N),
        *codes, f("mlp.gate.weight"), f("mlp.shared_expert_gate.weight").reshape(-1))


# ---------------------------------------------------------------- the numbers the PEs use
def power(w, top):
    """k with the largest |w| 2^k in [top / 2, top): BF16 values stay exact in f16 down to 2^-17 of `top` x 2^-7 .. (8
    significant bits above 2^-24)"""
    m = float(np.abs(w).max())
    return 0 if m == 0 else math.floor(math.log2(top)) - 1 - math.floor(math.log2(m))

def f16(w, k):
    y = np.ldexp(np.asarray(w, F64), k)
    assert np.abs(y).max(initial=0) < 65504
    return y.astype(F16)


@dataclass
class Numbers:
    N: int
    # per mix: f16 [rank][4][D], f16 [4][D][rank], f16 [4][4][D], f32 [4][D]
    D: list
    U: list
    B: list
    gain: list
    # per mix: f32 scalars (csl/*.csl)
    rs: list
    cum: list
    cu: list
    cx: list
    ci: list
    co: list
    # f16, the GDN's in matrix
    qkv: np.ndarray
    z: np.ndarray
    ab: np.ndarray
    conv: np.ndarray                                  # f32 [4][64][N]
    # f32 scalar, [32], [32], [N]
    cz: np.float32
    dt: np.ndarray
    ca: np.ndarray
    wn: np.ndarray
    out: np.ndarray                                   # f16 [D][32][N]
    # codes + 8 (u8), f16 scales times 2^(20 - k)
    gu: np.ndarray
    gu_s: np.ndarray
    dn: np.ndarray
    dn_s: np.ndarray
    router: np.ndarray
    cr: np.float32
    gate: np.ndarray
    cg: np.float32
    # sparse attention: f16 [84][N][D], f32 [50]: the powers of two of the link's words
    ain: np.ndarray = None
    lw: np.ndarray = None
    ng: object = None                                 # the n-gram block before it (NgramNumbers)
    dr: object = None                                 # the drafting layer's input (DraftNumbers)


GATE_UP = 11  # the GDN's output gate and with it the block's output come times 2^11 (csl/sig16.csl, sigma_up)


# the pool answers with 2^-5 times the attention's output: times 2^11 sigmoid(gate) it fits an f16 up to 1,000
POOL_DOWN = 5


@dataclass
class DraftNumbers:
    # f16 [D out][D in], times 2^ke, 2^kh
    fe: np.ndarray
    fh: np.ndarray
    # 2^-ke, 2^-kh
    ce: np.float32
    ch: np.float32
    # f32 1 + w: [D], [4][D]
    we: np.ndarray
    wh: np.ndarray


def prepare_draft(L: DraftIn) -> DraftNumbers:
    ke, kh = power(L.fe, 256.0), power(L.fh, 256.0)
    one = lambda w: (1 + w.astype(F64)).astype(F32)
    return DraftNumbers(f16(L.fe, ke), f16(L.fh, kh), F32(2.0 ** -ke), F32(2.0 ** -kh), one(L.we), one(L.wh))


@dataclass
class NgramNumbers:
    # f16 [4][D][D], [D][D]
    key: np.ndarray
    value: np.ndarray
    c: np.ndarray                                     # f32 [4]: 2^-2k, 2^-k of the key's products, of the value's
    kq: np.ndarray                                    # f32 [4][D]
    taps: np.ndarray                                  # f32 [tap 4][4][D]
    book: np.ndarray                                  # f16 [column][256][4]


def prepare_ngram(L: Ngram) -> NgramNumbers:
    kk, kv = power(L.key, 256.0), power(L.value, 256.0)
    e = lambda k: F32(2.0 ** k)
    one = lambda w: 1 + w.astype(F64)
    return NgramNumbers(f16(L.key, kk), f16(L.value, kv), np.array([e(-2 * kk), e(-kk), e(-2 * kv), e(-kv)], F32),
        (one(L.wk) * one(L.wq)).astype(F32), np.moveaxis(L.conv.astype(F64) * one(L.wc)[..., None], -1, 0).astype(F32),
        L.book.astype(F16))


def ranges(layer):
    """prepare's `shift`, `act` and `up` of a layer of the real model (-1: the drafting layer), from texts with the chat's
    control tokens (tools/region_ranges.py)"""
    d = json.loads((Path(__file__).parent / "ranges.json").read_text())
    r = d["draft"] if layer < 0 else d["layers"][layer]
    assert r["layer"] == layer
    return dict(shift=tuple(r["shift"]), act=r["act"], up=r["up"])


def prepare(L: GdnLayer, shift=(0, 0), act=8.0, up=0) -> Numbers:
    """shift: powers of two of the two mixes' h' = h (1 + w), which is sent as f16;  act: an activation silu(gate) up p
      is smaller than this (times its tile's down scale it has to fit an f16);  up: the experts' up sums come times
      2^-up, so that silu(gate) up fits an f16.
    The real model: prepare(L, **ranges(layer))"""
    e = lambda k: F32(2.0 ** k)
    D, U, B, gain, rs, cum, cu, cx, ci, co = ([] for _ in range(10))
    # normalised o is at most sqrt(N)
    sp = isinstance(L, SparseLayer)
    ko = power(L.out, 256.0)
    assert sp or float(np.abs(L.norm).max()) * 2 ** GATE_UP * math.sqrt(L.N) < 65504
    # a tile's scale times 2^20 (and times an activation) has to fit an f16
    over = lambda s, a: max(0, math.ceil(math.log2(float(np.abs(s).max()) * 2 ** 20 * max(a, 1.0) / 60000)))
    ke, kd = over(L.gu_s, 1.0), over(L.dn_s, act * 2.0 ** -up)
    gu_s = np.stack([f16(L.gu_s[:, 0], 20 - ke), f16(L.gu_s[:, 1], 20 - ke - up)], 1)
    # (two numbers for three mixes, in tests: the final mixer takes mix B's)
    shift = tuple(shift) + (shift[-1],) * (len(L.mix) - len(shift))
    for m, x in enumerate(L.mix):
        kd_, ku, kb = power(x.down, 1.0), power(x.up, 256.0), (None if x.inject is None else power(x.inject, 1.0))
        D.append(f16(x.down, kd_))
        U.append(f16(x.up, ku))
        B.append(None if kb is None else f16(x.inject, kb))
        gain.append(((1 + x.w.astype(F64)) * 2.0 ** shift[m]).astype(F32))
        rs.append(e(-shift[m]))
        cum.append(F32(.25) * e(-kd_))
        cu.append(e(-ku))
        ci.append(None if kb is None else F32(.25) * e(-kb))
        cx.append(F32(.25) * e(ke if m == 1 else 0))
        co.append(F32(2) * e(kd + up if m else -ko - GATE_UP + (POOL_DOWN if sp else 0)))
    if sp:
        kk = {k: power(L.ain[a:b], 256.0) for k, (a, b) in SUMS.items()}
        a = np.zeros(L.ain.shape, F16)
        lw = np.zeros(50, F32)
        kr, ks = power(L.router, 256.0), power(L.gate, 1.0)
        for k, (i, j) in SUMS.items():
            a[i:j] = f16(L.ain[i:j], kk[k])
            lw[i:min(j, 50)] = e(-kk[k])
        return Numbers(L.N, D, U, B, gain, rs, cum, cu, cx, ci, co, None, None, None, None, e(-kk["gate"]), None, None,
            None, f16(L.out, ko), (L.gu + 8).astype(np.uint8), gu_s, (L.dn + 8).astype(np.uint8),
            f16(L.dn_s, 20 - kd), f16(L.router, kr), e(-kr - ke), f16(L.gate, ks), e(-ks - ke), a, lw, dr=None
            if L.draft is None else prepare_draft(L.draft))
    kg = power(np.concatenate([L.qkv.reshape(-1, L.D), L.z.reshape(-1, L.D), L.ab]), 256.0)
    kr, ks = power(L.router, 256.0), power(L.gate, 1.0)
    return Numbers(L.N, D, U, B, gain, rs, cum, cu, cx, ci, co, f16(L.qkv, kg), f16(L.z, kg), f16(L.ab, kg),
        np.moveaxis(np.ldexp(L.conv.astype(F64), -kg), -1, 0).astype(F32), e(-kg), L.dt.astype(F32),
        (-np.exp(L.a_log.astype(F64)) * math.log2(math.e)).astype(F32), L.norm.astype(F32), f16(L.out, ko),
        (L.gu + 8).astype(np.uint8), gu_s, (L.dn + 8).astype(np.uint8), f16(L.dn_s, 20 - kd),
        f16(L.router, kr), e(-kr - ke), f16(L.gate, ks), e(-ks - ke))


# ---------------------------------------------------------------- memory layouts (host symbols)
def u32(x):
    """u16 words [.., n] -> u32 [.., n / 2], padded"""
    x = np.ascontiguousarray(x)
    if x.shape[-1] % 2: x = np.concatenate([x, np.zeros(x.shape[:-1] + (1,), U16)], -1)
    return np.ascontiguousarray(x).view(U32)


def cells(P: Numbers):
    """hd [r][c][2], wx [r][c][..], wm [r][c][..] as u32, for the cells of row r and column c; the router columns' wm
    has 64 more words at its end (zero for the others, not to be sent there)"""
    N = P.N
    r, c = np.arange(N), np.arange(N)
    SL = len(P.gu)
    hd = np.zeros((N, N, 2), U32)
    hd[r, r, 0] = 1
    # experts: A slices [slice][g 4][o 8], nibble i from the top: input 4 g + i, o = gate 4, up 4
    # [r][c][slice][g][i][o]
    a = P.gu.reshape(SL, 2, N, CH, N, X).transpose(4, 2, 0, 5, 1, 3).reshape(N, N, SL, 4, 4, 8).astype(U16)
    a = (a[:, :, :, :, 0] << 12) | (a[:, :, :, :, 1] << 8) | (a[:, :, :, :, 2] << 4) | a[:, :, :, :, 3]
    b = P.dn.reshape(SL, N, X, N, CH).transpose(1, 3, 0, 2, 4).astype(U16)  # [r][c][slice][row value][channel]
    b = (b[..., 0] << 12) | (b[..., 1] << 8) | (b[..., 2] << 4) | b[..., 3]
    # [r][c][slice][gate, up, down]
    s = np.stack([P.gu_s[:, 0].transpose(2, 1, 0), P.gu_s[:, 1].transpose(2, 1, 0), P.dn_s.transpose(1, 2, 0)], -1)
    wx = u32(np.concatenate([a.reshape(N, N, -1), b.reshape(N, N, -1), s.view(U16).reshape(N, N, -1)], -1))
    part = []
    for m in range(2):
        part += [P.D[m].reshape(N, 2, S4, N, X).transpose(3, 0, 1, 2, 4).reshape(N, N, -1),
            P.U[m].reshape(S4, N, X, N, 2).transpose(1, 3, 4, 0, 2).reshape(N, N, -1)]
    AO, HG = outputs(N, P.ain is not None), head_gates(N)
    g = np.zeros((N, N, X, AO), F16)  # [r][c][hidden][output]
    if P.ain is not None: g[:] = P.ain.reshape(AO, N, N, X).transpose(2, 1, 3, 0)
    else:  # [q k v 64 | head gates | z 32]
        g[..., :64] = P.qkv.reshape(64, N, N, X).transpose(2, 1, 3, 0)
        g[..., AO - 32:] = P.z.reshape(VH, N, N, X).transpose(2, 1, 3, 0)
        ab = P.ab.reshape(64, N, X)
        for j in range(N):
            for k in range(HG):
                if j * HG + k < 64: g[:, j, :, 64 + k] = ab[j * HG + k]
    a1 = split_ao(N, P.ain is not None)  # two tiles: the first part's outputs, then the rest
    part += [g[..., :a1].reshape(N, N, -1), g[..., a1:].reshape(N, N, -1),
        P.out.reshape(N, X, VH, N).transpose(0, 3, 2, 1).reshape(N, N, -1)]
    # the final mixer
    if len(P.D) == 3:
        part += [P.D[2].reshape(N, 2, S4, N, X).transpose(3, 0, 1, 2, 4).reshape(N, N, -1),
            P.U[2].reshape(S4, N, X, N, 2).transpose(1, 3, 4, 0, 2).reshape(N, N, -1)]
    # the drafting layer: [r][c][input 16][output 16]
    if P.dr is not None:
        part += [f.reshape(N, X, N, X).transpose(2, 0, 3, 1).reshape(N, N, -1) for f in (P.dr.fe, P.dr.fh)]
    if P.ng is not None:  # [r][c][input][key 4 x 16 | value 16]
        part.append(np.concatenate([P.ng.key.reshape(S4, N, X, N, X).transpose(1, 3, 4, 0, 2).reshape(N, N, X, 64),
            P.ng.value.reshape(N, X, N, X).transpose(0, 2, 3, 1)], -1).reshape(N, N, -1))
    rt = np.zeros((N, N, X, 8), F16)
    for j in range(N):
        if side(N, j): rt[:, j] = P.router[router_experts(N, j):][:8].reshape(8, N, X).transpose(1, 2, 0)
    part.append(rt.reshape(N, N, -1))
    return dict(hd=hd, wx=wx, wm=u32(np.concatenate([x.astype(F16).view(U16) for x in map(np.ascontiguousarray, part)],
        -1)), rt_words=64, rt_cols=[j for j in range(N) if side(N, j)])


def stream(P: Numbers):
    N = P.N
    gain = np.stack(P.gain[:2], 0).reshape(2, S4, N, X).transpose(2, 0, 1, 3).reshape(N, 128)
    sc = np.tile(np.array([P.cu[0], P.cx[0], P.cu[1], P.cx[1]], F32), (N, 1))
    # g C at 132, [cu, cx] of C at 196
    if len(P.D) == 3:
        sc = np.concatenate([sc, P.gain[2].reshape(S4, N, X).transpose(1, 0, 2).reshape(N, 64),
            np.tile(np.array([P.cu[2], P.cx[2]], F32), (N, 1))], 1)
    # 1 + we at 198, 1 + wh [stream][16] at 214
    if P.dr is not None:
        sc = np.concatenate([sc, P.dr.we.reshape(N, X), P.dr.wh.reshape(S4, N, X).transpose(1, 0, 2).reshape(N, 64)], 1)
    b = np.stack(P.B[:2], 0).reshape(2, S4, S4, N, X).transpose(3, 0, 1, 2, 4).reshape(N, 512)
    hd = np.zeros((N, 2), U32)
    hd[0, 0] = 1
    more = {} if P.ng is None else dict(cn=np.concatenate([P.ng.kq[None], P.ng.taps]).reshape(5, S4, N, X).transpose(2,
        0, 1, 3).reshape(N, 320))
    return dict(more, c32=np.concatenate([gain, sc], 1),
        wm=u32(np.ascontiguousarray(np.concatenate([b, P.gate.reshape(N, X)], 1)).view(U16)), hd=hd)


def mid(P: Numbers):
    return mid_(P) if P.ng is None else dict(mid_(P), cb=np.ascontiguousarray(P.ng.book.reshape(P.N, 1024)).view(U32))


def mid_(P: Numbers):
    N, HG = P.N, head_gates(P.N)
    if P.ain is not None:
        c = np.zeros((N, 56), F32)
        c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:,
            4:54] = P.cum[0], P.cum[1], P.cz, P.cum[2] if len(P.cum) == 3 else 0, P.lw
        c[:, 54:56] = (P.dr.ce, P.dr.ch) if P.dr is not None else 0
        return dict(c32=c, hd=np.zeros((N, 2), U32))
    c = np.zeros((N, 4 + 256 + 2 * HG), F32)
    c[:, 0], c[:, 1], c[:, 2], c[:, 3] = P.cum[0], P.cum[1], P.cz, P.wn
    c[:, 4:260] = P.conv.transpose(2, 0, 1).reshape(N, 256)
    for j in range(N):
        for k in range(HG):
            i = j * HG + k
            if i < 32: c[j, 260 + 2 * k:262 + 2 * k] = P.dt[i], P.ca[i]
    hd = np.zeros((N, 2), U32)
    hd[:, 0] = np.arange(N) * HG
    return dict(c32=c, hd=hd)


def router(P: Numbers):
    """c32 of the router PE: 8 numbers, 4 more of the n-gram block (layer 1), the final mixer's rs at [12] (14 in all);
    never more than the program has"""
    c = [P.rs[0], P.ci[0], P.co[0], P.rs[1], P.ci[1], P.co[1], P.cr, P.cg, *(() if P.ng is None else P.ng.c)]
    if len(P.rs) == 3: c = c + [0] * (12 - len(c)) + [P.rs[2], 0]
    return dict(c32=np.array(c, F32))
