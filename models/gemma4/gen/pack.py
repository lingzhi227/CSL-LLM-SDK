"""Weights and constants of a region's blocks in the formats of csl/*.csl. numpy.

`FeedForward` holds a block in the checkpoint's own terms: 4-bit codes and steps (tools/convert.py). A test uses a corner of the real tensors: the first 16 H hidden values and the
first 4 W channels of every expert and of every third of the dense MLP. The functions below take a region's list of blocks in order.
"""
import math
from dataclasses import dataclass

import numpy as np

X, CH, EX, ED, K = 16, 4, 128, 3, 8
HIDDEN, INTER = 2816, 704
AS, BS = 40, 24                                      # words of an A and a B slice (csl/cell.csl)
F16, F32 = np.float16, np.float32


@dataclass
class FeedForward:
    gu: np.ndarray              # [slices, 2 ch, hidden] i8 codes: gates, then ups. Slices: the 3 thirds of the dense MLP, then the experts (tests: fewer than 128, taken modulo)
    gu_s: np.ndarray            # [slices, 2 ch, hidden / 32] f32 steps
    down: np.ndarray            # [slices, hidden, ch]
    down_s: np.ndarray          # [slices, hidden, ch / 32]
    router: np.ndarray          # [128, hidden] f32
    router_c: float             # scale / sqrt(hidden size of the whole model)
    router_s: np.ndarray        # [128] per-expert scale
    w1: np.ndarray              # [hidden] pre_feedforward_layernorm (dense)
    w2: np.ndarray              # pre_feedforward_layernorm_2 (experts)
    v1: np.ndarray              # post_feedforward_layernorm_1 (dense)
    v2: np.ndarray              # post_feedforward_layernorm_2 (experts)
    wp: np.ndarray              # post_feedforward_layernorm
    s: float                    # layer_scalar

    @property
    def H(self): return self.w1.size // X
    @property
    def W(self): return self.down.shape[2] // CH


def load_ff(ck, q4, layer, W=176, H=176, ex=EX) -> FeedForward:
    """A feed-forward block, or its corner, from ref/checkpoint (Checkpoint, Q4)."""
    hid, ch = X * H, CH * W
    assert hid % 32 == 0
    nb = -(-ch // 32)                                                                # (a corner may end inside a block of 32 channels)
    q = f"layers.{layer}."
    f = lambda n: ck.f32(q + n)
    SL = ED + ex
    gu, gs = np.empty((SL, 2 * ch, hid), np.int8), np.empty((SL, 2 * ch, hid // 32), F32)
    dn, ds = np.empty((SL, hid, ch), np.int8), np.empty((SL, hid, nb), F32)
    for i in range(ED):
        for k, n in enumerate(("gate", "up")):
            a = INTER * i
            gu[i, k * ch:(k + 1) * ch] = q4.codes(q + f"mlp.{n}_proj.weight", a, a + ch)[:, :hid]
            gs[i, k * ch:(k + 1) * ch] = q4.step(q + f"mlp.{n}_proj.weight", a, a + ch)[:, :hid // 32]
        dn[i] = q4.codes(q + "mlp.down_proj.weight", 0, hid)[:, INTER * i:INTER * i + ch]
        ds[i] = q4.step(q + "mlp.down_proj.weight", 0, hid)[:, INTER * i // 32:INTER * i // 32 + nb]
    for e in range(ex):
        for k in range(2):
            a = 2 * INTER * e + k * INTER
            gu[ED + e, k * ch:(k + 1) * ch] = q4.codes(q + "experts.gate_up_proj", a, a + ch)[:, :hid]
            gs[ED + e, k * ch:(k + 1) * ch] = q4.step(q + "experts.gate_up_proj", a, a + ch)[:, :hid // 32]
        dn[ED + e] = q4.codes(q + "experts.down_proj", HIDDEN * e, HIDDEN * e + hid)[:, :ch]
        ds[ED + e] = q4.step(q + "experts.down_proj", HIDDEN * e, HIDDEN * e + hid)[:, :nb]
    n = lambda a: f(a)[:hid]
    return FeedForward(gu, gs, dn, ds, f("router.proj.weight")[:, :hid], float(f("router.scale")[0]) * HIDDEN ** -0.5, f("router.per_expert_scale"),
                       n("pre_feedforward_layernorm.weight"), n("pre_feedforward_layernorm_2.weight"), n("post_feedforward_layernorm_1.weight"),
                       n("post_feedforward_layernorm_2.weight"), n("post_feedforward_layernorm.weight"), float(f("layer_scalar")[0]))


GW, SC, SLICES, HEAD = 22, 8, 16, 256                 # gen/pool.py: columns of a KV head, its softmax column, slices; dims of a head


def dims(s):
    """Dims of slice s of a 256-dim head, in the order of a PE's 16 values: rotary pairs (i, 8 + i) on one PE."""
    return np.r_[8 * s:8 * s + 8, 128 + 8 * s:136 + 8 * s]


@dataclass
class WindowAttention:
    q: np.ndarray               # [groups 512, hidden] i8 codes: query heads 2 g, 2 g + 1
    q_s: np.ndarray             # [.., hidden / 32] steps
    k: np.ndarray               # [groups 256, hidden]
    k_s: np.ndarray
    v: np.ndarray
    v_s: np.ndarray
    o: np.ndarray               # [hidden, groups 512]
    o_s: np.ndarray             # [hidden, groups 16]
    w_in: np.ndarray            # [hidden] input_layernorm
    w_pa: np.ndarray            # post_attention_layernorm
    wqk: float                  # q_norm k_norm, constants of the layer

    @property
    def groups(self): return len(self.k) // HEAD
    @property
    def H(self): return self.w_in.size // X


def load_window(ck, q4, layer, W=176, H=176) -> WindowAttention:
    """A window layer's attention, or its corner: the first 16 H hidden values and the first W // 22 KV heads."""
    hid, G = X * H, W // GW
    q = f"layers.{layer}."
    a = q + "self_attn."
    f = lambda n: ck.f32(q + n)
    rows = lambda n, r: (q4.codes(a + n, 0, r)[:, :hid], q4.step(a + n, 0, r)[:, :hid // 32])
    o = (q4.codes(a + "o_proj.weight", 0, hid)[:, :G * 512], q4.step(a + "o_proj.weight", 0, hid)[:, :G * 16])
    return WindowAttention(*rows("q_proj.weight", G * 512), *rows("k_proj.weight", G * 256), *rows("v_proj.weight", G * 256), *o, f("input_layernorm.weight")[:hid],
                           f("post_attention_layernorm.weight")[:hid], float(f("self_attn.q_norm.weight")[0]) * float(f("self_attn.k_norm.weight")[0]))


GF, FC, FSL, FHEAD = 88, 32, 64, 512                  # full-attention layers (gen/pool.py)


def full_dims(s):
    """(dims of slice s of q and k, dims of v and of the result): csl/fslice.csl"""
    from models.gemma4.ref.fpool_engine import KDIMS, VDIMS
    return KDIMS[s], VDIMS[s]


@dataclass
class FullAttention:
    q: np.ndarray               # [groups 4096, hidden] i8 codes: query heads 8 g .. 8 g + 7
    q_s: np.ndarray
    k: np.ndarray               # [groups 512, hidden]; v is the same projection
    k_s: np.ndarray
    o: np.ndarray               # [hidden, groups 4096]
    o_s: np.ndarray
    w_in: np.ndarray
    w_pa: np.ndarray
    wqk: float

    @property
    def groups(self): return len(self.k) // FHEAD
    @property
    def H(self): return self.w_in.size // X


def load_full(ck, q4, layer, W=176, H=176) -> FullAttention:
    hid, G = X * H, W // GF
    q = f"layers.{layer}."
    a = q + "self_attn."
    f = lambda n: ck.f32(q + n)
    rows = lambda n, r: (q4.codes(a + n, 0, r)[:, :hid], q4.step(a + n, 0, r)[:, :hid // 32])
    o = (q4.codes(a + "o_proj.weight", 0, hid)[:, :G * 4096], q4.step(a + "o_proj.weight", 0, hid)[:, :G * 128])
    return FullAttention(*rows("q_proj.weight", G * 4096), *rows("k_proj.weight", G * 512), *o, f("input_layernorm.weight")[:hid],
                         f("post_attention_layernorm.weight")[:hid], float(f("self_attn.q_norm.weight")[0]) * float(f("self_attn.k_norm.weight")[0]))


def full_slice(j):
    """(KV head, slice) of cell column j in a full-attention layer; None for the softmax and the idle columns."""
    g, u = divmod(j, GF)
    if u == FC or u > FSL: return None
    return g, (u if u < FC else u - 1)


def full_a(L: FullAttention, W):
    """What column j computes: codes [W, 96 outputs, hidden] and steps: q [head 8][dim 8], k 8, v 8, 16 zeros"""
    hid = L.q.shape[1]
    c, s = np.zeros((W, 96, hid), np.int8), np.zeros((W, 96, hid // 32), F32)
    for j in range(W):
        gs = full_slice(j)
        if gs is None or gs[0] >= L.groups: continue
        g, (kd, vd) = gs[0], full_dims(gs[1])
        r = np.concatenate([4096 * g + 512 * h + kd for h in range(8)])
        c[j, :64], s[j, :64] = L.q[r], L.q_s[r]
        c[j, 64:72], s[j, 64:72] = L.k[512 * g + kd], L.k_s[512 * g + kd]
        c[j, 72:80], s[j, 72:80] = L.k[512 * g + vd], L.k_s[512 * g + vd]
    return c, s


def full_b(L: FullAttention, W):
    """The o_proj inputs of column j: codes [W, head 8, channel 8, hidden rows] and steps [W, head 8, hidden rows]; channel c = dim c of the slice's v dims"""
    hid = L.o.shape[0]
    c, s = np.zeros((W, 8, 8, hid), np.int8), np.zeros((W, 8, hid), F32)
    for j in range(W):
        gs = full_slice(j)
        if gs is None or gs[0] >= L.groups: continue
        for h in range(8):
            col = 4096 * gs[0] + 512 * h + full_dims(gs[1])[1]
            assert len(set(col // 32)) == 1
            c[j, h], s[j, h] = L.o[:, col].T, L.o_s[:, col[0] // 32]
    return c, s


def column_slice(j):
    """(KV head, slice) of cell column j; None for the softmax and the spare columns."""
    g, u = divmod(j, GW)
    if u == SC or u > SLICES: return None
    return g, (u if u < SC else u - 1)


def attn_a(L: WindowAttention, W):
    """What column j computes: codes [W, 64 outputs, hidden] and steps, output p = 16 role + d, role q0 q1 k v (zeros where a column has no slice or the corner has no such head)"""
    hid = L.q.shape[1]
    c, s = np.zeros((W, 64, hid), np.int8), np.zeros((W, 64, hid // 32), F32)
    for j in range(W):
        gs = column_slice(j)
        if gs is None or gs[0] >= L.groups: continue
        g, d = gs[0], dims(gs[1])
        for r, (m, ms, base) in enumerate(((L.q, L.q_s, 512 * g), (L.q, L.q_s, 512 * g + 256), (L.k, L.k_s, 256 * g), (L.v, L.v_s, 256 * g))):
            c[j, 16 * r:16 * r + 16], s[j, 16 * r:16 * r + 16] = m[base + d], ms[base + d]
    return c, s


def attn_b(L: WindowAttention, W):
    """The o_proj inputs of column j: codes [W, e 4, channel 8, hidden rows] and steps [W, e 4, hidden rows]; e = 2 head + part, channel c = dim 8 part + c of the slice"""
    hid = L.o.shape[0]
    c, s = np.zeros((W, 4, 8, hid), np.int8), np.zeros((W, 4, hid), F32)
    for j in range(W):
        gs = column_slice(j)
        if gs is None or gs[0] >= L.groups: continue
        for e in range(4):
            col = 512 * gs[0] + 256 * (e // 2) + dims(gs[1])[8 * (e % 2):8 * (e % 2) + 8]
            assert len(set(col // 32)) == 1
            c[j, e], s[j, e] = L.o[:, col].T, L.o_s[:, col[0] // 32]
    return c, s


def attn_words(L, W) -> np.ndarray:
    """[H, W, 512 | 864] u16: the cells' words of one attention layer, window or full"""
    H = L.H
    full = isinstance(L, FullAttention)
    NA, NB = (12, 16) if full else (8, 8)
    out = np.empty((H, W, NA * AS + NB * BS), np.uint16)
    c, s = (full_a if full else attn_a)(L, W)
    for n in range(NA): out[:, :, AS * n:AS * (n + 1)] = a_words(c[:, 8 * n:8 * n + 8], s[:, 8 * n:8 * n + 8], H, W)
    c, s = (full_b if full else attn_b)(L, W)
    for n in range(NB):                                                                # B slices: [half of the row's outputs][group of 8 channels]
        b, e = divmod(n, NB // 2)
        rows = X * np.arange(H)[:, None] + 8 * b + np.arange(8)[None]                    # [H, r]
        at = NA * AS + BS * n
        out[:, :, at:at + BS] = b_words(c[:, e][:, :, rows].transpose(2, 0, 3, 1), s[:, e][:, rows].transpose(1, 0, 2))
    return out


def step16(s, e=0):
    """Steps times 2^e as the cells hold them (A slices: e = 20)."""
    x = (np.asarray(s, F32) * F32(2.0 ** e)).astype(F16)
    assert np.isfinite(x).all() and (np.abs(x[np.asarray(s) != 0]) >= 2.0 ** -14).all(), "a step is not a normal f16"
    return x


def nibbles(c):
    """codes [..., 4] (first = top nibble) -> words"""
    c = (c.astype(np.int16) & 15).astype(np.uint16)
    return (c[..., 0] << 12) | (c[..., 1] << 8) | (c[..., 2] << 4) | c[..., 3]


def a_words(codes, steps, H, W):
    """Slices of an A matrix (csl/slices.csl). codes [8 outputs of column j][hidden] as [W, 8, 16 H], steps [W, 8, hidden / 32] -> [H, W, 40]"""
    c = codes.reshape(W, 8, H, 4, 4).transpose(2, 0, 3, 1, 4)                       # [H, W, g, output o, i]: input 4 g + i
    s = step16(steps, 20)[:, :, np.arange(H) * X // 32].transpose(2, 0, 1)          # [H, W, 8]
    return np.concatenate([nibbles(c + 8).reshape(H, W, 32), s.view(np.uint16)], -1)


def b_words(codes, steps):
    """B slices. codes [H, W, output r 8, channel c 8], steps [H, W, 8] -> [H, W, 24]"""
    H, W = codes.shape[:2]
    c = codes.reshape(H, W, 8, 4, 2).transpose(0, 1, 4, 2, 3)                        # [H, W, c', r, k]
    return np.concatenate([nibbles(c).reshape(H, W, 16), step16(steps).view(np.uint16)], -1)


def ff_rows(W):
    """rows of gate_up (corner) that column j computes: gates of channels 4 j .. 4 j + 3, then ups"""
    ch = CH * np.arange(W)[:, None] + np.arange(CH)[None]
    return np.concatenate([ch, CH * W + ch], 1)                                       # [W, 8]


def ff_words(L: FeedForward) -> np.ndarray:
    """[H, W, 131 * 64] u16: the cells' words of one feed-forward layer."""
    H, W, SL = L.H, L.W, len(L.gu)
    out = np.empty((H, W, SL * (AS + BS)), np.uint16)
    rows = ff_rows(W)
    pair, half = np.arange(W) // 2, 8 * (np.arange(W) % 2)
    chans = 8 * pair[:, None] + np.arange(8)[None]                                    # [W, 8]
    outs = X * np.arange(H)[:, None, None] + half[None, :, None] + np.arange(8)[None, None]        # [H, W, 8] hidden rows
    for e in range(SL):
        out[:, :, AS * e:AS * (e + 1)] = a_words(L.gu[e][rows], L.gu_s[e][rows], H, W)
        c = L.down[e][outs[..., None], chans[None, :, None, :]]                        # [H, W, 8, 8]
        s = L.down_s[e][outs, (8 * pair // 32)[None, :, None]]                         # [H, W, 8]
        at = SL * AS + BS * e
        out[:, :, at:at + BS] = b_words(c, s)
    return out


def router_words(L: FeedForward, experts) -> np.ndarray:
    """[H, 64] u16: the router weights [input 16][expert 4] of a router column with the given first expert."""
    r = L.router[experts:experts + 4].reshape(4, L.H, X).transpose(1, 2, 0)
    x = r.astype(F16)
    assert np.array_equal(x.astype(F32), r) or np.abs(x.astype(F32) - r).max() < 2.0 ** -24, "a router weight is not exact in f16"
    return x.view(np.uint16).reshape(L.H, 64)


def region_cells(plan, blocks):
    """[H, W, words] u16 of a region's cells, and the router columns' further words {j: [H, words]}."""
    H, W = plan.H, plan.W
    ff = [b for b in blocks if isinstance(b, FeedForward)]
    head = np.zeros((H, W, 2), np.uint16)
    head[:, :, 0] = 8 * (np.arange(W) % 2)
    parts = [head] + [ff_words(b) for b in ff] + [attn_words(b, W) for b in blocks if not isinstance(b, FeedForward)]
    rt = {j: np.concatenate([router_words(b, plan.router_experts(j)) for b in ff], 1) for j in range(W) if plan.side(j)}
    return np.concatenate(parts, -1), rt


def as_u32(u16):
    """words for the host's 32-bit transfers (the last axis is padded to an even length)"""
    if u16.shape[-1] % 2: u16 = np.concatenate([u16, np.zeros_like(u16[..., :1])], -1)
    u16 = np.ascontiguousarray(u16)
    return u16.reshape(*u16.shape[:-1], -1, 2).view(np.uint32)[..., 0]


def stream_consts(blocks) -> np.ndarray:
    """c32 of the stream PEs [H, words]"""
    ff = [b for b in blocks if isinstance(b, FeedForward)]
    r = lambda v: np.asarray(v, F32).reshape(-1, X)
    out = [r(v) for b in blocks if not isinstance(b, FeedForward) for v in (b.w_in, b.w_pa)]
    for b in ff:
        H = b.H
        out += [r(b.w1), r(b.w2), r(b.v1), r(b.v2), r(b.wp), np.tile(np.array([b.s, 0], F32), (H, 1))]
    return np.concatenate(out, 1)


def region_data(plan, blocks) -> dict:
    """Everything a region's PEs are loaded with, ready for the uploads (host/device.Region.load): a file of these needs no packing on the machine that talks to the wafer."""
    cells, rt = region_cells(plan, blocks)
    js = np.array(sorted(rt))
    d = dict(cells=as_u32(cells), rt_cols=js, rt=np.stack([as_u32(np.concatenate([cells[:, j], rt[j]], 1)) for j in js], 1), stream=stream_consts(blocks),
             router=router_consts(blocks), wqk=np.array([b.wqk for b in blocks if not isinstance(b, FeedForward)], F32))
    return d


def router_consts(blocks) -> np.ndarray:
    return np.concatenate([np.r_[F32(b.router_c), b.router_s.astype(F32)] for b in blocks if isinstance(b, FeedForward)]).astype(F32)


GELU_T = 5.0
GELU_S = F32(6553.6)                                 # fixed-point steps per unit of the gate (csl/gelu.csl)


def gelu_table() -> np.ndarray:
    """[4096] u32: 8192 f16 numbers P(x) = gelu(x) / x at the middles of the bins of 8 fixed-point steps, from -5 to 5"""
    x = ((np.arange(8192) - 4096) * 8 + 4) / 32768 * GELU_T
    p = 0.5 * (1.0 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
    return p.astype(F16).view(np.uint32)
