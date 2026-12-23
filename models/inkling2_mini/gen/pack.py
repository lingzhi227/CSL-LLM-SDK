"""What the PEs of a region hold, from a layer's weights: cell words, constants of the stream, mid and root PEs, tables. numpy only.

A layer's weights come as `Experts` and `Attention` records: either the real layer's (tools/convert.py) or a small random one (tests/make_inputs.py). Matrices are [output][input], hidden indices 0 .. 16 H - 1.
The scales of the arithmetic (powers of two that keep f16 in range) are chosen here and nowhere else; every constant that the programs multiply with contains them.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .formats import Mxfp8, Nvfp4
from .region import CH, X

F32, F16, U16, U32 = np.float32, np.float16, np.uint16, np.uint32
XS = 64.0                             # an expert block's inputs x (and the router's packet) carry this on top, so that the f16 sums of the experts' products stay among the normal numbers
OUT, INS = 32, 12                     # an attention column's outputs and inputs
ORDER = (0, 1, 2, 5, 3, 4)            # slots on the fabric
GROUP = 36                            # columns of a KV head


@dataclass
class Gate:                           # a message gate, rank R
    down: np.ndarray                  # [R][2 D]: of the input, of the message
    forget: np.ndarray                # [D][R]
    gain: np.ndarray


@dataclass
class Experts:
    fmt: int                          # 4 NVFP4, 8 MXFP8
    w13: dict                         # formats' slices over the whole matrix: c [E][2 FF][D], s (NVFP4 [E][2 FF][D / 16] bytes, MXFP8 [E][2 FF][D / 32] exponent bytes); row 2 c: gate of channel c, 2 c + 1: up
    w2: dict                          # c [E][D][FF], s
    f13: np.ndarray                   # [E] f32: the expert's factor (MXFP8: 1)
    f2: np.ndarray
    router: np.ndarray                # [128][D]
    bias: np.ndarray                  # [128] f32
    norm: np.ndarray                  # [D] the layer norm's weight
    query: np.ndarray                 # [D] mixing query
    conv: np.ndarray                  # [D][4], tap 3 = the position itself
    message: Optional[np.ndarray] = None          # [D] message query
    gate: Optional[Gate] = None


@dataclass
class Attention:
    q: np.ndarray                     # [QH 128][D], with the clip's scale
    k: np.ndarray                     # [KVH 128][D]
    v: np.ndarray
    gate: np.ndarray                  # [QH 128][D]
    o: np.ndarray                     # [D][QH 128]
    rel: np.ndarray                   # [QH 16][D], with the clip's scale
    sink: np.ndarray                  # [QH][D]
    norm: np.ndarray                  # [3][D]: of the inputs of q, k, v
    query: np.ndarray                 # [3][D] mixing queries (a window layer: three times the same)
    conv: np.ndarray                  # [D][4] of the output
    full: bool = False
    kdyn: Optional[np.ndarray] = None                  # full layers: [KVH 4][D]
    vdyn: Optional[np.ndarray] = None
    kconv: Optional[np.ndarray] = None                 # window: [KVH 128][4], tap 3 = the position itself;  full: [4][KVH 128], tap 0 = the position itself
    vconv: Optional[np.ndarray] = None
    table: Optional[np.ndarray] = None                 # [16][1024] relative positions
    message: Optional[np.ndarray] = None               # [3][D] message queries of q, k, v
    gates: tuple = ()                                  # Gate of q, k, v


# ---- scales ----
@dataclass
class Scales:
    """powers of two; a product of the cells is the true one times the scale"""
    att: float = 1.0                  # attention A matrices and
    o: float = 1.0                    # the output matrix, stored times this
    down: float = 1.0                 # gates
    fg: float = 1.0
    router: float = 1.0
    exp_act: float = 1.0              # what the activations carry on top of the true ones


def f16s(a, s):
    b = (np.asarray(a, F32) * F32(s)).astype(F16)
    assert np.isfinite(b).all(), "a weight leaves the range of f16"
    return b


# ---- attention columns ----
def column(j):
    """(KV head, slice or None, c) of cell column j: 4 x 4 slice columns, the 4 softmax columns, 4 x 4 slice columns"""
    g, u = divmod(j, GROUP)
    if 16 <= u < 20: return g, None, u - 16
    u = u if u < 16 else u - 4
    return g, u // 4, u % 4


def attention_columns(L: Attention, W):
    """outputs [W][32][D] and inputs [W][12][D] of the columns, true values (docs/design.md section 6)"""
    D = L.o.shape[0]
    out, ins = np.zeros((W, OUT, D), F32), np.zeros((W, INS, D), F32)
    for j in range(W):
        g, s, c = column(j)
        if (g + 1) * 128 > L.k.shape[0]: continue                                              # (tests may have columns beyond the KV heads)
        if s is None:
            if c < 3:
                h = 3 * g + c
                out[j, 0:16] = L.rel[16 * h:16 * h + 16]; out[j, 16] = L.sink[h]
            elif L.full: out[j, 24:28] = L.kdyn[4 * g:4 * g + 4]; out[j, 28:32] = L.vdyn[4 * g:4 * g + 4]
            continue
        d = 16 * s + 4 * c
        for h in range(3):
            a = 128 * (3 * g + h) + d
            out[j, 4 * h:4 * h + 4] = L.q[a:a + 4]; out[j, 12 + 4 * h:16 + 4 * h] = L.gate[a:a + 4]
            ins[j, 4 * h:4 * h + 4] = L.o[:, a:a + 4].T
        a = 128 * g + d
        out[j, 24:28] = L.k[a:a + 4]; out[j, 28:32] = L.v[a:a + 4]
    return out, ins


# ---- cells ----
def expert_words(L: Experts, W, H):
    """[H][W][experts (AS + BS)] u16: A slices of all experts, then B slices"""
    E = Nvfp4 if L.fmt == 4 else Mxfp8
    n = L.w13["c"].shape[0]
    a, b = E.slices_a(L.w13, W, H), E.slices_b(L.w2, W, H)                                     # [E][H][W][o][i]
    pa, pb = E.pack_a(a), E.pack_b(b)
    mv = lambda p: np.moveaxis(p, 0, 2).reshape(H, W, -1)
    assert pa.shape[0] == n
    return np.concatenate([mv(pa), mv(pb)], -1)


def attention_words(L: Attention, W, H, sc: Scales):
    out, ins = attention_columns(L, W)
    t = f16s(out, sc.att).reshape(W, OUT, H, X).transpose(2, 0, 3, 1)                           # [H][W][input][output]
    u = f16s(ins, sc.o).reshape(W, INS, H, X).transpose(2, 0, 1, 3)                             # [H][W][input][output row]
    return np.concatenate([t[..., :24].reshape(H, W, -1), t[..., 24:28].reshape(H, W, -1), t[..., 28:].reshape(H, W, -1), u.reshape(H, W, -1)], -1).view(U16)


def rank_words(plan, gates, sc: Scales):
    """gates: (Gate of q, k, v, experts) or None. [H][W][64]"""
    H, W, D = plan.H, plan.W, plan.D
    o = np.zeros((H, W, 64), F16)
    for j in range(W):
        g, r = plan.role(j)
        if g == 4 or gates[g] is None: continue
        G = gates[g]
        o[:, j, 0:16] = f16s(G.down[r, :D], sc.down).reshape(H, X); o[:, j, 16:32] = f16s(G.down[r, D:], sc.down).reshape(H, X)
        o[:, j, 32:48] = f16s(G.forget[:, r], sc.fg).reshape(H, X); o[:, j, 48:64] = f16s(G.gain[:, r], sc.fg).reshape(H, X)
    return o.view(U16)


def router_words(plan, L: Experts, sc: Scales):
    """[H][router columns][64]"""
    js = [j for j in range(plan.W) if plan.side(j)]
    o = [f16s(L.router[plan.router_experts(j):plan.router_experts(j) + 4], sc.router).reshape(4, plan.H, X).transpose(1, 2, 0).reshape(plan.H, -1) for j in js]
    return np.stack(o, 1).view(U16)


# ---- tables ----
def act_tables():
    """csl/act.csl: [gate 8192 | up 4096]: entry i of the gates belongs to c = -g in bin (i - 4096) / 256: 4 tanh(g / 4) sigmoid(g) / c;  ups: -25 tanh(v / 25) / v over [0, 128)"""
    c = (np.arange(8192) - 4096 + .5) / 256
    g = -c
    v = (np.arange(4096) + .5) / 32
    return np.concatenate([4 * np.tanh(g / 4) / (1 + np.exp(-g)) / c, -25 * np.tanh(v / 25) / v]).astype(F16)


def tables_csl():
    """csl/tables.csl: the tables as constants of the programs (a table from the host would be the largest upload of a small simulation)"""
    arr = lambda n, t: f"const {n} = [{len(t)}]u16{{\n" + "\n".join("  " + ", ".join(f"0x{v:04X}" for v in t.view(U16)[i:i + 32]) + "," for i in range(0, len(t), 32)) + "\n};\n"
    return ("// GENERATED by gen/pack.py tables_csl (python3 -m models.inkling2_mini.gen.pack). Do not edit. f16 bit patterns; what they are: gen/pack.py act_tables.\n"
            + arr("ACT", act_tables()))


# ---- constants of the stream PEs ----
def conv_constants(conv, scale):
    """[D][4] taps -> the 4 vectors c0 .. c3 of csl/stream.csl, with the input itself (tap 3), the scale 1 / sqrt(5) and the totals' own scale"""
    c = np.asarray(conv, np.float64).copy()
    c[:, 3] += 1.0
    return (c / np.sqrt(5.0) / scale).astype(F32).T


def stream_constants(plan, blocks, scs, last=None):
    """[H][words] f32; last: the query of the model's last mixing"""
    H, D, o = plan.H, plan.D, []
    z = np.zeros((3, D), F32)
    for L, sc in zip(blocks, scs):
        if isinstance(L, Attention): v = [L.norm, L.query, z if L.message is None else L.message, conv_constants(L.conv, sc.o)]
        else:
            E = Nvfp4 if L.fmt == 4 else Mxfp8
            v = [L.norm[None] * F32(XS), L.query[None], z[:1] if L.message is None else L.message[None], conv_constants(L.conv, sc.exp_act)]
        o += [np.asarray(x, F32).reshape(-1, H, X).transpose(1, 0, 2).reshape(H, -1) for x in v]
    o.append((np.zeros(D, F32) if last is None else np.asarray(last, F32)).reshape(H, X))
    return np.concatenate(o, 1)


def root_constants(blocks, scs):
    """per expert layer [bias 128 | f13 128 | f2 128] f32; f13 and f2 contain the scales of the formats and of the activations"""
    o = []
    for L, sc in zip(blocks, scs):
        if not isinstance(L, Experts): continue
        E = Nvfp4 if L.fmt == 4 else Mxfp8
        pad = lambda f: np.resize(np.asarray(f, F32), 128)                                      # (tests hold fewer experts: ids are taken modulo their number)
        o += [np.asarray(L.bias, F32), pad(L.f13) * F32(2.0 ** E.A_EXP / XS), pad(L.f2) * F32(2.0 ** E.B_EXP * sc.exp_act)]
    return np.concatenate(o) if o else np.zeros(0, F32)


def mid_constants(plan, blocks, scs):
    """[W][3 + 4 LM] f32"""
    sc = scs[0]
    o = np.zeros((plan.W, 3 + 4 * plan.LM), F32)
    o[:, :3] = [1 / sc.down, 1 / sc.down, 1 / (sc.router * XS)]
    for j in range(plan.W):
        if not plan.side(j) or not plan.LM: continue
        e = plan.router_experts(j)
        o[j, 3:] = np.concatenate([L.bias[e:e + 4] for L in blocks if isinstance(L, Experts)])
    return o


def mid_control(plan):
    """[W][4] u32: role of the rank, the router column's experts as tags"""
    o = np.zeros((plan.W, 8), U16)
    for j in range(plan.W):
        o[j, 0] = plan.role(j)[0]
        if plan.side(j): o[j, 2:6] = 127 - (plan.router_experts(j) + np.arange(4))
    return o.view(U32)


def region_data(plan, blocks, scs, last=None):
    """everything the host puts onto a region's PEs"""
    H, W = plan.H, plan.W
    ex = [L for L in blocks if isinstance(L, Experts)]
    at = [(L, s) for L, s in zip(blocks, scs) if isinstance(L, Attention)]
    head = np.zeros((H, W, 2), U16)
    head[..., 0] = [plan.role(j)[0] for j in range(W)]
    parts = [head] + [expert_words(L, W, H) for L in ex] + [attention_words(L, W, H, s) for L, s in at]
    if plan.gates:
        for i in range(max(len(ex), len(at))):
            g = (tuple(at[i][0].gates) if i < len(at) else (None,) * 3) + ((ex[i].gate,) if i < len(ex) else (None,))
            parts.append(rank_words(plan, g, scs[0]))
    cells = np.concatenate(parts, -1)
    rt_cols = [j for j in range(W) if plan.side(j)]
    rt = np.concatenate([cells[:, rt_cols]] + [router_words(plan, L, s) for L, s in zip(blocks, scs) if isinstance(L, Experts)], -1)
    return dict(cells=cells, rt=rt, rt_cols=np.array(rt_cols), stream=stream_constants(plan, blocks, scs, last), root=root_constants(blocks, scs), mid=mid_constants(plan, blocks, scs),
                role=mid_control(plan))


if __name__ == "__main__":
    from pathlib import Path
    (Path(__file__).resolve().parents[1] / "csl" / "tables.csl").write_text(tables_csl())
