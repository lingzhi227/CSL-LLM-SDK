"""The checkpoint's layers as gen/pack.py records, whole or the corner that a small region can hold."""
from types import SimpleNamespace

import numpy as np

from ..config import MINI as M
from .formats import Nvfp4            # noqa: F401  (the records' formats)
from .pack import Attention, Experts, Gate, Scales
from .region import FG

F32 = np.float32
KINDS = ("attn", "k", "v", "mlp")


def _gate(ck, l, kind): return Gate(*(ck.f32(f"layers.{l}.controllers.{kind}.{s}_weight") for s in ("down", "forget", "gain")))


def experts(ck, l, which=slice(None)) -> Experts:
    """the expert block of layer l; which: the experts taken"""
    n = f"layers.{l}.mlp."
    nv = ck.is_nvfp4(l)

    def matrix(w):
        c, s = ck.raw(f"{n}experts.{w}_weight")[which], np.array(ck.raw(f"{n}experts.{w}_weight_scale")[which]).view(np.uint8)
        if nv: c = np.stack((c & 15, c >> 4), -1).reshape(*c.shape[:-1], -1)
        return dict(c=np.array(c).view(np.uint8), s=s)
    f = lambda w: (ck.raw(f"{n}experts.{w}_weight_amax")[which] / ck.raw(f"{n}experts.{w}_weight_outer_scale_denominator")[0]).astype(F32) if nv else np.ones(len(range(M.EXPERTS)[which]), F32)
    i = 2 * (l - M.LOOP0)
    return Experts(4 if nv else 8, matrix("w13"), matrix("w2"), f("w13"), f("w2"), ck.f32(n + "gate.weight"), ck.f32(n + "gate.bias"), ck.f32(f"layers.{l}.mlp_norm.weight"), ck.f32(f"attn_res.mlp_queries.{l}"),
                   ck.f32(f"layers.{l}.mlp_sconv.weight")[:, 0], ck.f32("middle_cycle_cross_pass_queries")[i + 1] if M.looped(l) else None, _gate(ck, l, "mlp") if M.looped(l) else None)


def attention(ck, l) -> Attention:
    n, full = f"layers.{l}.attn.", l in M.GLOBAL
    three = lambda a: a if full else np.repeat(a.reshape(1, M.D), 3, 0)
    nm = np.stack([ck.f32(f"layers.{l}.{s}_input_norm.weight") for s in "qkv"]) if full else ck.f32(f"layers.{l}.attn_norm.weight")
    query = three(ck.f32(f"attn_res.attn_queries.{l - 1}")) if l else np.zeros((3, M.D), F32)
    i = 2 * (l - M.LOOP0)
    msg = np.stack([ck.f32("middle_cycle_cross_pass_queries")[i], *ck.f32("middle_cycle_cross_pass_kv_queries")[i:i + 2]]) if M.looped(l) else None
    return Attention(ck.f32(n + "wq_du.weight") * ck.f32(n + "q_l2_clip.scale").reshape(-1, 1), ck.f32(n + "wk_dv.weight"), ck.f32(n + "wv_dv.weight"), ck.f32(n + "gate_attn.weight"), ck.f32(n + "wo_ud.weight"),
                     ck.f32(n + "wr_du.weight") * ck.f32(n + "rel_l2_clip.scale").reshape(-1, 1), ck.f32(n + "attn_sink_proj.weight"), three(nm), query, ck.f32(f"layers.{l}.attn_sconv.weight")[:, 0], full,
                     ck.f32(n + "k_sconv.weight_proj") if full else None, ck.f32(n + "v_sconv.weight_proj") if full else None, ck.f32(n + "k_sconv.static_w") if full else ck.f32(n + "k_sconv.weight")[:, 0],
                     ck.f32(n + "v_sconv.static_w") if full else ck.f32(n + "v_sconv.weight")[:, 0], ck.f32(n + "rel_logits_proj.proj"), msg, tuple(_gate(ck, l, k) for k in KINDS[:3]) if M.looped(l) else ())


def pool_record(ck, l):
    """what gen/pool_data.py needs of layer l's attention"""
    n, full = f"layers.{l}.attn.", l in M.GLOBAL
    taps = lambda w: ck.f32(n + f"{w}_sconv.static_w") if full else ck.f32(n + f"{w}_sconv.weight")[:, 0]
    return SimpleNamespace(full=full, kconv=taps("k"), vconv=taps("v"), table=ck.f32(n + "rel_logits_proj.proj"))


def corner(L, plan):
    """the part of a layer's record that a small region holds: the first hidden dims, channels, KV heads and ranks"""
    D, FF, KV, R = plan.D, 4 * plan.W, plan.W // 36, plan.rank_count()
    g = lambda G: G and Gate(np.concatenate([G.down[:R, :D], G.down[:R, M.D:M.D + D]], 1), G.forget[:D, :R], G.gain[:D, :R])
    if isinstance(L, Experts):
        b = 16 if L.fmt == 4 else 32
        w13 = dict(c=L.w13["c"][:, :2 * FF, :D], s=L.w13["s"][:, :2 * FF, :-(-D // b)]); w2 = dict(c=L.w2["c"][:, :D, :FF], s=L.w2["s"][:, :D, :-(-FF // b)])
        return Experts(L.fmt, w13, w2, L.f13, L.f2, L.router[:, :D], L.bias, L.norm[:D], L.query[:D], L.conv[:D], None if L.message is None else L.message[:D], g(L.gate))
    q, k, f = 384 * KV, 128 * KV, L.full
    return Attention(L.q[:q, :D], L.k[:k, :D], L.v[:k, :D], L.gate[:q, :D], L.o[:D, :q], L.rel[:48 * KV, :D], L.sink[:3 * KV, :D], L.norm[:, :D], L.query[:, :D], L.conv[:D], f, L.kdyn[:4 * KV, :D] if f else None,
                     L.vdyn[:4 * KV, :D] if f else None, L.kconv[:, :k] if f else L.kconv[:k], L.vconv[:, :k] if f else L.vconv[:k], L.table, None if L.message is None else L.message[:, :D], tuple(g(x) for x in L.gates))


def scales(l) -> Scales:
    """The powers of two of layer l. Measured over five transcripts and an 8,192-token text (experiments/E1-numerics): the matrices limit att, o, down, router (one step more would still fit); |F z|, |G z| <= 20;
    activations with their factor <= 7,020 (NVFP4) and 4,330 (MXFP8, whose factors are smaller) of f16's 65,504."""
    return Scales(att=2. ** 14, o=2. ** 14, down=2. ** 15, fg=FG, router=2. ** 14, exp_act=2. ** 8 if l < 20 else 2. ** 12)


def control(l, pass_dependent=True):
    """control words (csl/stream.csl) of layer l's attention and expert block"""
    J = -(-l // M.BLOCK)
    a = J | (8 if l in M.GLOBAL else 0) | (16 if l % M.BLOCK == 0 else 0) | (32 if l == M.LOOP0 else 0)
    m = l // M.BLOCK + 1 | (64 if l == M.LOOP1 - 1 else 0)
    return [a, m]


LAYERS = [tuple(range(2 * r, 2 * r + 2)) for r in range(10)] + [(l,) for l in range(20, 24)]          # of the regions (docs/design.md section 2)


def region(ck, layers, want=None):
    """blocks, scales, control words and the last mixing's query of a region that holds these layers; want(record): what to keep of it (a small region's corner)"""
    want = want or (lambda L: L)
    blocks, scs, ctl = [], [], []
    for l in layers: blocks += [want(attention(ck, l)), want(experts(ck, l))]; scs += [scales(l)] * 2; ctl += control(l)
    if layers[-1] == M.LAYERS - 1: ctl[-1] |= 128
    return blocks, scs, ctl, ck.f32("attn_res.output_query") if ctl[-1] & 128 else None
