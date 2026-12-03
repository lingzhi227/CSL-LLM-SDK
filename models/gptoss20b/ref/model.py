"""CPU reference of GPT-OSS-20B with a KV cache and three selectable numerics (torch; 45 GB of RAM, more for long contexts).

    official   OpenAI's torch code (gpt_oss/torch/model.py): BF16 tensors between operations, f32 accumulation inside a
               matrix product, one rounding to BF16 at its end.
    golden     the same formulas with every intermediate in f32. The yardstick: how far a chain is from golden is its
               own numerical error.
    engine     the rounding points planned for the wafer: f32 residual stream, the RMSNorm factor r applied after the
               matrix product (folded norm), f16 activations on the fabric, f32 sums, f16 softmax weights.

All three use the checkpoint's weights unchanged (MXFP4 decodes exactly to BF16). `Trace` collects what the
experiments need. A forward takes T new tokens on top of the cache, so it serves prefill, teacher forcing and
decoding.
"""
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import GPTOSS20B as C                        # noqa: E402
from ref.checkpoint import Checkpoint, FP4               # noqa: E402

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32


def bf16(x): return x.to(BF16).to(F32)                    # round to BF16, keep f32 storage
def f16(x): return x.to(F16).to(F32)


def _param(ck, name) -> torch.Tensor:
    raw = np.array(ck.tensor(name), copy=True)
    return torch.from_numpy(raw.view(np.int16)).view(BF16)


# byte -> two E2M1 values (low nibble first), as BF16
_PAIR = torch.from_numpy(np.stack([FP4[np.arange(256) & 15], FP4[np.arange(256) >> 4]], axis=1).copy()).to(BF16)


def _experts(ck, layer, which) -> torch.Tensor:
    """All 32 expert matrices decoded to BF16 (exact): [32, rows, 2880]."""
    p = f"model.layers.{layer}.mlp.experts.{which}"
    blocks, scales = ck.tensor(p + "_blocks"), ck.tensor(p + "_scales")
    E, R, B, _ = blocks.shape
    out = torch.empty((E, R, B * 32), dtype=BF16)
    for e in range(E):
        codes = torch.from_numpy(np.array(blocks[e], copy=True)).long()
        s = torch.from_numpy(np.ldexp(np.float32(1), np.asarray(scales[e]).astype(np.int32) - 127))
        out[e] = (_PAIR[codes].reshape(R, B, 32).float() * s[:, :, None]).to(BF16).reshape(R, B * 32)
    return out


@dataclass
class Layer:
    norm1: torch.Tensor
    qkv: torch.Tensor          # [5120, 2880]: 4096 q rows, 512 k, 512 v
    qkv_b: torch.Tensor
    o: torch.Tensor            # [2880, 4096]
    o_b: torch.Tensor
    sinks: torch.Tensor        # [64]
    norm2: torch.Tensor
    router: torch.Tensor       # [32, 2880]
    router_b: torch.Tensor
    gate_up: torch.Tensor      # [32, 5760, 2880], rows interleaved gate, up
    gate_up_b: torch.Tensor
    down: torch.Tensor         # [32, 2880, 2880]
    down_b: torch.Tensor


class Weights:
    """The checkpoint in memory, experts decoded to BF16 (~42 GB)."""

    def __init__(self, root, layers=range(C.layers), verbose=True):
        ck = Checkpoint(root)
        self.layers: Dict[int, Layer] = {}
        for l in layers:
            t = time.time()
            p = f"model.layers.{l}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers[l] = Layer(
                norm1=_param(ck, p + "input_layernorm.weight").float(),
                qkv=torch.cat([_param(ck, a + f"{x}_proj.weight") for x in "qkv"]),
                qkv_b=torch.cat([_param(ck, a + f"{x}_proj.bias") for x in "qkv"]).float(),
                o=_param(ck, a + "o_proj.weight"), o_b=_param(ck, a + "o_proj.bias").float(),
                sinks=_param(ck, a + "sinks").float(),
                norm2=_param(ck, p + "post_attention_layernorm.weight").float(),
                router=_param(ck, m + "router.weight"), router_b=_param(ck, m + "router.bias").float(),
                gate_up=_experts(ck, l, "gate_up_proj"),
                gate_up_b=_param(ck, m + "experts.gate_up_proj_bias").float(),
                down=_experts(ck, l, "down_proj"), down_b=_param(ck, m + "experts.down_proj_bias").float())
            if verbose:
                print(f"layer {l} loaded in {time.time() - t:.1f}s", flush=True)
        self.norm = _param(ck, "model.norm.weight").float()
        self.embed = _param(ck, "model.embed_tokens.weight")
        self.head = _param(ck, "lm_head.weight")


# The mid PE's SwiGLU (csl/mid.csl): fixed point with saturation, interpolated table, f16 arithmetic
_S = 32768.0 / 7.0
PRE = 6                                                            # gen/pack.PRE: keeps f16(h * scale) in range


def _glu_tab():
    from gen.pack import glu_table
    t = glu_table()
    f = lambda v: torch.from_numpy(v.astype(np.uint16).view(np.float16).astype(np.float32))
    return f(t & 0xFFFF), f(t >> 16)


_T0, _T1 = _glu_tab()


def engine_swiglu(g, u):
    """g, u: gate and up sums (f32, bias included) -> f16 activation."""
    q = lambda v: torch.clamp(torch.round(v * _S), -32768, 32767)
    qg, qu = q(g).to(torch.int32), q(u)
    i = (qg >> 6) + 512
    y = f16(f16(_T1[i] * (qg & 63).float()) + _T0[i])
    v = f16(f16(f16(qu) * (7.0 / 32768.0)) + 1.0)
    return f16(y * v)


def rope_tables(pos: torch.Tensor):
    """cos, sin [T, 32] in f32, as OpenAI's RotaryEmbedding computes them (YaRN, f32 angle)."""
    d, base = C.head_dim, C.rope_theta
    freq = base ** (torch.arange(0, d, 2, dtype=torch.float) / d)
    conc = 0.1 * math.log(C.rope_factor) + 1.0
    half = d / 2
    low = half * math.log(C.rope_original / (C.rope_beta_fast * 2 * math.pi)) / math.log(base)
    high = half * math.log(C.rope_original / (C.rope_beta_slow * 2 * math.pi)) / math.log(base)
    ramp = (torch.arange(half, dtype=F32) - low) / (high - low)
    mask = 1 - ramp.clamp(0, 1)
    inv = 1.0 / (C.rope_factor * freq) * (1 - mask) + 1.0 / freq * mask
    ang = pos.to(F32)[:, None] * inv[None]
    return ang.cos() * conc, ang.sin() * conc


def rotate(x, cos, sin, rnd):
    """x [T, n, 64]; pairs (d, d + 32). rnd = rounding applied after every product and sum."""
    c, s = rnd(cos)[:, None], rnd(sin)[:, None]
    a, b = x[..., :32], x[..., 32:]
    return torch.cat((rnd(rnd(a * c) - rnd(b * s)), rnd(rnd(b * c) + rnd(a * s))), dim=-1)


@dataclass
class Trace:
    """What a forward records (all optional, switched on by creating the lists)."""
    experts: List[torch.Tensor] = field(default_factory=list)      # per layer [T, 4] ids in rank order
    router: List[torch.Tensor] = field(default_factory=list)       # per layer [T, 32] logits
    hidden: List[torch.Tensor] = field(default_factory=list)       # per layer output [T, 2880] f32 (if keep_hidden)
    stats: Dict[str, List[float]] = field(default_factory=dict)    # ranges, per layer
    keep_hidden: bool = False

    def stat(self, key, value):
        self.stats.setdefault(key, []).append(float(value))


class Model:
    def __init__(self, weights: Weights, numerics: str = "golden"):
        assert numerics in ("official", "golden", "engine")
        self.w, self.numerics = weights, numerics
        self.reset()

    def reset(self):
        self.k: List[Optional[torch.Tensor]] = [None] * C.layers   # [P, 8, 64] f32 storage, rounded as the chain does
        self.v: List[Optional[torch.Tensor]] = [None] * C.layers
        self.n = 0

    def state(self):
        """The cache after the tokens seen so far; restore() brings it back (a long prompt is read once, not per experiment)."""
        return dict(numerics=self.numerics, n=self.n, k=self.k, v=self.v)

    def restore(self, s):
        assert s["numerics"] == self.numerics
        self.n, self.k, self.v = s["n"], list(s["k"]), list(s["v"])

    # ---- pieces -------------------------------------------------------------------------------------------------
    def _factor(self, h):
        return torch.rsqrt((h * h).mean(-1, keepdim=True) + C.norm_eps)

    def _norm(self, h, scale):
        """(activation sent to the matrix product, factor applied to its result)."""
        r = self._factor(h)
        if self.numerics == "engine":
            return f16(h * (scale * 2.0 ** -PRE)), r * 2.0 ** PRE    # folded norm: r multiplies the sums
        x = (h * r) * scale
        return (bf16(x) if self.numerics == "official" else x), None

    def _linear(self, w, x, r, b):
        """x [T, in], w [out, in] BF16 -> [T, out]."""
        y = self._product(w, x)
        if r is not None:
            y = y * r
        if b is not None:
            y = y + b
        return bf16(y) if self.numerics == "official" else y

    def _product(self, w, x):
        """x @ w.T with f32 accumulation. One position of the official chain uses torch's BF16 product directly (the
        result is rounded to BF16 there anyway), which avoids widening ~2.4 G weights per token."""
        if self.numerics == "official" and x.shape[0] == 1:
            return (w @ x[0].to(BF16)).float()[None]
        return x @ w.float().T

    # ---- attention ----------------------------------------------------------------------------------------------
    def attention(self, l, h, trace: Optional[Trace]):
        L, T, num = self.w.layers[l], h.shape[0], self.numerics
        x, r = self._norm(h, L.norm1)
        if trace is not None:
            trace.stat("attn_in_absmax", x.abs().max())
            trace.stat("norm_factor_min", self._factor(h).min())
            trace.stat("h_absmax", h.abs().max())
        y = self._linear(L.qkv, x, r, L.qkv_b)
        q = y[:, :4096].reshape(T, 64, 64)
        k = y[:, 4096:4608].reshape(T, 8, 64)
        v = y[:, 4608:].reshape(T, 8, 64)
        pos = torch.arange(self.n, self.n + T)
        cos, sin = rope_tables(pos)
        rnd = bf16 if num == "official" else (lambda t: t)
        q, k = rotate(q, cos, sin, rnd), rotate(k, cos, sin, rnd)
        if num == "engine":
            q, k, v = f16(q), f16(k), f16(v)
        if trace is not None:
            trace.stat("q_absmax", q.abs().max()); trace.stat("k_absmax", k.abs().max())
            trace.stat("v_absmax", v.abs().max())
        K = k if self.k[l] is None else torch.cat((self.k[l], k))
        V = v if self.v[l] is None else torch.cat((self.v[l], v))
        full = C.full_attention(l)
        if not full and K.shape[0] > C.window - 1 + T:               # a window layer never looks farther back
            K, V = K[-(C.window - 1 + T):].clone(), V[-(C.window - 1 + T):].clone()
        self.k[l], self.v[l] = K, V
        P = K.shape[0]
        # query t sees cached positions lo(t) .. t; the cache ends at the newest
        col = torch.arange(self.n + T - P, self.n + T)[None]
        o = torch.empty(T, 64, 64)
        smax, smin_gap = [], []
        for a in range(0, T, 128):                                   # queries, a few at a time: [8, 128, P] scores
            b = min(a + 128, T)
            Pb = P - (T - b)                                         # no query of the slice sees a position behind its last one
            banned = col[:, :Pb] > pos[a:b, None]
            if not full:
                banned |= col[:, :Pb] <= pos[a:b, None] - C.window
            for g in range(8):
                heads = slice(8 * g, 8 * g + 8)
                s = torch.matmul(q[a:b, heads].transpose(0, 1), K[:Pb, g].T)            # [8, b - a, Pb]
                s = bf16(bf16(s) * 0.125) if num == "official" else s.mul_(0.125)
                s.masked_fill_(banned[None], -float("inf"))
                sink = L.sinks[heads][:, None, None].expand(-1, b - a, 1)
                if trace is not None:
                    top = s.amax(-1)
                    smax.append((top - sink[..., 0]).max()); smin_gap.append((top - sink[..., 0]).min())
                m = torch.maximum(s.amax(-1, keepdim=True), sink)
                e = s.sub_(m).exp_()                                 # softmax with the sink, the largest term scaled to 1
                den = e.sum(-1, keepdim=True) + torch.exp(sink - m)
                if num == "engine":                                  # p' = p / p_max as f16, renormalised after the sum
                    p = f16(e * 32768.0) / 32768.0 / den
                else:
                    p = e.div_(den)
                    if num == "official":
                        p = bf16(p)
                o[a:b, heads] = torch.matmul(p, V[:Pb, g]).transpose(0, 1)
        o = bf16(o) if num == "official" else (f16(o) if num == "engine" else o)
        if trace is not None:
            trace.stat("score_minus_sink_max", max(smax)); trace.stat("score_minus_sink_min", min(smin_gap))
        y = self._linear(L.o, o.reshape(T, 4096), None, L.o_b)
        if trace is not None:
            trace.stat("o_absmax", o.abs().max())
        return bf16(h + y) if num == "official" else h + y

    # ---- mixture of experts -------------------------------------------------------------------------------------
    def moe(self, l, h, trace: Optional[Trace], force: Optional[torch.Tensor] = None):
        """force: [T, 4] expert ids to use instead of this chain's own choice (replay of another chain's routing)."""
        L, T, num = self.w.layers[l], h.shape[0], self.numerics
        x, r = self._norm(h, L.norm2)
        z = self._linear(L.router, x, r, L.router_b)                 # [T, 32]
        # rank order: value descending, lower expert id first on exact ties
        order = torch.sort(z, dim=-1, descending=True, stable=True).indices[:, :C.top_k]
        ids = order if force is None else force
        p = torch.softmax(z.gather(1, ids), dim=-1)
        if num == "official":
            p = bf16(p)
        if trace is not None:
            trace.experts.append(order.clone()); trace.router.append(z.clone())
            trace.stat("moe_in_absmax", x.abs().max())
        rank_out = torch.zeros(T, C.top_k, C.hidden) if num == "official" else None
        out = torch.zeros(T, C.hidden)
        act_max = 0.0
        for e in ids.unique().tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            if num == "official":                                    # einsum, then a separate BF16 bias add
                gu = bf16(bf16(self._product(L.gate_up[e], x[t])) + L.gate_up_b[e])
            else:
                gu = self._linear(L.gate_up[e], x[t], None if r is None else r[t], L.gate_up_b[e])
            if num == "engine":
                a = engine_swiglu(gu[:, 0::2], gu[:, 1::2])
            g = gu[:, 0::2].clamp(max=C.swiglu_limit)
            u = gu[:, 1::2].clamp(-C.swiglu_limit, C.swiglu_limit)
            if num == "official":
                a = bf16(bf16(g * bf16(torch.sigmoid(bf16(C.swiglu_alpha * g)))) * bf16(u + 1))
            elif num == "golden":
                a = g * torch.sigmoid(C.swiglu_alpha * g) * (u + 1)
            pe = p[t, k][:, None]
            if num == "engine":                                      # p folded into the activation before the B phase
                a = f16(a * f16(pe))
                y = a @ L.down[e].float().T + L.down_b[e] * pe
                out.index_add_(0, t, y)
            elif num == "official":
                y = bf16(self._product(L.down[e], a))
                rank_out[t, k] = bf16(y + L.down_b[e])
            else:
                out.index_add_(0, t, (a @ L.down[e].float().T + L.down_b[e]) * pe)
            act_max = max(act_max, float(a.abs().max()))
        if num == "official":
            out = bf16(torch.einsum("tkc,tk->tc", rank_out, p))
        if trace is not None:
            trace.stat("act_absmax", act_max)
        return bf16(h + out) if num == "official" else h + out

    # ---- the stack ----------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def forward(self, tokens, trace: Optional[Trace] = None, last_only=False, force=None, on_layer=None):
        """tokens: T ids after the cached ones. Returns logits [T, vocab] f32 (or the last position's only).
        force: per layer [T, 4] expert ids."""
        tok = torch.as_tensor(tokens, dtype=torch.long)
        h = self.w.embed[tok].float()
        for l in sorted(self.w.layers):
            h = self.attention(l, h, trace)
            h = self.moe(l, h, trace, None if force is None else force[l])
            if trace is not None and trace.keep_hidden:
                trace.hidden.append(h.clone())
            if on_layer:
                on_layer(l, h)
        self.n += len(tok)
        if last_only:
            h = h[-1:]
        x, r = self._norm(h, self.w.norm)
        out = []
        for i in range(0, x.shape[0], 256):                          # [T, vocab]
            y = x[i:i + 256] @ self.w.head.float().T
            if r is not None:
                y = y * r[i:i + 256]
            out.append(bf16(y) if self.numerics == "official" else y)
        return torch.cat(out)

    @torch.inference_mode()
    def generate(self, prompt, max_new, stop=C.eos, on_token=None):
        """Greedy decoding; returns the generated ids (the stop id included)."""
        logits = self.forward(prompt, last_only=True)
        out = []
        while True:
            t = int(logits[-1].argmax())
            out.append(t)
            if on_token:
                on_token(t)
            if t in stop or len(out) >= max_new:
                return out
            logits = self.forward([t], last_only=True)
