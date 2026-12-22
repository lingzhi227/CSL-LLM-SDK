"""CPU reference of Gemma 4 26B-A4B with a KV cache and selectable numerics (torch and q4kern.c; 2 GB of RAM plus 15 GB of page cache).

    official   Hugging Face's forward (transformers 5.6.2, modeling_gemma4.py) in BF16: every module returns BF16, norms and softmax are f32 inside.
    golden     the same formulas with every intermediate in f32, on the checkpoint's BF16 weights. The yardstick of the token gate.
    grid       golden on the weights code * step (not rounded to BF16): what the 4-bit training defines. The checkpoint is this, rounded.
    engine     the arithmetic planned for the wafer (docs/design.md): weights code * step with f16 steps, f32 residual stream and sums, f16 on the fabric,
               norm factors applied after the products, f16 K and V, scores exponentiated without a maximum (they are bounded by 32).

Facts of this checkpoint that the engine uses (tests/check_facts.py): q_norm, k_norm and router.scale are constants in every layer.
"""
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.config import G                           # noqa: E402
from models.gemma4.ref.checkpoint import Checkpoint, Q4, Q4Gpu      # noqa: E402

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32


def bf16(x): return x.to(BF16).to(F32)
def f16(x): return x.to(F16).to(F32)
def same(x): return x


@dataclass
class Trace:
    """What a forward records."""
    experts: List[torch.Tensor] = field(default_factory=list)      # per layer [T, 8] ids in rank order
    router: List[torch.Tensor] = field(default_factory=list)       # per layer [T, 128] logits
    hidden: List[torch.Tensor] = field(default_factory=list)       # per layer output [T, 2816] (if keep_hidden)
    stats: Dict[str, List[float]] = field(default_factory=dict)    # ranges, per layer
    keep_hidden: bool = False
    ranges: bool = False

    def stat(self, key, value): self.stats.setdefault(key, []).append(float(value))


class Weights:
    """Norm vectors and the router from the checkpoint (or from a copy of those tensors alone, tests/small_checkpoint.py), everything quantized from its exact 4-bit form (15 GB, memory-mapped).
    dev: cpu (q4kern.c, every chain) or a GPU of torch (cuda, mps: golden and grid; plain f32 products, 20 times as fast on a laptop as on a busy server)."""

    def __init__(self, root, q4, layers=range(G.layers), dev="cpu"):
        self.ck, self.q4, self.dev = Checkpoint(root), Q4(q4) if dev == "cpu" else Q4Gpu(q4, dev), dev
        self.layers = list(layers)
        self._f32 = {}

    def small(self, name):
        if name not in self._f32: self._f32[name] = self.ck.tensor(name).float().to(self.dev)
        return self._f32[name]


def rope(full: bool, pos: torch.Tensor):
    """cos, sin [T, pairs] of the rotated pairs, f32 as the official code computes them"""
    if full:
        inv = 1.0 / (G.full_theta ** (torch.arange(0, G.full_rotated, 2, dtype=torch.int64).float() / G.full_head_dim))
    else:
        inv = 1.0 / (G.theta ** (torch.arange(0, G.head_dim, 2, dtype=torch.int64).float() / G.head_dim))
    a = pos.float()[:, None] * inv[None]
    return a.cos(), a.sin()


def rotate(x, cos, sin, rnd, full):
    """x [T, heads, d]; pairs (i, i + d / 2) for the first cos.shape[1] i, the others unchanged"""
    n, h = cos.shape[1], x.shape[-1] // 2
    c, s = rnd(cos)[:, None], rnd(sin)[:, None]
    a, b = x[..., :n], x[..., h:h + n]
    y = x.clone()
    y[..., :n] = rnd(rnd(a * c) - rnd(b * s))
    y[..., h:h + n] = rnd(rnd(b * c) + rnd(a * s))
    return y


def gelu(x): return torch.nn.functional.gelu(x, approximate="tanh")


class Model:
    def __init__(self, weights: Weights, numerics: str = "golden"):
        assert numerics in ("official", "golden", "grid", "engine")
        self.w, self.num = weights, numerics
        self.rnd, self.dev = bf16 if numerics == "official" else same, weights.dev
        assert self.dev == "cpu" or numerics in ("golden", "grid")
        self.eng = numerics == "engine"
        self.reset()

    def reset(self):
        self.k: List[Optional[torch.Tensor]] = [None] * G.layers   # [P, kv heads, d]
        self.v: List[Optional[torch.Tensor]] = [None] * G.layers
        self.n = 0

    def state(self): return dict(numerics=self.num, n=self.n, k=[x.cpu() for x in self.k], v=[x.cpu() for x in self.v])
    def restore(self, s):
        assert s["numerics"] == self.num
        self.n, self.k, self.v = s["n"], [x.to(self.dev) for x in s["k"]], [x.to(self.dev) for x in s["v"]]

    def wait(self):
        """a GPU: its temporaries are free when it has worked them off"""
        if self.dev == "cpu": return
        lib = torch.mps if self.dev == "mps" else torch.cuda
        lib.synchronize()
        if self.dev == "mps" and lib.driver_allocated_memory() - lib.current_allocated_memory() > 2 << 30: lib.empty_cache()

    # ---- pieces -------------------------------------------------------------------------------------------------
    @staticmethod
    def factor(x): return torch.rsqrt((x * x).mean(-1, keepdim=True) + G.norm_eps)

    def norm(self, x, w=None):
        """RMS norm with the factor applied at once"""
        y = x * self.factor(x)
        if w is not None: y = y * w
        return self.rnd(y)

    def sent(self, h, w, tr=None, what=""):
        """engine: what goes to the cells, f16(h w 2^-PRE), and the factor for the sums"""
        x = h * w if w is not None else h
        if tr is not None and tr.ranges: tr.stat(what + "_absmax", x.abs().max()); tr.stat(what + "_rms", (x * x).mean(-1).sqrt().min())
        s = 2.0 ** -PRE[what]
        return f16(x * s), self.factor(h) / s

    def linear(self, name, x, r0=0, r1=None, b=False):
        """b: a B phase matrix, whose products the engine makes with f16(code step)"""
        return self.rnd(self.w.q4.product(name, x, "engine_b" if b and self.eng else self.num, r0, r1))

    # ---- attention ----------------------------------------------------------------------------------------------
    def attention(self, l, h, tr):
        T, full, p = h.shape[0], G.full(l), f"layers.{l}."
        a = p + "self_attn."
        nw = self.w.small(p + "input_layernorm.weight")
        if self.eng:
            x, r = self.sent(h, nw, tr, "attn")
        else:
            x, r = self.norm(h, nw), 1.0
        d, g = (G.full_head_dim, G.full_kv_heads) if full else (G.head_dim, G.kv_heads)
        q = (self.linear(a + "q_proj.weight", x) * r).reshape(T, G.heads, d)
        k = (self.linear(a + "k_proj.weight", x) * r).reshape(T, g, d)
        v = k if full else (self.linear(a + "v_proj.weight", x) * r).reshape(T, g, d)
        wq, wk = float(self.w.small(a + "q_norm.weight")[0]), float(self.w.small(a + "k_norm.weight")[0])
        if tr is not None and tr.ranges:
            for n, t in (("q", q), ("k", k), ("v", v)): tr.stat(n + "_rms_min", (t * t).mean(-1).sqrt().min()); tr.stat(n + "_rms_max", (t * t).mean(-1).sqrt().max())
        pos = torch.arange(self.n, self.n + T)
        cos, sin = (x.to(self.dev) for x in rope(full, pos))
        pos = pos.to(self.dev)
        q, k, v = self.rnd(self.norm(q) * wq) if not self.eng else self.norm(q), self.rnd(self.norm(k) * wk) if not self.eng else self.norm(k), self.norm(v)
        q, k = rotate(q, cos, sin, self.rnd, full), rotate(k, cos, sin, self.rnd, full)
        if self.eng: q, k, v = f16(q), f16(k), f16(v)              # unit rms; w_q w_k multiplies the scores
        K = k if self.k[l] is None else torch.cat((self.k[l], k))
        V = v if self.v[l] is None else torch.cat((self.v[l], v))
        if not full and K.shape[0] > G.window - 1 + T:             # a window layer never looks farther back
            K, V = K[-(G.window - 1 + T):].clone(), V[-(G.window - 1 + T):].clone()
        self.k[l], self.v[l] = (K, V) if full or self.dev == "cpu" else (K[-(G.window - 1):].clone(), V[-(G.window - 1):].clone())
        P = K.shape[0]
        col = torch.arange(self.n + T - P, self.n + T, device=self.dev)[None]
        o = torch.empty(T, G.heads, d, device=self.dev)
        hpg = G.heads // g
        smax = []
        for t0 in range(0, T, 128):
            t1 = min(t0 + 128, T)
            Pb = P - (T - t1) if self.dev == "cpu" else P                          # (a GPU keeps buffers per shape: always the same one, the mask does the rest)
            ban = col[:, :Pb] > pos[t0:t1, None]
            if not full: ban |= col[:, :Pb] <= pos[t0:t1, None] - G.window
            for i in range(g):
                hs = slice(hpg * i, hpg * (i + 1))
                s = torch.matmul(q[t0:t1, hs].transpose(0, 1), K[:Pb, i].T)             # [heads, queries, positions]
                s = s * (wq * wk) if self.eng else self.rnd(s)
                s.masked_fill_(ban[None], -float("inf"))
                if tr is not None and tr.ranges: smax.append((s.amax(-1).max(), s.amax(-1).min()))
                if self.eng:                                                           # exp without a common maximum; a page's weights are f16 at its own scale
                    e = s.exp()
                    den = e.sum(-1, keepdim=True)
                    top = torch.exp2(torch.floor(torch.log2(e.amax(-1, keepdim=True))))
                    pr = f16(e / top * 16384.0) / 16384.0 * (top / den)
                else:
                    pr = self.rnd(torch.softmax(s, -1))
                o[t0:t1, hs] = torch.matmul(pr, V[:Pb, i]).transpose(0, 1)
                self.wait()
        o = f16(o) if self.eng else self.rnd(o)
        if smax:
            tr.stat("score_max", max(x for x, _ in smax)); tr.stat("score_max_min", min(x for _, x in smax))
        y = self.linear(a + "o_proj.weight", o.reshape(T, -1), b=True)
        if tr is not None and tr.ranges: tr.stat("o_absmax", o.abs().max()); tr.stat("o_sum_rms_min", (y * y).mean(-1).sqrt().min())
        y = self.norm(y, self.w.small(p + "post_attention_layernorm.weight"))
        return self.rnd(h + y)

    # ---- dense MLP and experts side by side -----------------------------------------------------------------------
    def feed_forward(self, l, h, tr, force=None):
        T, num, p = h.shape[0], self.num, f"layers.{l}."
        # dense
        w1 = self.w.small(p + "pre_feedforward_layernorm.weight")
        x, r = self.sent(h, w1, tr, "dense") if self.eng else (self.norm(h, w1), 1.0)
        g = self.linear(p + "mlp.gate_proj.weight", x) * r
        u = self.linear(p + "mlp.up_proj.weight", x) * r
        if tr is not None and tr.ranges:
            for n, t in (("dense_gate", g), ("dense_up", u)): tr.stat(n + "_absmax", t.abs().max())
        act = self.rnd(self.rnd(gelu(g)) * u)
        dscale = 1.0
        if self.eng: act, dscale = f16(act * 2.0 ** -PRE["dense_act"]), 2.0 ** PRE["dense_act"]
        if tr is not None and tr.ranges: tr.stat("dense_act_absmax", act.abs().max() * dscale)
        y1 = self.linear(p + "mlp.down_proj.weight", act, b=True) * dscale
        # router: scale-free, so the choice does not depend on the norm factor
        pw, scale = self.w.small(p + "router.proj.weight"), float(self.w.small(p + "router.scale")[0]) * G.hidden ** -0.5
        if self.eng:
            xr, rr = self.sent(h, None, tr, "router")
            z = (xr @ pw.T) * (rr * scale)
        else:
            z = self.rnd(self.rnd(self.rnd(self.norm(h) * float(self.w.small(p + "router.scale")[0])) * G.hidden ** -0.5) @ pw.T)
        order = torch.sort(z, dim=-1, descending=True, stable=True).indices[:, :G.top_k]
        if num == "official": order = torch.topk(bf16(torch.softmax(z, -1)), G.top_k, dim=-1).indices      # as the official code: from the rounded probabilities
        ids = order if force is None else force
        pe = torch.softmax(z.gather(1, ids), -1)                   # = the softmax over all 128, renormalized over the chosen
        pes = self.w.small(p + "router.per_expert_scale")
        if num == "official":
            q = bf16(torch.softmax(z, -1))
            pe = q.gather(1, ids)
            pe = bf16(bf16(pe / bf16(pe.sum(-1, keepdim=True))) * pes[ids])
        else:
            pe = pe * pes[ids]
        if tr is not None:
            tr.experts.append(order.clone()); tr.router.append(z.clone())
            if tr.ranges: tr.stat("router_z_absmax", z.abs().max())
        # experts
        w2 = self.w.small(p + "pre_feedforward_layernorm_2.weight")
        x, r = self.sent(h, w2, tr, "moe") if self.eng else (self.norm(h, w2), None)
        pad = 0 if self.dev == "cpu" else 256                      # a GPU keeps buffers per shape: whole multiples of 256 tokens per expert, filled up with a row of zeros
        x, pe = (torch.cat((v, v.new_zeros(1, v.shape[1]))) if pad else v for v in (x, pe))
        y2 = torch.zeros(T + bool(pad), G.hidden, device=self.dev)
        gm = um = am = 0.0
        ic = ids.cpu()
        for e in ic.unique().tolist():
            t, k = (ic == e).nonzero(as_tuple=True)
            if pad: t, k = (torch.nn.functional.pad(v, (0, -len(v) % pad), value=f).to(self.dev) for v, f in ((t, T), (k, 0)))
            gu = self.linear(p + "experts.gate_up_proj", x[t], 2 * G.expert_inter * e, 2 * G.expert_inter * (e + 1))
            if r is not None: gu = gu * r[t]
            g, u = gu[:, :G.expert_inter], gu[:, G.expert_inter:]
            act = self.rnd(self.rnd(gelu(g)) * u)
            if tr is not None and tr.ranges: gm, um, am = max(gm, float(g.abs().max())), max(um, float(u.abs().max())), max(am, float(act.abs().max()))
            w = pe[t, k][:, None]
            if self.eng:                                           # the expert's weight is folded into the activations before they go out
                act = f16(act * w * 2.0 ** -PRE["moe_act"])
                y2.index_add_(0, t, self.linear(p + "experts.down_proj", act, G.hidden * e, G.hidden * (e + 1), b=True) * 2.0 ** PRE["moe_act"])
            else:
                y2.index_add_(0, t, self.rnd(self.linear(p + "experts.down_proj", act, G.hidden * e, G.hidden * (e + 1)) * w))
                if num == "official": y2 = bf16(y2)
        if tr is not None and tr.ranges:
            tr.stat("moe_gate_absmax", gm); tr.stat("moe_up_absmax", um); tr.stat("moe_act_absmax", am)
        y2 = y2[:T]
        # two post norms, the sum's post norm, the residual, the layer's constant
        y1 = self.norm(y1, self.w.small(p + "post_feedforward_layernorm_1.weight"))
        y2 = self.norm(y2, self.w.small(p + "post_feedforward_layernorm_2.weight"))
        y = self.norm(self.rnd(y1 + y2), self.w.small(p + "post_feedforward_layernorm.weight"))
        return self.rnd(self.rnd(h + y) * float(self.w.small(p + "layer_scalar")[0]))

    # ---- the stack ----------------------------------------------------------------------------------------------
    def embed(self, tokens):
        e = np.concatenate([self.w.q4.weight("embed_tokens.weight", "engine_b" if self.eng else self.num, int(t), int(t) + 1) for t in tokens])
        return self.rnd(torch.from_numpy(e).to(self.dev) * G.embed_scale)

    def logits(self, h):
        """before the soft cap, which is monotonic"""
        x, r = self.sent(h, self.w.small("norm.weight"), None, "head") if self.eng else (self.norm(h, self.w.small("norm.weight")), 1.0)
        return self.linear("embed_tokens.weight", x, b=True) * r

    @torch.inference_mode()
    def forward(self, tokens, tr: Optional[Trace] = None, last_only=False, force=None, on_layer=None, want_logits=True):
        """tokens: T ids after the cached ones. Logits [T, vocab] f32 (or the last position's)."""
        h = self.embed(tokens)
        for l in self.w.layers:
            h = self.attention(l, h, tr)
            h = self.feed_forward(l, h, tr, None if force is None else force[l])
            if tr is not None:
                if tr.keep_hidden: tr.hidden.append(h.clone())
                if tr.ranges: tr.stat("h_absmax", h.abs().max())
            if on_layer: on_layer(l, h)
        self.n += len(tokens)
        return self.logits(h[-1:] if last_only else h) if want_logits else h

    @torch.inference_mode()
    def generate(self, prompt, max_new, stop=G.eos, on_token=None):
        z = self.forward(prompt, last_only=True)
        out = []
        while True:
            t = int(z[-1].argmax())
            out.append(t)
            if on_token: on_token(t)
            if t in stop or len(out) >= max_new: return out
            z = self.forward([t], last_only=True)


# engine: powers of two that keep f16(h w) and the f16 activations in range (experiments/E1-numerics/ranges.py)
PRE = dict(attn=0, dense=0, moe=0, router=0, head=0, dense_act=0, moe_act=0)
