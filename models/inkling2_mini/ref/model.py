"""CPU reference of Inkling 2 Mini's text model: the published formulas, positions in chunks, with its own caches (docs/model.md describes the model in the same words).

num = "golden"    f32 everywhere, the checkpoint's exact weights: the yardstick of every comparison
num = "official"  the rounding points of the Hugging Face code run in BF16 (experts dequantised to BF16)
num = "engine"    the rounding points planned for the wafer, with options (ref/engine.py, a subclass)

A position goes through 48 layer applications (config.Config.APPS); application a has its own keys, values and convolution states, also where two applications share a layer's weights.
    r = Model(weights, "golden"); logits = r.forward([ids ...])        # logits of the chunk's positions
    r.back(n)                                                           # forget the last n positions
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..config import MINI, Config
from ..images import FIRST

BF = torch.bfloat16


class Weights:
    """Tensors of the model by the checkpoint's names. ck: checkpoint.Checkpoint, or anything with f32(name), has(name), expert(l, e, which)."""

    def __init__(self, ck, cfg: Config = MINI):
        self.ck, self.cfg, self._t = ck, cfg, {}
        self.vector = None                                      # (id) -> [D], what an image token (images.py) stands for

    def __call__(self, name):
        if name not in self._t: self._t[name] = torch.from_numpy(np.ascontiguousarray(self.ck.f32(name)))
        return self._t[name]

    def rows(self, name, ids):                                  # rows of a large table
        x = self.ck.raw(name)[np.asarray(ids)]
        return torch.from_numpy((x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else np.array(x, np.float32))

    def expert(self, l, e, which): return torch.from_numpy(self.ck.expert(l, e, which))


class Trace:
    """What tests and experiments want to see: call log(name, application, tensor) for everything named in `want`. A value that is made only to be seen comes as a function."""
    def __init__(self, want=()): self.want, self.got = set(want), {}

    def log(self, name, a, x):
        if name in self.want: self.got.setdefault((name, a), []).append((x() if callable(x) else x).detach().float().clone())

    def cat(self, name, a): return torch.cat(self.got[name, a])


def rms(x, eps): return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)


def clip(x, limit):
    """vectors longer than limit are shortened to it"""
    return x * (limit / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)


class Model:
    def __new__(cls, w, num="golden", *a, **k):
        if cls is Model and num == "engine":
            from .engine import Engine as cls
        return object.__new__(cls)

    def __init__(self, w: Weights, num="golden", trace: Trace | None = None):
        self.w, self.cfg, self.num, self.tr = w, w.cfg, num, trace or Trace()
        self.off = num == "official"
        self.t = 0                                              # positions so far
        n = len(self.cfg.APPS)
        self.k = [None] * n; self.v = [None] * n                # [KVH, positions, HD]; window applications keep the last EXT - 1 + a margin for back()
        self.first = [0] * n                                    # position of the first one kept
        self.conv = [{} for _ in range(n)]                      # name -> the last inputs of a convolution, [KCONV - 1 + margin, channels]
        self.margin = 64
        self.chosen = None                                      # the experts of the last forward, [application, position, TOPK]

    # ---- small parts ----
    def r(self, x): return x.to(BF).float() if self.off else x                  # a rounding point of the official chain

    def lin(self, x, name):                                                     # x W^T
        y = x @ self.w(name).T
        return self.r(y)

    def norm(self, x, name): return self.r(self.w(name) * rms(x, self.cfg.EPS))

    def taps(self, x, a, name):
        """x and its KCONV - 1 predecessors: [position, lag, channel], lag 0 = the position itself; keeps the state"""
        c, st = self.cfg, self.conv[a].get(name)
        if st is None: st = x.new_zeros(0, x.shape[-1])
        full = torch.cat([st, x])
        self.conv[a][name] = full[-(c.KCONV - 1 + self.margin):].clone()
        pad = torch.cat([x.new_zeros(c.KCONV - 1, x.shape[-1]), full])
        T, n = x.shape[0], pad.shape[0]
        return torch.stack([pad[n - T - g:n - g] for g in range(c.KCONV)], 1)

    def sconv(self, x, a, name, weight):
        """depthwise convolution over the positions plus the input, scaled"""
        w = self.w(weight).squeeze(1)                                           # [channel, tap], tap KCONV - 1 = the position itself
        return self.r(((self.taps(x, a, name) * w.flip(1).T).sum(1) + x) / math.sqrt(self.cfg.KCONV + 1))

    # ---- the residual states ----
    def mix(self, states, h, query):
        """states: normalised, finished blocks; h: the current sum. query [D] or [n, D]. -> softmax-weighted sum of the normalised states"""
        s = torch.stack([*states, rms(h, 1e-6)], 1)                             # [position, state, D]
        p = torch.softmax((s @ query.reshape(-1, self.cfg.D).T) / math.sqrt(self.cfg.D), 1)        # [position, state, query]
        u = torch.einsum("tsd,tsq->tqd", s, p)
        return u, p

    def gate(self, u, m, a, name, k, i):
        """message gate: (1 - f) u + g m, for u[:, k] and m[:, i]"""
        u, m = u[:, k], m[:, i]
        z = self.r(torch.cat([rms(u, 1e-6), rms(m, 1e-6)], -1) @ self.w(name + ".down_weight").T)
        self.tr.log("z", a, z)
        f, g = z @ self.w(name + ".forget_weight").T, z @ self.w(name + ".gain_weight").T
        self.tr.log("fg", a, lambda: torch.cat([f, g]))
        return (1 - torch.tanh(f)) * u + torch.tanh(g) * m

    # ---- attention ----
    def keys(self, x, a, l, which, full):
        """k or v of the chunk before the caches: [KVH, T, HD]"""
        c, n = self.cfg, f"layers.{l}.attn."
        y = self.lin(x, n + f"w{which}_dv.weight")
        if not full: y = self.sconv(y, a, which, n + f"{which}_sconv.weight")
        else:
            dyn = self.lin(x, n + f"{which}_sconv.weight_proj").view(-1, c.KVH, c.KCONV)                      # [T, head, lag]
            w = self.w(n + f"{which}_sconv.static_w").view(1, c.KCONV, c.KVH, c.HD) + dyn.permute(0, 2, 1)[..., None]
            y = self.r(((self.taps(y, a, which).view(-1, c.KCONV, c.KVH, c.HD) * w).sum(1).flatten(1) + y) / math.sqrt(2 * c.KCONV + 1))
        y = y.view(-1, c.KVH, c.HD)
        self.tr.log(which + "_conv", a, y)
        return self.r(clip(y, c.CLIP) if which == "k" else rms(y, c.EPS)).transpose(0, 1)

    def attention(self, xq, xk, xv, a, l):
        c, n, T = self.cfg, f"layers.{l}.attn.", xq.shape[0]
        full = l in c.GLOBAL
        pos = torch.arange(self.t, self.t + T)
        tau = 1 + c.LOG_ALPHA * torch.log(((pos + 1).float() / c.LOG_FLOOR).clamp(min=1)) if full else torch.ones(T)
        q = self.lin(xq, n + "wq_du.weight").view(T, c.QH, c.HD) * self.w(n + "q_l2_clip.scale")
        rel = self.lin(xq, n + "wr_du.weight").view(T, c.QH, c.DR) * self.w(n + "rel_l2_clip.scale")
        self.tr.log("q_raw", a, q); self.tr.log("rel_raw", a, rel)
        q, rel = self.r(clip(q, c.CLIP)), self.r(clip(rel, c.RCLIP))
        if full: q, rel = self.r(q * tau[:, None, None]), self.r(rel * tau[:, None, None])
        sink = self.lin(xq, n + "attn_sink_proj.weight")                                                      # [T, QH]
        k, v = self.keys(xk, a, l, "k", full), self.keys(xv, a, l, "v", full)
        if self.k[a] is not None: k, v = torch.cat([self.k[a], k], 1), torch.cat([self.v[a], v], 1)
        keep = k.shape[1] if full else min(k.shape[1], c.EXT - 1 + self.margin)
        first = self.first[a]                                                                                 # position of k[:, 0]
        self.k[a], self.v[a], self.first[a] = k[:, -keep:], v[:, -keep:], first + k.shape[1] - keep
        U = k.shape[1]
        dist = pos[:, None] - (first + torch.arange(U))[None]                                                 # [T, U]
        seen = dist >= 0 if full else (dist >= 0) & (dist < c.EXT)
        near = (dist >= 0) & (dist < c.EXT)
        table = self.r(rel @ self.w(n + "rel_logits_proj.proj"))                                              # [T, QH, EXT]
        bias = torch.where(near[:, None], table.gather(2, dist.clamp(0, c.EXT - 1)[:, None].expand(T, c.QH, U)), torch.zeros(()))
        g = c.QH // c.KVH
        s = torch.einsum("tgqd,gud->tgqu", q.view(T, c.KVH, g, c.HD), k) / math.sqrt(c.HD)
        s = self.r(self.r(s.reshape(T, c.QH, U)) + bias)
        self.tr.log("bias", a, bias)
        s = s.masked_fill(~seen[:, None], -torch.inf)
        self.tr.log("score", a, lambda: s.amax(-1)); self.tr.log("sink", a, sink); self.tr.log("l", a, lambda: torch.logsumexp(s, -1) / math.log(2))
        p = torch.softmax(torch.cat([s, sink[..., None]], -1), -1)[..., :-1]
        o = self.r(torch.einsum("tgqu,gud->tgqd", self.r(p).view(T, c.KVH, g, U), v).reshape(T, -1))
        g = self.lin(xq, n + "gate_attn.weight")
        self.tr.log("o_raw", a, o); self.tr.log("sigma", a, g)
        o = self.r(o * torch.sigmoid(g))
        self.tr.log("o", a, o)
        return self.lin(o, n + "wo_ud.weight")

    # ---- experts ----
    def _times(self, jobs, l, which):
        """[(expert, x)] -> x W^T for every expert's matrix"""
        ck = self.w.ck
        if hasattr(ck, "products"): return [self.r(torch.from_numpy(y)) for y in ck.products(l, which, [(e, x.numpy()) for e, x in jobs], self.off)]
        return [self.r(x @ self.r(self.w.expert(l, e, which)).T) for e, x in jobs]

    def experts(self, x, l, a):
        c, n = self.cfg, f"layers.{l}.mlp."
        z = x @ self.w(n + "gate.weight").T                                                                   # f32 in the official chain too
        s = torch.sigmoid(z)
        ids = torch.topk(s + self.w(n + "gate.bias"), c.TOPK, -1).indices
        p = s.gather(1, ids); p = p / (p.sum(-1, keepdim=True) + 1e-20) * c.ROUTE
        self.tr.log("router", a, z); self.tr.log("ids", a, ids); self.tr.log("p", a, p)
        self.chosen.append(ids)
        out = torch.zeros_like(x)
        used = [(e, *(ids == e).nonzero(as_tuple=True)) for e in ids.unique().tolist()]                       # (expert, its positions, its rank there)
        acts = []
        for (_, at, rank), gu in zip(used, self._times([(e, x[at]) for e, at, _ in used], l, "w13")):
            g, u = gu[:, 0::2], gu[:, 1::2]
            act = self.r(torch.tanh(g / c.GCAP) * c.GCAP * torch.sigmoid(g) * torch.tanh(u / c.UCAP) * c.UCAP)
            self.tr.log("gate_up", a, gu); self.tr.log("act", a, act); self.tr.log("act_p", a, lambda: act * p[at, rank, None])
            acts.append(act)
        for (_, at, rank), y in zip(used, self._times([(e, act) for (e, _, _), act in zip(used, acts)], l, "w2")): out.index_add_(0, at, y * p[at, rank, None])
        return self.r(out)

    # ---- one layer application ----
    def layer(self, a, l, h, states, messages):
        """h: the current block's sum; states: the finished blocks, normalised (a list, extended here at a block boundary). -> h"""
        h, x = self.before(a, l, h, states, messages)
        return self.behind(a, l, h, self.experts(x, l, a))

    def before(self, a, l, h, states, messages):
        """the layer up to its experts (ref/far.py runs these for many texts at once). -> h, the experts' input"""
        c, n = self.cfg, f"layers.{l}."
        full, boundary = l in c.GLOBAL, l % c.BLOCK == 0
        self.looped = messages is not None                                                                    # a later pass of the loop
        self.tr.log("h", a, h)
        if l == 0: u = h[:, None]                                                                             # the embedding itself, not normalised by the mixing
        else: u, p = self.mix(states, h, self.w(f"attn_res.attn_queries.{l - 1}")); self.tr.log("p_attn", a, p)
        uq, uk, uv = (u[:, 0], u[:, 1], u[:, 2]) if full else (u[:, 0],) * 3
        if messages is not None:
            m = messages(l)                                                                                   # [position, (q, k, v, mlp), D]
            uq, uk, uv = (self.gate(u, m, a, n + f"controllers.{s}", i if full else 0, i) for i, s in enumerate(("attn", "k", "v")))
        nq, nk, nv = (n + f"{s}_input_norm.weight" for s in "qkv") if full else (n + "attn_norm.weight",) * 3
        self.tr.log("x_att", a, lambda: torch.stack([self.w(nq) * uq, self.w(nk) * uk, self.w(nv) * uv]))
        o = self.attention(self.norm(uq, nq), self.norm(uk, nk), self.norm(uv, nv), a, l)
        self.tr.log("attn_total", a, o)
        o = self.sconv(o, a, "attn", n + "attn_sconv.weight")
        self.tr.log("attn_out", a, o)
        if boundary: states.append(rms(h, 1e-6)); h = o
        else: h = h + o
        self.tr.log("h_mid", a, h)
        u, p = self.mix(states, h, self.w(f"attn_res.mlp_queries.{l}")); self.tr.log("p_mlp", a, p)
        u = u[:, 0] if messages is None else self.gate(u, m, a, n + "controllers.mlp", 0, 3)
        self.tr.log("x_exp", a, lambda: self.w(n + "mlp_norm.weight") * u)
        return h, self.norm(u, n + "mlp_norm.weight")

    def behind(self, a, l, h, y):
        self.tr.log("mlp_total", a, y)
        y = self.sconv(y, a, "mlp", f"layers.{l}.mlp_sconv.weight")
        self.tr.log("mlp_out", a, y)
        return self.r(h + y)

    def message_source(self, blocks):
        """blocks: the normalised blocks the previous pass made. -> f(layer) = the messages for q, k, v, mlp"""
        c, s = self.cfg, torch.stack(blocks, 1)
        qs, kv = self.w("middle_cycle_cross_pass_queries"), self.w("middle_cycle_cross_pass_kv_queries")     # [2 i] q, [2 i + 1] mlp;  [2 i] k, [2 i + 1] v

        def f(l):
            i = l - c.LOOP0
            q = torch.stack([qs[2 * i], kv[2 * i], kv[2 * i + 1], qs[2 * i + 1]])
            p = torch.softmax((s @ q.T) / math.sqrt(c.D), 1)
            return torch.einsum("tsd,tsq->tqd", s, p)
        return f

    # ---- the model ----
    def embed(self, ids):
        """an image's vectors take the place of embeddings as they are: the norm of the embedding does not see them"""
        ids = np.asarray(ids)
        h = self.norm(self.w.rows("embed.weight", np.where(ids < FIRST, ids, 0)), "embed_norm.weight")
        at = np.nonzero(ids >= FIRST)[0]
        if len(at): h[torch.from_numpy(at).to(h.device)] = self.r(torch.as_tensor(np.stack([self.w.vector(int(t)) for t in ids[at]])).to(h))
        return h

    @torch.inference_mode()
    def hidden(self, ids):
        """final hidden vectors (after the last norm) of the next len(ids) positions"""
        c = self.cfg
        self.chosen = []
        h = self.embed(ids)
        states, messages, start = [], None, None
        for a, (l, p) in enumerate(c.APPS):
            if l == c.LOOP0:
                if p == 0: start = (h, list(states))
                else:                                           # the pass starts again from the state before the loop, with messages from the blocks of the pass before
                    messages = self.message_source([*states[len(start[1]) + 1:], rms(h, 1e-6)])
                    h, states = start[0], list(start[1])
            if l == c.LOOP1: messages = None
            h = self.layer(a, l, h, states, messages)
        self.t += len(ids)
        self.tr.log("h", len(c.APPS), h)
        u, p = self.mix(states, h, self.w("attn_res.output_query"))
        self.tr.log("p_out", 0, p)
        self.tr.log("x_head", 0, lambda: self.w("norm.weight") * u)
        self.chosen = torch.stack(self.chosen)
        return self.norm(u[:, 0], "norm.weight")

    @torch.inference_mode()
    def logits(self, x):
        """soft-capped logits of hidden vectors"""
        z = self.r(x @ self.head().T)
        self.tr.log("logits", 0, z)
        return torch.tanh(z / self.cfg.LCAP) * self.cfg.LCAP

    def head(self):
        if "head" not in self.w._t: self.w._t["head"] = torch.from_numpy(self.w.ck.f32("unembed.weight")[:self.cfg.TOKENS])
        return self.w._t["head"]

    def forward(self, ids): return self.logits(self.hidden(list(ids)))

    def back(self, n):
        if not n: return
        self.t -= n
        for a, (l, _) in enumerate(self.cfg.APPS):
            assert n <= self.margin
            self.k[a], self.v[a] = self.k[a][:, :-n], self.v[a][:, :-n]
            self.conv[a] = {k: x[:-n] for k, x in self.conv[a].items()}

    def generate(self, prompt, n, stop=(), chunk=256, on_token=None):
        """greedy: the prompt in chunks, then up to n tokens"""
        for i in range(0, len(prompt), chunk): x = self.hidden(prompt[i:i + chunk])
        out = []
        while True:
            t = int(self.logits(x[-1:])[0].argmax())
            out.append(t)
            if on_token: on_token(t)
            if len(out) == n or t in stop: return out
            x = self.hidden([t])
