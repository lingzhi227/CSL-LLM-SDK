"""The exact model ("golden"): the published formulas in f32 with the checkpoint's weights, one sequence at a time, with
a cache.

`Model.layer(l, h, st)` runs one layer on T positions, so a study can keep several chains side by side and read every
layer's weights once.
A `Weights` object decides what the weights are: the checkpoint's values, or a rounded form of them
(experiments/E1-precision).
"""
import ctypes
import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import C
from . import ngram
from .checkpoint import Checkpoint

D, HC = C.hidden, C.streams
SMALL = 1 << 28                                              # tensors below this size stay in memory


def kernel(name):
    """<name>.c of this directory as a shared library, built on first use (one per machine)"""
    src = Path(__file__).with_name(name + ".c")
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-ffast-math", "-shared", "-fPIC", str(src), "-lm"]
    so = Path.home() / ".cache" / f"qwen4-{name}-{hashlib.sha256(src.read_bytes() + ' '.join(cmd).encode()).hexdigest()[:12]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run([*cmd, "-o", str(tmp)], check=True)
        tmp.rename(so)
    return ctypes.CDLL(str(so))


def _limit(lib):
    """our kernels run on the system's OpenMP, which does not know torch.set_num_threads: without this they take every
    core of the machine"""
    lib.omp_set_num_threads(torch.get_num_threads())


_libs = [kernel("expert"), kernel("gdn")]
_expert = _libs[0].expert
_expert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p]
_gdn = _libs[1].gdn
_gdn.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7


class Weights:
    """f32 tensors by their checkpoint names; `expert` and `table` are the two big ones"""

    def __init__(self, root, keep=True):
        self.ck = root if isinstance(root, Checkpoint) else Checkpoint(root)
        self.keep, self._c = keep, {}
        self._shard = None

    def __call__(self, name):
        if name in self._c: return self._c[name]
        t = torch.from_numpy(self.ck.f32(name))
        # (the head is 2 GB, but every draft step needs it)
        if self.keep and (t.numel() < SMALL or name == "lm_head.weight"): self._c[name] = t
        return t

    def kv(self, x): return x
    def embed_rows(self, ids): return torch.from_numpy(self.ck.f32("embed_tokens.weight", ids))

    def expert(self, l, e):
        """gate [512, 2048], up [512, 2048], down [2048, 512]"""
        p = f"layers.{l}.mlp.experts." if l >= 0 else "mtp.layers.0.mlp.experts."
        gu = torch.from_numpy(self.ck.f32(p + "gate_up_proj", e))
        return gu[:C.expert_inter], gu[C.expert_inter:], torch.from_numpy(self.ck.f32(p + "down_proj", e))

    def expert_out(self, l, e, x):
        """down(silu(gate x) * up x) of one expert for x [n, 2048]; the BF16 weights are read where they are"""
        p = f"layers.{l}.mlp.experts." if l >= 0 else "mtp.layers.0.mlp.experts."
        gu, dn = self.ck.raw(p + "gate_up_proj")[e], self.ck.raw(p + "down_proj")[e]
        x = x.contiguous()
        y = torch.empty_like(x)
        _expert(gu.ctypes.data, dn.ctypes.data, C.expert_inter, D, len(x), x.numpy().ctypes.data, y.numpy().ctypes.data)
        return y

    def table(self, rows):
        """n-gram embedding rows [..., 128]"""
        if self._shard is None:
            self._shard = self.ck.raw(f"layers.{C.ple_layer}.ple.ple_embedding.ngram_embedding.shard_0.weight").shape[0]
        out = np.empty(rows.shape + (C.ple_head_dim,), np.float32)
        for i in np.ndindex(rows.shape):
            s, r = divmod(int(rows[i]), self._shard)
            out[i] = self.ck.f32(f"layers.{C.ple_layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight", r)
        return torch.from_numpy(out)


def rms(x, w=None, eps=C.norm_eps):
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if w is None else x * (1 + w)


_F = torch.arange(0, C.rotated, 2, dtype=torch.float32) / C.rotated
INV = 1.0 / (C.theta ** _F)


def rope(x, pos):
    """x [T, .., d], the first 64 dims rotate: pairs (i, i + 32). Text positions: the three axes of the published rope
    are equal."""
    a = pos.float()[:, None] * INV
    c, s = torch.cat([a.cos()] * 2, -1), torch.cat([a.sin()] * 2, -1)
    c, s = (v.view(v.shape[0], *[1] * (x.dim() - 2), -1) for v in (c, s))
    r, rest = x[..., :C.rotated], x[..., C.rotated:]
    half = C.rotated // 2
    return torch.cat([r * c + torch.cat([-r[..., half:], r[..., :half]], -1) * s, rest], -1)


class Model:
    def __init__(self, w: Weights, trace=None, select=None):
        """select: None, the exact top C.index_budget blocks; or a function (name prefix of the layer, scores [blocks])
          -> the chosen blocks, ascending (the wafer's pool: tests/gate_long.py)"""
        self.w, self.trace, self.select = w, trace, select
        for lib in _libs: _limit(lib)

    n_layers = C.layers

    def new_state(self): return dict(n=0, ids=[], layers=[dict() for _ in range(C.layers)])

    # -- residual streams: h [T, 4, 2048]
    def mix(self, p, h, inject=True):
        n = rms(h, self.w(p + "hc_norm.weight").view(HC, D))
        f = n.flatten(1)
        g = F.silu(F.linear(f, self.w(p + "input_mix_weight_down.weight")) / HC)
        g = torch.sigmoid(F.linear(g, self.w(p + "input_mix_weight_up.weight"))).view(-1, HC, D)
        x = (g * n).mean(1)
        return (x, 2 * torch.sigmoid(F.linear(f, self.w(p + "block_inject_weight.weight")) / HC)) if inject else x

    # -- n-gram embedding, before layer 1
    def ple(self, h, ids, st, state):
        p = f"layers.{C.ple_layer}.ple."
        e = self.w.table(ngram.rows(ids, state["ids"][:len(state["ids"]) - len(ids)])).flatten(1)
        k = rms(F.linear(e, self.w(p + "key_proj.weight")).view(-1, HC, D), self.w(p + "norm_key.weight").view(HC, D))
        v = F.linear(e, self.w(p + "value_proj.weight"))
        q = rms(h, self.w(p + "norm_query.weight").view(HC, D))
        g = (k * q).sum(-1, keepdim=True) / math.sqrt(D)
        g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
        gv = torch.sigmoid(g) * v[:, None]
        y = rms(gv, self.w(p + "norm_conv.weight").view(HC, D))
        past = st.get("ple", torch.zeros((C.ple_conv - 1) * C.ple_dilation, HC, D))
        full = torch.cat([past, y])
        st["ple"] = full[-past.shape[0]:]
        cw = self.w(p + "conv1d.weight").view(HC, D, C.ple_conv)
        T = y.shape[0]
        conv = sum(full[i * C.ple_dilation:i * C.ple_dilation + T] * cw[..., i] for i in range(C.ple_conv))
        return h + gv + F.silu(conv)

    # -- Gated DeltaNet
    def gdn(self, p, x, st):
        w, T = self.w, x.shape[0]
        K, V, d = C.gdn_k_heads, C.gdn_v_heads, C.gdn_dim
        qkv = F.linear(x, w(p + "in_proj_qkv.weight"))
        z = F.linear(x, w(p + "in_proj_z.weight")).view(T, V, d)
        b = torch.sigmoid(F.linear(x, w(p + "in_proj_b.weight")))
        a = F.linear(x, w(p + "in_proj_a.weight"))
        dec = torch.exp(-w(p + "A_log").exp() * F.softplus(a + w(p + "dt_bias")))
        past = st.get("conv", torch.zeros(C.gdn_conv - 1, qkv.shape[1]))
        full = torch.cat([past, qkv])
        st["conv"] = full[-(C.gdn_conv - 1):]
        cw = w(p + "conv1d.weight").view(-1, C.gdn_conv)
        c = F.silu(sum(full[i:i + T] * cw[:, i] for i in range(C.gdn_conv)))
        q, k, v = c.split([K * d, K * d, V * d], -1)
        q, k, v = q.view(T, K, d), k.view(T, K, d), v.view(T, V, d)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(d)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        q, k = q.repeat_interleave(V // K, 1), k.repeat_interleave(V // K, 1)
        S = st.get("S")
        S = torch.zeros(V, d, d) if S is None else S.clone()
        out = torch.empty(T, V, d)
        q, k, v, dec, b = (y.contiguous() for y in (q, k, v, dec, b))
        _gdn(T, V, d, *(y.numpy().ctypes.data for y in (q, k, v, dec, b, S, out)))
        st["S"] = S
        o = rms(out) * w(p + "norm.weight") * torch.sigmoid(z)
        return F.linear(o.reshape(T, -1), w(p + "out_proj.weight"))

    # -- sparse attention
    def qsa(self, p, x, st, n0):
        w, T, G = self.w, x.shape[0], C.index_block
        pos = torch.arange(n0, n0 + T)
        q, gate = F.linear(x, w(p + "q_proj.weight")).view(T, C.heads, 2 * C.head_dim).chunk(2, -1)
        q = rope(rms(q, w(p + "q_norm.weight")), pos)
        k = rope(rms(F.linear(x, w(p + "k_proj.weight")).view(T, C.kv_heads, C.head_dim), w(p + "k_norm.weight")), pos)
        v = F.linear(x, w(p + "v_proj.weight")).view(T, C.kv_heads, C.head_dim)
        k, v = w.kv(k), w.kv(v)                                                     # as they are stored
        K = st["K"] = torch.cat([st["K"], k]) if "K" in st else k
        V = st["V"] = torch.cat([st["V"], v]) if "V" in st else v
        # index: one key per complete block of 4 positions, rotated at the position of the block's first token
        iq, ik = F.linear(x, w(p + "indexer.index_qk_proj.weight")).split([C.index_heads * C.index_dim, C.index_dim],
            -1)
        iq = rope(rms(iq.view(T, C.index_heads, C.index_dim), w(p + "indexer.q_layernorm.weight")), pos)
        tail = torch.cat([st["tail"], ik]) if "tail" in st else ik
        nb = tail.shape[0] // G
        first = n0 - n0 % G
        blocks = rms(tail[:nb * G].view(nb, G, C.index_dim).mean(1), w(p + "indexer.k_layernorm.weight"))
        blocks = w.kv(rope(blocks, first + G * torch.arange(nb))) if nb else blocks
        B = st["B"] = torch.cat([st["B"], blocks]) if "B" in st else blocks
        st["tail"] = tail[nb * G:].clone()
        # all raw index keys: a cache can be cut back (experiments/E2-drafts)
        if "ik" in st or n0 == 0: st["ik"] = torch.cat([st["ik"], ik]) if "ik" in st else ik
        out = torch.empty(T, C.heads, C.head_dim)
        r = C.heads // C.kv_heads
        for t in range(T):
            n = n0 + t + 1
            full = n // G
            if full > C.index_budget:
                s = (B[:full] @ iq[t].T).relu().sum(-1)  # the published factor 1 / sqrt(128) does not change the order
                # equal scores (many are exactly 0): the older block wins, the published code's deterministic mode
                if self.select is None:
                    sel = s.sort(descending=True, stable=True).indices[:C.index_budget].sort().values
                else: sel = self.select(p, s)
                idx = torch.cat([(sel[:, None] * G + torch.arange(G)).flatten(), torch.arange(full * G, n)])
                Ks, Vs = K[idx], V[idx]
                if self.trace is not None: self.trace.setdefault("sel", {}).setdefault(p, []).append(sel)
            else:
                Ks, Vs = K[:n], V[:n]
            for g in range(C.kv_heads):
                a = torch.softmax(q[t, g * r:(g + 1) * r] @ Ks[:, g].T / math.sqrt(C.head_dim), -1)
                out[t, g * r:(g + 1) * r] = a @ Vs[:, g]
        return F.linear((out * torch.sigmoid(gate)).reshape(T, -1), w(p + "o_proj.weight"))

    # -- mixture of experts
    def moe(self, l, p, x):
        w = self.w
        z = F.linear(x, w(p + "gate.weight"))
        pr, ids = torch.softmax(z, -1).topk(C.top_k, -1)
        pr = pr / pr.sum(-1, keepdim=True)
        if self.trace is not None: self.trace.setdefault("experts", {})[l] = ids
        s = F.linear(F.silu(F.linear(x, w(p + "shared_expert.gate_proj.weight"))) * F.linear(x,
            w(p + "shared_expert.up_proj.weight")), w(p + "shared_expert.down_proj.weight"))
        y = torch.sigmoid(F.linear(x, w(p + "shared_expert_gate.weight"))) * s
        for e in ids.unique().tolist():
            t, r = torch.where(ids == e)
            y.index_add_(0, t, w.expert_out(l, e, x[t]) * pr[t, r, None])
        return y

    def block(self, p, sparse, h, st, n0):
        """mix and attention block of the layer with the name prefix p"""
        x, j = self.mix(p + "attn_hyper_connection.", h)
        o = self.qsa(p + "self_attn.", x, st, n0) if sparse else self.gdn(p + "linear_attn.", x, st)
        return h + o[:, None] * j[..., None]

    def first(self, l, h, st, ids=None, state=None, n0=0):
        """a layer up to its attention block (one sequence)"""
        if l == C.ple_layer: h = self.ple(h, ids, st, state)
        return self.block(f"layers.{l}.", C.sparse(l), h, st, n0)

    def second(self, l, h):
        """its mixture of experts; positions do not interact: those of several sequences may be joined.  l = -1: the
        drafting layer"""
        p = f"layers.{l}." if l >= 0 else "mtp.layers.0."
        x, j = self.mix(p + "mlp_hyper_connection.", h)
        return h + self.moe(l, p + "mlp.", x)[:, None] * j[..., None]

    def layer(self, l, h, st, ids=None, state=None, n0=0): return self.second(l, self.first(l, h, st, ids, state, n0))

    def draft(self, h, nxt, st, n0=0):
        """the official drafting layer (MTP). h [T, 4, 2048]: the residual streams after the last layer (before the
        final mixer), or this function's own first result; nxt: the T tokens that follow.
        Returns its residual streams and the logits of the token after the next. n0 = its positions so far (a cache
        of its own in st)."""
        y = self.second(-1, self.block("mtp.layers.0.", True, self.draft_in(h, nxt), st, n0))
        return y, F.linear(self.mix("mtp.hyper_connection_mixer.", y, inject=False), self.w("lm_head.weight"))

    def draft_in(self, h, nxt):
        """the norm of the streams is one for all 4 x 2,048 values: SGLang and vLLM have it so, llama.cpp normalises
        each stream by itself. On the model's own replies the second draft is right 104 of 196 times against 82 of
        195 (experiments/E2-drafts)"""
        w = self.w
        e = rms(w.embed_rows(np.asarray(nxt)), w("mtp.pre_fc_norm_embedding.weight"))
        return F.linear(e, w("mtp.fc_embedding.weight"))[:,
            None] + F.linear(rms(h.flatten(1), w("mtp.pre_fc_norm_hidden.weight")).view(-1, HC, D),
            w("mtp.fc_hidden.weight"))

    def embed(self, ids):
        e = self.w.embed_rows(np.asarray(ids))
        return e[:, None].expand(-1, HC, -1).clone()

    def head(self, h): return F.linear(self.mix("hyper_connection_mixer.", h, inject=False), self.w("lm_head.weight"))

    @torch.no_grad()
    def forward(self, ids, state=None, last_only=False):
        """logits [T, vocab] of the tokens `ids` that follow the state (changed in place)"""
        state = state if state is not None else self.new_state()
        n0 = state["n"]
        state["ids"] = state["ids"] + list(ids)
        h = self.embed(ids)
        for l in range(C.layers): h = self.layer(l, h, state["layers"][l], ids, state, n0)
        state["n"] = n0 + len(ids)
        return self.head(h[-1:] if last_only else h)
