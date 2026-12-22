"""CPU reference of Muse Glimmer 30B's text model in numpy and qkern.c, every intermediate f32 (no torch; quantised codes stay in the page cache, 20 GB).

golden = the GGUF's weights, dequantised by ggml's formulas, with the formulas of official/modeling_muse_glimmer.py in f32. The yardstick of the wafer's token gate.

    w = GGUFWeights("gguf/KQuant-Dynamic-Q4_K_XL.gguf"); m = Model(w)
    s = m.new(4096); out = m.forward([(s, prompt_ids)], logits="last"); ids, values = top(out.logits)     # incremental: call again with [(s, [next])]
    out = m.forward([(m.new(len(text)), text)], logits="all", chunk=512)                                  # teacher forcing
Several sequences can go through one call: [(s0, ids0), (s1, ids1)]; their rows share the matrix products, which is what makes generation on a CPU bearable.

Logits are output_multiplier * lm_head(h). The official code then applies 20 tanh(x / 20), `cap` here: it is monotone, so no argmax depends on it.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.ref.checkpoint import Checkpoint                    # noqa: E402
from models.muse.ref.gguf import GGUF, gguf_names, rope_pairs        # noqa: E402

F32 = np.float32


def config(path=Path(__file__).with_name("official") / "config.json"):
    d = json.loads(Path(path).read_text())
    return SimpleNamespace(**d.get("text_config", d))


# ---- weights: product(name, x) -> x @ W^T in the official row order, scale(name) = what a norm multiplies by, embedding(ids) ------------------------------------------------
class GGUFWeights:
    """the golden weights; `drafter`: the DFlash file"""

    def __init__(self, path, drafter=False):
        self.g = GGUF(path)
        arch = self.g.meta["general.architecture"]
        self.heads = {"q": self.g.meta[f"{arch}.attention.head_count"], "k": self.g.meta[f"{arch}.attention.head_count_kv"]}
        self.names = gguf_names(drafter, self.g.meta[f"{arch}.block_count"])
        self.interleaved = not drafter                                    # the target's q and k rows are in llama.cpp's pair order, the drafter's are not (experiments/A1-acceptance)
        self._back = {}

    def _order(self, kind, rows):
        """official row -> GGUF row"""
        if kind not in self._back: self._back[kind] = np.argsort(rope_pairs(rows, self.heads[kind]))
        return self._back[kind]

    def product(self, name, x):
        y = self.g.product(self.names[name], x)
        for kind in "qk" if self.interleaved else "":
            if name.endswith(f"self_attn.{kind}_proj.weight"): y = y[:, self._order(kind, y.shape[1])]
        return y

    def scale(self, name): return self.g.vector(self.names[name])                     # the converter stored 1 + w already (tests/check_gguf.py)

    def qk_scale(self, l):
        q, k = self.g.vector(f"blk.{l}.attn_q_norm.weight"), self.g.vector(f"blk.{l}.attn_k_norm.weight")
        assert (q == q[0]).all() and (k == 1).all()
        return q[0]

    def embedding(self, ids): return np.concatenate([self.g.f32(self.names["embed_tokens.weight"], int(t), int(t) + 1) for t in ids])


class ArrayWeights:
    """f32 arrays under the official names (the tests' small random models), or the BF16 checkpoint"""

    def __init__(self, get, cfg): self.get, self.cfg = get, cfg

    @staticmethod
    def bf16(root, cfg):
        ck = Checkpoint(root)
        return ArrayWeights(ck.f32, cfg)

    def product(self, name, x): return x @ self.get(name).T
    def scale(self, name): return self.get(name) if name == "norm.weight" else 1 + self.get(name)
    def qk_scale(self, l): return F32(self.cfg.qk_scale_factor)
    def embedding(self, ids): return self.get("embed_tokens.weight")[np.asarray(ids)]


# ---- pieces -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def rms(x, eps): return x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + F32(eps)))
def sigmoid(x): return 1 / (1 + np.exp(-x))
def silu(x): return x * sigmoid(x)
def cap(z, c): return F32(c) * np.tanh(z / F32(c))


def softmax(s):
    s -= s.max(-1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(-1, keepdims=True)
    return s


def top(z, n=5) -> Tuple[np.ndarray, np.ndarray]:
    """ids and values of the n largest logits of every row, in order (equal values: the smaller id first, as argmax does)"""
    i = np.sort(np.argpartition(-z, n, -1)[:, :n], -1)
    v = np.take_along_axis(z, i, -1)
    o = np.argsort(-v, -1, kind="stable")
    return np.take_along_axis(i, o, -1), np.take_along_axis(v, o, -1)


def inv_freq(theta, d):
    """torch's f32 frequencies, bit for bit: a correctly rounded power, then an f32 division (numpy's f32 power differs in 13 of 64, 0.008 rad at position 131,071)"""
    return F32(1) / (float(theta) ** (np.arange(0, d, 2) / d)).astype(F32)


def rope(theta, d, pos):
    """cos, sin [positions, d / 2], f32 as the official code computes them"""
    a = np.asarray(pos, F32)[:, None] * inv_freq(theta, d)[None]
    return np.cos(a), np.sin(a)


def rotate(x, cos, sin):
    """x [T, heads, d]: the pairs are (i, i + d / 2)"""
    h = x.shape[-1] // 2
    a, b, c, s = x[..., :h], x[..., h:], cos[:, None], sin[:, None]
    return np.concatenate((a * c - b * s, b * c + a * s), -1)


class Seq:
    """K and V of one sequence, every position kept in every layer"""

    def __init__(self, cfg, cap):
        self.n, self.cap = 0, cap
        shape = (cap, cfg.num_key_value_heads, cfg.head_dim)
        self.k = [np.empty(shape, F32) for _ in range(cfg.num_hidden_layers)]
        self.v = [np.empty(shape, F32) for _ in range(cfg.num_hidden_layers)]


@dataclass
class Out:
    logits: Optional[np.ndarray]                      # [rows, vocab], rows of all sequences one after the other ("last": one per sequence)
    features: Optional[np.ndarray]                    # [rows, features, hidden]
    hidden: np.ndarray                                # [rows, hidden] after the last layer, before the final norm


class Model:
    def __init__(self, weights, cfg=None, layers=None):
        self.w, self.c = weights, cfg or config()
        self.layers = range(self.c.num_hidden_layers) if layers is None else layers

    def new(self, cap): return Seq(self.c, cap)

    def attend(self, l, s: Seq, q, k, v):
        """q [T, heads, d] of T new positions of one sequence; k, v [T, kv heads, d] are stored first"""
        c, T, n = self.c, q.shape[0], s.n
        local = c.layer_types[l] == "sliding_attention"
        s.k[l][n:n + T], s.v[l][n:n + T] = k, v
        g, per = c.num_key_value_heads, c.num_attention_heads // c.num_key_value_heads
        o = np.empty_like(q)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            lo = max(0, n + t0 - c.sliding_window + 1) if local else 0
            hi = n + t1
            pos, col = np.arange(n + t0, hi)[:, None], np.arange(lo, hi)[None]
            ban = col > pos
            if local: ban |= col <= pos - c.sliding_window
            for i in range(g):
                z = q[t0:t1, per * i:per * (i + 1)].reshape(-1, c.head_dim) @ s.k[l][lo:hi, i].T
                z *= F32(c.head_dim ** -0.5)
                if ban.any(): z.reshape(t1 - t0, per, -1)[np.broadcast_to(ban[:, None], (t1 - t0, per, hi - lo))] = -np.inf
                o[t0:t1, per * i:per * (i + 1)] = (softmax(z) @ s.v[l][lo:hi, i]).reshape(t1 - t0, per, -1)
        return o

    def layer(self, l, h, spans, rot):
        c, w, p = self.c, self.w, f"layers.{l}."
        a, R = p + "self_attn.", h.shape[0]
        x = rms(h, c.rms_norm_eps) * w.scale(p + "input_layernorm.weight")
        q = rms(w.product(a + "q_proj.weight", x).reshape(R, -1, c.head_dim), c.rms_norm_eps) * w.qk_scale(l)
        k = rms(w.product(a + "k_proj.weight", x).reshape(R, -1, c.head_dim), c.rms_norm_eps)
        v = w.product(a + "v_proj.weight", x).reshape(R, -1, c.head_dim)
        if c.layer_rope_theta[l]: q, k = rotate(q, *rot), rotate(k, *rot)
        o = np.concatenate([self.attend(l, s, q[r0:r1], k[r0:r1], v[r0:r1]) for s, r0, r1 in spans]).reshape(R, -1)
        o = o * sigmoid(w.product(a + "gate_proj.weight", x))
        h = h + rms(w.product(a + "o_proj.weight", o), c.post_norm_eps) * w.scale(p + "post_attention_layernorm.weight")
        x = rms(h, c.rms_norm_eps) * w.scale(p + "pre_feedforward_layernorm.weight")
        y = w.product(p + "mlp.down_proj.weight", silu(w.product(p + "mlp.gate_proj.weight", x)) * w.product(p + "mlp.up_proj.weight", x))
        return h + rms(y, c.post_norm_eps) * w.scale(p + "post_feedforward_layernorm.weight")

    def logits(self, h):
        return self.w.product("lm_head.weight", rms(h, self.c.rms_norm_eps) * self.w.scale("norm.weight")) * F32(self.c.output_multiplier)

    def embed(self, ids): return rms(self.w.embedding(ids), self.c.rms_norm_eps)

    def step(self, batch, features, on_layer=None):
        spans, r = [], 0
        for s, ids in batch:
            assert s.n + len(ids) <= s.cap
            spans.append((s, r, r + len(ids)))
            r += len(ids)
        h = self.embed([t for _, ids in batch for t in ids])
        theta = next((t for t in self.c.layer_rope_theta if t), 0)
        assert all(t in (0, theta) for t in self.c.layer_rope_theta)
        rot = rope(theta, self.c.head_dim, np.concatenate([np.arange(s.n, s.n + r1 - r0) for s, r0, r1 in spans])) if theta else None
        f = np.empty((r, len(features), h.shape[1]), F32) if len(features) else None
        for l in self.layers:
            h = self.layer(l, h, spans, rot)
            if l in features: f[:, list(features).index(l)] = h
            if on_layer: on_layer(l, h)
        for s, r0, r1 in spans: s.n += r1 - r0
        return h, f

    def forward(self, batch: List[Tuple[Seq, Sequence[int]]], logits="last", features=(), chunk=512, on_layer=None) -> Out:
        """logits: "last" (one row per sequence), "all" or None. A single long sequence is taken `chunk` positions at a time."""
        if len(batch) == 1 and len(batch[0][1]) > chunk:
            s, ids = batch[0]
            parts = [self.step([(s, ids[i:i + chunk])], features, on_layer) for i in range(0, len(ids), chunk)]
            h, f = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]) if len(features) else None
        else:
            h, f = self.step(batch, features, on_layer)
        if logits is None: return Out(None, f, h)
        ends = np.cumsum([len(ids) for _, ids in batch]) - 1
        return Out(self.logits(h[ends] if logits == "last" else h), f, h)
