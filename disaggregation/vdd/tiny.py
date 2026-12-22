"""A small hybrid language model in numpy with every kind of state, for tests without weights, GPU or wafer.

Layers: 'g' gated-delta-like recurrent mixer with a causal convolution, 'f' full attention, 'w' sliding-window attention; each with a small MLP.
The arithmetic is written once (`Model.step`) and reaches its state only through a memory object.  `Plain` keeps arrays (the GPU side);
`vdd.mockwafer.Paged` keeps the same values spread over "PEs".  KV is stored as f16, as GPT-OSS on the wafer does, so a state that arrives
unchanged must give bit-identical logits."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .state import State

F32, F16 = np.float32, np.float16


class Model:
    NAME, REVISION = "vdd-tiny", "seed"

    def __init__(self, layers: str = "gfwgf", vocab: int = 97, hidden: int = 32, window: int = 6, seed: int = 7):
        self.layers, self.vocab, self.hidden, self.window = layers, vocab, hidden, window
        self.revision = f"{self.REVISION}{seed}-{layers}"
        self.kvh, self.qh, self.hd = 2, 4, 8                                   # kv heads, query heads, head dim
        self.rh, self.dk, self.dv, self.taps = 2, 4, 6, 3                      # recurrent heads, key and value dims, convolution history
        r = np.random.default_rng(seed)
        w = lambda *s: (r.normal(size=s) / np.sqrt(s[-1])).astype(F32)
        self.emb = w(vocab, hidden) * F32(np.sqrt(hidden))
        self.head = w(vocab, hidden) * F32(3)
        self.p = []
        for k in layers:
            d = dict(up=w(2 * hidden, hidden), down=w(hidden, 2 * hidden))
            if k == "g":
                d.update(inp=w(self.rh * (2 * self.dk + self.dv) + 2 * self.rh, hidden), tap=r.normal(size=(self.taps + 1, 1)).astype(F32) * F32(0.4),
                         out=w(hidden, self.rh * self.dv))
            else:
                d.update(q=w(self.qh * self.hd, hidden) * F32(2), k=w(self.kvh * self.hd, hidden) * F32(2), v=w(self.kvh * self.hd, hidden),
                         o=w(hidden, self.qh * self.hd))
            self.p.append(d)
        self.freq = (100.0 ** (-np.arange(self.hd // 2) / (self.hd // 2))).astype(F32)

    def rot(self, x, t):
        a = F32(t) * self.freq
        c, s = np.cos(a), np.sin(a)
        u, v = x[..., :self.hd // 2], x[..., self.hd // 2:]
        return np.concatenate([u * c - v * s, v * c + u * s], -1)

    def step(self, token: int, t: int, mem) -> np.ndarray:
        """Feed `token` at position t; logits for position t + 1.  mem holds the state after t - 1 and is brought to t."""
        h = self.emb[token].copy()
        for l, kind in enumerate(self.layers):
            p = self.p[l]
            x = h / np.sqrt((h * h).mean() + F32(1e-6))
            if kind == "g":
                y = p["inp"] @ x
                hist = mem.get("conv", l)                                      # [taps, channels], oldest first
                y2 = (np.concatenate([hist, y[None]]) * p["tap"]).sum(0)
                mem.set("conv", l, np.concatenate([hist[1:], y[None]]))
                n = self.rh
                q, k, v, g = np.split(y2, np.cumsum([n * self.dk, n * self.dk, n * self.dv]))
                q, k, v = q.reshape(n, self.dk), k.reshape(n, self.dk), v.reshape(n, self.dv)
                k = k / np.sqrt((k * k).sum(-1, keepdims=True) + F32(1e-6))
                beta, decay = 1 / (1 + np.exp(-g[:n]))[:, None], 1 / (1 + np.exp(-g[n:] - 2))[:, None, None]
                S = mem.get("rnn", l) * decay
                pred = np.einsum("hkv,hk->hv", S, k)
                S = (S + np.einsum("hk,hv->hkv", k, (v - pred) * beta)).astype(F32)
                mem.set("rnn", l, S)
                h = h + p["out"] @ np.einsum("hkv,hk->hv", S, q).reshape(-1)
            else:
                q = self.rot((p["q"] @ x).reshape(self.qh, self.hd), t)
                k = self.rot((p["k"] @ x).reshape(self.kvh, self.hd), t).astype(F16)
                v = (p["v"] @ x).reshape(self.kvh, self.hd).astype(F16)
                mem.append(l, t, k, v)
                K, V = mem.read(l, t, t + 1 if kind == "f" else min(t + 1, self.window))      # [rows, kv heads, head dim], oldest first
                K, V = K.astype(F32), V.astype(F32)
                o = np.empty((self.qh, self.hd), F32)
                for j in range(self.qh):
                    g = j * self.kvh // self.qh
                    s = K[:, g] @ q[j] / F32(np.sqrt(self.hd))
                    e = np.exp(s - s.max())
                    o[j] = (e / e.sum()) @ V[:, g]
                h = h + p["o"] @ o.reshape(-1)
            x = h / np.sqrt((h * h).mean() + F32(1e-6))
            h = (h + p["down"] @ np.maximum(p["up"] @ x, 0)).astype(F32)
        x = h / np.sqrt((h * h).mean() + F32(1e-6))
        return self.head @ x


class Plain:
    """State as whole arrays."""

    def __init__(self, m: Model, capacity: int = 4096):
        self.m, self.n = m, 0
        self.fixed = {("rnn", l): np.zeros((m.rh, m.dk, m.dv), F32) for l, k in enumerate(m.layers) if k == "g"}
        self.fixed.update({("conv", l): np.zeros((m.taps, m.rh * (2 * m.dk + m.dv) + 2 * m.rh), F32) for l, k in enumerate(m.layers) if k == "g"})
        self.kv = {l: np.zeros((2, capacity, m.kvh, m.hd), F16) for l, k in enumerate(m.layers) if k != "g"}

    def get(self, kind, l): return self.fixed[kind, l]
    def set(self, kind, l, a): self.fixed[kind, l] = a
    def append(self, l, t, k, v): self.kv[l][0, t], self.kv[l][1, t] = k, v
    def read(self, l, t, rows): return self.kv[l][0, t + 1 - rows:t + 1], self.kv[l][1, t + 1 - rows:t + 1]


class Gpu:
    """The side that reads prompts.  It keeps its whole state, so that a later turn can send a delta."""

    def __init__(self, m: Model):
        self.m, self.mem, self.tokens = m, Plain(m), []

    def read(self, ids: Sequence[int]):
        for x in ids:
            logits = self.m.step(int(x), len(self.tokens), self.mem)
            self.tokens.append(int(x))
        return logits

    def generate(self, ids, n) -> Tuple[List[int], np.ndarray]:
        """Reference: the whole conversation on one side.  Returns tokens and the logits of every step."""
        out, ls = [], []
        logits = self.read(ids)
        while True:
            ls.append(logits)
            out.append(int(np.argmax(logits)))
            if len(out) == n:
                return out, np.array(ls)
            logits = self.read(out[-1:])

    def export(self) -> State:
        T, m, e = len(self.tokens), self.m, []
        for l, k in enumerate(m.layers):
            if k == "g":
                e += [("rnn", l, "f32", self.mem.get("rnn", l), 0), ("conv", l, "f32", self.mem.get("conv", l), 0)]
            else:
                a = 0 if k == "f" else max(0, T - (m.window - 1))               # the next step sees window - 1 old positions
                kk, kv = ("kv_k", "kv_v") if k == "f" else ("win_k", "win_v")
                e += [(kk, l, "f16", self.mem.kv[l][0, a:T].copy(), a), (kv, l, "f16", self.mem.kv[l][1, a:T].copy(), a)]
        return State.build(m.NAME, m.revision, "numpy-f32-kv16", self.tokens, e)
