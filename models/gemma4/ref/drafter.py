"""Google's drafter for Gemma 4 26B-A4B (gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant), exact: f32 on the checkpoint's BF16 weights.

Written after transformers' modeling_gemma4_assistant.py and SinglePositionMultiTokenCandidateGenerator. Four layers of 1,024 values, three with window attention and one with full attention, each with a
feed-forward block of 8,192. It has no keys and values of its own: its queries read those of the target's last window layer (28) and last full layer (29).

A chain of guesses starts from a token whose successor is wanted. All its steps stay at that token's position p and see the target's keys and values of the positions before p.
    step 1   input: the token's embedding (the target's, scaled) and the target's hidden vector at p - 1 after its last norm, from which the token was chosen
    step k   input: the embedding of guess k - 1 and the drafter's own output of step k - 1 (post_projection)
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.config import G                                       # noqa: E402
from models.gemma4.ref.model import Model, gelu, rope, rotate            # noqa: E402

LAST = {False: 28, True: 29}                                             # the target's layers whose keys and values it reads, by "full attention?"
FULL = (False, False, False, True)


def tensors(path, dev):
    """The checkpoint's tensors as f32"""
    raw = np.memmap(path, np.uint8, "r")
    n = struct.unpack("<Q", raw[:8].tobytes())[0]
    out = {}
    for k, t in json.loads(raw[8:8 + n].tobytes()).items():
        if k == "__metadata__": continue
        assert t["dtype"] == "BF16"
        a, b = t["data_offsets"]
        out[k] = torch.from_numpy(np.array(raw[8 + n + a:8 + n + b]).view(np.int16).reshape(t["shape"])).view(torch.bfloat16).to(dev).float()
    return out


def keys_values(m: Model, l, h, start=0):
    """The target's rotated keys and its values of layer l for its input h [T, hidden], as Model.attention makes them"""
    full, a = G.full(l), f"layers.{l}.self_attn."
    d, g = (G.full_head_dim, G.full_kv_heads) if full else (G.head_dim, G.kv_heads)
    x = m.norm(h, m.w.small(f"layers.{l}.input_layernorm.weight"))
    k = m.linear(a + "k_proj.weight", x).reshape(len(h), g, d)
    v = k if full else m.linear(a + "v_proj.weight", x).reshape(len(h), g, d)
    cos, sin = (y.to(m.dev) for y in rope(full, torch.arange(start, start + len(h))))
    return rotate(m.norm(k) * float(m.w.small(a + "k_norm.weight")[0]), cos, sin, m.rnd, full), m.norm(v)


class Drafter:
    def __init__(self, path, dev="cpu", half=False, noise=0.0):
        """half: weights, inputs and sums rounded to f16; noise: added to every sum, relative to the rms of its vector: what a cell's own f16 sums do"""
        self.t, self.dev, self.half, self.noise = tensors(path, dev), dev, half, noise
        if half: self.t = {k: v.half().float() for k, v in self.t.items()}

    def rnd(self, x):
        if self.half: x = x.half().float()
        return x + self.noise * x.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn_like(x) if self.noise else x

    def mul(self, x, name): return self.rnd(self.rnd(x) @ self.t[name].T)

    def norm(self, x, name): return x * Model.factor(x) * self.t[name]

    def step(self, e, h, pos, kv, far=None, near=None, start=0):
        """e, h [B, 2816]: embeddings and hidden vectors; pos [B]; kv {full?: (K, V) [positions, kv heads, d]}. Returns (logits [B, vocab], the next step's h).
        far, near: the full-attention layer, the window layers see only so many of the last positions; start: the position of kv's first entry"""
        t, B = self.t, len(e)
        x = self.mul(torch.cat((e, h), -1), "pre_projection.weight")
        for l, full in enumerate(FULL):
            p = f"model.layers.{l}."
            K, V = kv[full]
            g, d = K.shape[1:]
            q = self.mul(self.norm(x, p + "input_layernorm.weight"), p + "self_attn.q_proj.weight").reshape(B, G.heads, d)
            q = self.norm(q, p + "self_attn.q_norm.weight")
            q = rotate(q, *(y.to(self.dev) for y in rope(full, pos.cpu())), lambda y: y, full)
            col = torch.arange(start, start + len(K), device=self.dev)[None]
            ban = col >= pos[:, None]
            if not full: ban |= (col <= pos[:, None] - G.window) | (col < pos[:, None] - (near or G.window))
            elif far: ban |= col < pos[:, None] - far
            o, n = torch.empty(B, G.heads, d, device=self.dev), G.heads // g
            for i in range(g):
                s = torch.matmul(q[:, n * i:n * (i + 1)].transpose(0, 1), K[:, i].T).masked_fill_(ban[None], -float("inf"))
                o[:, n * i:n * (i + 1)] = torch.matmul(self.rnd(torch.softmax(s, -1)), V[:, i]).transpose(0, 1)
            x = x + self.norm(self.mul(o.reshape(B, -1), p + "self_attn.o_proj.weight"), p + "post_attention_layernorm.weight")
            y = self.norm(x, p + "pre_feedforward_layernorm.weight")
            y = self.mul(gelu(self.mul(y, p + "mlp.gate_proj.weight")) * self.mul(y, p + "mlp.up_proj.weight"), p + "mlp.down_proj.weight")
            x = (x + self.norm(y, p + "post_feedforward_layernorm.weight")) * t[p + "layer_scalar"]
        x = self.norm(x, "model.norm.weight")
        return self.mul(x, "model.embed_tokens.weight"), self.mul(x, "post_projection.weight")
