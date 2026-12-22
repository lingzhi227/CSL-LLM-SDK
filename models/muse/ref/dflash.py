"""The official DFlash drafter of Muse Glimmer (5 layers, block of 16) in f32, from its GGUF: official/modeling_muse_glimmer_assistant.py and dflash_candidate_generator.py in numpy.

    d = Drafter(GGUFWeights("gguf/dflash-Q4_K_M.gguf", drafter=True), target_weights)
    c = d.context(features)                                    # features [P, 5, 6656] of positions 0..P-1: the target's hidden states after layers 1, 13, 25, 37, 49
    d.draft([(c, P, anchor)])                                  # [1, 15] token ids for positions P+1..P+15; the anchor is the token AT position P, not yet seen by the target

The context goes through one projection (fc, norm) and is K and V of every layer directly (it is never updated by the drafter), so it is computed once per accepted token.
A block is [anchor, mask, mask, ...], embedded WITHOUT the target's norm; its positions see each other in both directions and the context up to 2,048 back (inclusive);
mask i is the token at the mask's own position. The head is the target's lm_head on the drafter's own final norm.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np

from models.muse.ref.model import F32, rms, rope, rotate, silu, softmax


def config(path=Path(__file__).with_name("official") / "assistant_config.json"): return SimpleNamespace(**json.loads(Path(path).read_text()))
def f16(x): return np.asarray(x, np.float16).astype(F32)
def same(x): return x


class Context:
    """K and V of every layer for the positions 0..n-1 of one text"""

    def __init__(self): self.k, self.v = [], []


class Drafter:
    """rnd: what happens to every value between products (features, residuals, normed inputs, q, k, v, activations): nothing, or rounding to f16"""

    def __init__(self, weights, target, cfg=None, rnd=same):
        self.w, self.t, self.c, self.rnd = weights, target, cfg or config(), rnd

    def norm(self, x, name): return self.rnd(rms(x, self.c.rms_norm_eps) * self.w.scale(name))

    def kv(self, l, x, rot):
        a = f"layers.{l}.self_attn."
        k = self.norm(self.w.product(a + "k_proj.weight", x).reshape(x.shape[0], -1, self.c.head_dim), a + "k_norm.weight")
        return self.rnd(rotate(k, *rot)), self.rnd(self.w.product(a + "v_proj.weight", x).reshape(x.shape[0], -1, self.c.head_dim))

    def rot(self, pos): return rope(self.c.rope_parameters["rope_theta"], self.c.head_dim, pos)

    def context(self, features, start=0, chunk=2048) -> Context:
        """features [P, layers, hidden] of the positions start..start+P-1"""
        out = Context()
        parts = []
        for i in range(0, len(features), chunk):
            f = self.rnd(features[i:i + chunk]).reshape(-1, features.shape[1] * features.shape[2])
            x = self.norm(self.w.product("encoder.fc.weight", f), "encoder.output_norm_enc.weight")
            rot = self.rot(np.arange(start + i, start + i + len(f)))
            parts.append([self.kv(l, x, rot) for l in range(self.c.num_hidden_layers)])
        for l in range(self.c.num_hidden_layers):
            out.k.append(np.concatenate([p[l][0] for p in parts]))
            out.v.append(np.concatenate([p[l][1] for p in parts]))
        return out

    def hidden(self, jobs: List[Tuple[Context, int, int]], block: Optional[int] = None, gap=None) -> np.ndarray:
        """final hidden states [jobs, block, hidden] of blocks (context, position P, anchor). Not official, for experiments: gap[i]: the newest gap[i] positions before P are missing from the
        context; an anchor can be a list, the known tokens from position P on, and the masks follow them"""
        c, n = self.c, block or self.c.block_size
        assert n <= c.sliding_window
        ids = np.full((len(jobs), n), c.mask_token_id)
        for row, (_, _, a) in zip(ids, jobs): row[:np.size(a)] = a
        uniq, back = np.unique(ids, return_inverse=True)
        h = self.rnd(self.t.embedding(uniq)[back.reshape(-1)])
        rot = self.rot(np.concatenate([np.arange(P, P + n) for _, P, _ in jobs]))
        per = c.num_attention_heads // c.num_key_value_heads
        for l in range(c.num_hidden_layers):
            p = f"layers.{l}."
            a = p + "self_attn."
            x = self.norm(h, p + "input_layernorm.weight")
            q = self.rnd(rotate(self.norm(self.w.product(a + "q_proj.weight", x).reshape(len(h), -1, c.head_dim), a + "q_norm.weight"), *rot))
            k, v = self.kv(l, x, rot)
            o = np.empty_like(q)
            for j, (ctx, P, _) in enumerate(jobs):
                r, lo, hi = slice(j * n, (j + 1) * n), max(0, P - c.sliding_window), P - (gap[j] if gap is not None else 0)
                far = np.arange(lo, hi)[None] < np.arange(P, P + n)[:, None] - c.sliding_window       # out of the window of the block's later positions
                for g in range(c.num_key_value_heads):
                    hs = slice(per * g, per * (g + 1))
                    z = q[r, hs].reshape(-1, c.head_dim) @ np.concatenate((ctx.k[l][lo:hi, g], k[r, g])).T
                    z *= F32(c.head_dim ** -0.5)
                    if far.any(): z.reshape(n, per, -1)[..., :hi - lo][np.broadcast_to(far[:, None], (n, per, hi - lo))] = -np.inf
                    o[r, hs] = (softmax(z) @ np.concatenate((ctx.v[l][lo:hi, g], v[r, g]))).reshape(n, per, -1)
            h = self.rnd(h + self.w.product(a + "o_proj.weight", self.rnd(o).reshape(len(h), -1)))
            x = self.norm(h, p + "post_attention_layernorm.weight")
            act = self.rnd(self.rnd(silu(self.w.product(p + "mlp.gate_proj.weight", x))) * self.w.product(p + "mlp.up_proj.weight", x))
            h = self.rnd(h + self.w.product(p + "mlp.down_proj.weight", act))
        return self.norm(h, "norm.weight").reshape(len(jobs), n, -1)

    def draft(self, jobs, block=None, gap=None) -> np.ndarray:
        """greedy drafts [jobs, block - 1]"""
        h = self.hidden(jobs, block, gap)[:, 1:]
        return self.t.product("lm_head.weight", h.reshape(-1, h.shape[-1])).argmax(-1).reshape(h.shape[0], -1)
