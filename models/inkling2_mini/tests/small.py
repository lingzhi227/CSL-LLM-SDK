"""A small random model with the checkpoint's tensor names, for checks that need no weights."""
import numpy as np

from ..config import Config

SMALL = Config(D=48, QH=6, KVH=2, HD=8, DR=4, EXT=16, EXPERTS=8, TOPK=3, FF=12, RANK=5, VOCAB=50, TOKENS=45, LOG_FLOOR=8)


class RandomCheckpoint:
    """The scales are such that clips, caps and gates act on some values, and a rounding error does not grow to the size of the values on its way through 48 layers."""
    def __init__(self, c: Config, seed=0):
        self.c, self.seed = c, seed
        D, F, n = c.D, c.FF, {}
        n.update({"embed.weight": (c.VOCAB, D), "unembed.weight": (c.VOCAB, D), "embed_norm.weight": (D,), "norm.weight": (D,), "attn_res.output_query": (D,),
                  "middle_cycle_cross_pass_queries": (2 * (c.LOOP1 - c.LOOP0), D), "middle_cycle_cross_pass_kv_queries": (2 * (c.LOOP1 - c.LOOP0), D)})
        for l in range(c.LAYERS):
            p, a, full = f"layers.{l}.", f"layers.{l}.attn.", l in c.GLOBAL
            if l: n[f"attn_res.attn_queries.{l - 1}"] = (3, D) if full else (D,)
            n[f"attn_res.mlp_queries.{l}"] = (D,)
            n.update({a + "wq_du.weight": (c.QH * c.HD, D), a + "gate_attn.weight": (c.QH * c.HD, D), a + "wk_dv.weight": (c.KVH * c.HD, D), a + "wv_dv.weight": (c.KVH * c.HD, D),
                      a + "wr_du.weight": (c.QH * c.DR, D), a + "attn_sink_proj.weight": (c.QH, D), a + "wo_ud.weight": (D, c.QH * c.HD), a + "q_l2_clip.scale": (c.QH, c.HD),
                      a + "rel_l2_clip.scale": (c.QH, c.DR), a + "rel_logits_proj.proj": (c.DR, c.EXT), p + "attn_sconv.weight": (D, 1, c.KCONV), p + "mlp_sconv.weight": (D, 1, c.KCONV),
                      p + "mlp_norm.weight": (D,), p + "mlp.gate.weight": (c.EXPERTS, D), p + "mlp.gate.bias": (c.EXPERTS,)})
            for s in "kv":
                if full: n.update({a + f"{s}_sconv.static_w": (c.KCONV, c.KVH * c.HD), a + f"{s}_sconv.weight_proj": (c.KVH * c.KCONV, D)})
                else: n[a + f"{s}_sconv.weight"] = (c.KVH * c.HD, 1, c.KCONV)
            n.update({p + f"{s}_input_norm.weight": (D,) for s in "qkv"} if full else {p + "attn_norm.weight": (D,)})
            if c.looped(l):
                for s in ("attn", "k", "v", "mlp"): n.update({p + f"controllers.{s}.down_weight": (c.RANK, 2 * D), p + f"controllers.{s}.forget_weight": (D, c.RANK), p + f"controllers.{s}.gain_weight": (D, c.RANK)})
        self.shape = n

    def has(self, name): return name in self.shape

    def f32(self, name):
        s = self.shape[name]
        rng = np.random.default_rng([self.seed, *name.encode()])
        x = rng.standard_normal(s)
        if "norm.weight" in name or "scale" in name: x = 1 + .3 * x
        elif "conv" in name and "proj" not in name: x = .4 * x
        elif "queries" in name or "query" in name: x = 1.5 * x
        elif "controllers" in name: x = .15 * x
        elif name.endswith("gate.bias"): x = .1 * x
        elif "embed" in name: x = x
        else: x = x / np.sqrt(s[-1]) * (4 if "wq" in name or "wk" in name else 1)
        x = x.astype(np.float32)
        return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)                             # BF16 values

    def raw(self, name): return self.f32(name)

    def expert(self, l, e, which):
        rng = np.random.default_rng([self.seed, l, e, len(which)])
        s = (2 * self.c.FF, self.c.D) if which == "w13" else (self.c.D, self.c.FF)
        return (rng.standard_normal(s) / np.sqrt(s[1])).astype(np.float32)


class RandomDraft:
    """random weights under the names of mtp.safetensors"""
    def __init__(self, c, s):
        D, K, Q, n = c.D, c.KVH * c.HD, c.QH * c.HD, {}
        for l in range(s.LAYERS):
            p, a = f"layers.{l}.", f"layers.{l}.self_attn."
            n.update({p + t + ".weight": (D,) for t in ("dflare_norm", "input_layernorm", "post_attention_layernorm")}); n.update({a + t + ".weight": (c.HD,) for t in ("q_norm", "k_norm", "k_norm_ctx")})
            n.update({p + "mlp.gate_proj.weight": (s.FF, D), p + "mlp.up_proj.weight": (s.FF, D), p + "mlp.down_proj.weight": (D, s.FF), a + "q_proj.weight": (Q, D), a + "o_proj.weight": (D, Q)})
            n.update({a + t + ".weight": (K, D) for t in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx")})
        m = "markov_head."
        n.update({m + "dflare_norm.weight": (D,), m + "hidden_out.bias": (D,), m + "hidden_out.weight": (D, s.RANK), m + "markov_w1.weight": (c.VOCAB, s.RANK), m + "rnn_proj.bias": (3 * s.RANK,), m + "rnn_proj.weight": (3 * s.RANK, 2 * s.RANK + 2 * D),
                  "fuse_weight": (s.LAYERS + 1, len(s.TAPS) + 1), "mask_embed": (D,), "norm.weight": (D,)})
        self.shape = n

    def names(self): return list(self.shape)

    def f32(self, name):
        s = self.shape[name]; x = np.random.default_rng(list(name.encode())).standard_normal(s)
        x = 1 + .3 * x if "norm" in name else 2 * x / np.sqrt(s[-1]) if len(s) == 2 and "w1" not in name and "fuse" not in name else x
        return (x.astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)
