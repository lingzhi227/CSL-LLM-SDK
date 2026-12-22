"""Yardstick for E1: the official BF16 checkpoint, once with every intermediate in f32 and once in the BF16 arithmetic of the official code (every module returns BF16, norms and softmax are f32 inside).

    python models/muse/experiments/E1-numerics/official_bf16.py GGUF BF16_DIR TRANSCRIPTS OUT --only chat,code      # after `emulate.py golden`; results where emulate.py table finds them

    official-f32          the checkpoint's weights in f32 against golden: what the quantisation changes
    official-bf16         the official arithmetic against golden: quantisation and arithmetic
    official-bf16-vs-f32  the official arithmetic against the same weights in f32: what BF16 arithmetic alone changes (compare with the wafer's `all`)
All texts go through the layers together, so every weight is converted once per run.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulate import compare, ids_of                                                                     # noqa: E402
from models.muse.ref.model import F32, ArrayWeights, GGUFWeights, Model, config, rms, rope, sigmoid, silu, softmax      # noqa: E402


def bf16(x):
    """f32 rounded to BF16, to nearest even"""
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(F32)


class Official(Model):
    """Model.layer with a rounding to BF16 wherever official/modeling_muse_glimmer.py in BF16 returns or combines BF16 tensors (eager attention)"""

    def product(self, name, x): return bf16(self.w.product(name, x))
    def normed(self, x, eps, w): return bf16(rms(x, eps) * w)

    def attend(self, l, s, q, k, v):
        c, T, n = self.c, q.shape[0], s.n
        local = c.layer_types[l] == "sliding_attention"
        s.k[l][n:n + T], s.v[l][n:n + T] = k, v
        g, per = c.num_key_value_heads, c.num_attention_heads // c.num_key_value_heads
        o = np.empty_like(q)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            lo, hi = max(0, n + t0 - c.sliding_window + 1) if local else 0, n + t1
            pos, col = np.arange(n + t0, hi)[:, None], np.arange(lo, hi)[None]
            ban = (col > pos) | (col <= pos - c.sliding_window) if local else col > pos
            for i in range(g):
                z = bf16(bf16(q[t0:t1, per * i:per * (i + 1)].reshape(-1, c.head_dim) @ s.k[l][lo:hi, i].T) * F32(c.head_dim ** -0.5))
                z.reshape(t1 - t0, per, -1)[np.broadcast_to(ban[:, None], (t1 - t0, per, hi - lo))] = -np.inf
                o[t0:t1, per * i:per * (i + 1)] = bf16(bf16(softmax(z)) @ s.v[l][lo:hi, i]).reshape(t1 - t0, per, -1)
        return o

    def layer(self, l, h, spans, rot):
        c, w, p = self.c, self.w, f"layers.{l}."
        a, R = p + "self_attn.", h.shape[0]
        x = self.normed(h, c.rms_norm_eps, w.scale(p + "input_layernorm.weight"))
        q, k, v = (self.product(a + f"{n}_proj.weight", x).reshape(R, -1, c.head_dim) for n in "qkv")
        q, k = bf16(bf16(rms(q, c.rms_norm_eps)) * w.qk_scale(l)), bf16(rms(k, c.rms_norm_eps))
        if c.layer_rope_theta[l]:
            co, si = bf16(rot[0])[:, None], bf16(rot[1])[:, None]
            H = c.head_dim // 2
            turn = lambda t: np.concatenate((bf16(bf16(t[..., :H] * co) - bf16(t[..., H:] * si)), bf16(bf16(t[..., H:] * co) + bf16(t[..., :H] * si))), -1)
            q, k = turn(q), turn(k)
        o = np.concatenate([self.attend(l, s, q[r0:r1], k[r0:r1], v[r0:r1]) for s, r0, r1 in spans]).reshape(R, -1)
        o = bf16(o * bf16(sigmoid(self.product(a + "gate_proj.weight", x))))
        h = bf16(h + self.normed(self.product(a + "o_proj.weight", o), c.post_norm_eps, w.scale(p + "post_attention_layernorm.weight")))
        x = self.normed(h, c.rms_norm_eps, w.scale(p + "pre_feedforward_layernorm.weight"))
        y = self.product(p + "mlp.down_proj.weight", bf16(bf16(silu(self.product(p + "mlp.gate_proj.weight", x))) * self.product(p + "mlp.up_proj.weight", x)))
        return bf16(h + self.normed(y, c.post_norm_eps, w.scale(p + "post_feedforward_layernorm.weight")))

    def embed(self, ids): return bf16(super().embed(ids))
    def logits(self, h):
        return bf16(self.product("lm_head.weight", self.normed(h, self.c.rms_norm_eps, self.w.scale("norm.weight"))) * F32(self.c.output_multiplier))


def main():
    ap = argparse.ArgumentParser()
    for n in ("gguf", "bf16", "transcripts", "out"): ap.add_argument(n)
    ap.add_argument("--only", required=True)
    a = ap.parse_args()
    cfg, out = config(), Path(a.out)
    W = ArrayWeights.bf16(a.bf16, cfg)
    names = a.only.split(",")
    texts = [ids_of(a.transcripts, n) for n in names]
    hidden = {}
    for kind, cls in (("f32", Model), ("bf16", Official)):
        t, m = time.time(), cls(W, cfg)
        mark = lambda l, h: print(f"{kind} layer {l}, {time.time() - t:.0f} s", flush=True) if l % 13 == 12 else None
        h = m.forward([(m.new(len(i)), i) for i, _ in texts], logits=None, on_layer=mark).hidden
        hidden[kind] = np.split(h, np.cumsum([len(i) for i, _ in texts])[:-1])
    get, head = W.get, W.get("lm_head.weight")                                             # converted once, it is used in many small pieces
    W.get = lambda n: head if n == "lm_head.weight" else get(n)
    gm, models = Model(GGUFWeights(a.gguf)), dict(f32=Model(W, cfg), bf16=Official(W, cfg))
    for j, name in enumerate(names):
        ids, p = texts[j]
        hg = np.load(out / "golden" / f"{name}.npy")
        res = {k: [] for k in ("official-f32", "official-bf16", "official-bf16-vs-f32")}
        for i in range(0, len(ids), 32):
            z = gm.logits(hg[i:i + 32])
            y = {k: models[k].logits(hidden[k][j][i:i + 32]) for k in models}
            for k, base, test in (("official-f32", z, y["f32"]), ("official-bf16", z, y["bf16"]), ("official-bf16-vs-f32", y["f32"], y["bf16"])): res[k].append(compare(base, test, cfg.final_logit_softcapping))
        for k, r in res.items():
            first, test, gap, loss, kl = (np.concatenate(x) for x in zip(*r))
            b, h = (hidden["f32"][j], hidden["bf16"][j]) if k.endswith("vs-f32") else (hg, hidden["f32" if k.endswith("f32") else "bf16"][j])
            (out / k).mkdir(exist_ok=True)
            np.savez(out / k / f"{name}.npz", golden=first, test=test, gap=gap, loss=loss, kl=kl, prompt=p, hidden_error=np.sqrt(((h - b) ** 2).mean(-1) / (b ** 2).mean(-1)), overflow="{}", score_max=0.0, scales="")
            print(f"{k} {name}: other first choice at {(first != test).sum()} of {len(ids)}, KL {kl.mean():.2e}", flush=True)


if __name__ == "__main__": main()
