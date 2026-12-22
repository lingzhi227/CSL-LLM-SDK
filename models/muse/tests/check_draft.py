"""The drafter's twin (ref/draft_engine.py) against its reference in f32 (ref/dflash.py): a small random model, or the real one.

    python3 models/muse/tests/check_draft.py [--rounds 8] [--shape H=16,..]
Both get the same features and embeddings, round after round (context grows, blocks of changing length). Printed: relative error of the block's last hidden state, the drafts of both over the short vocabulary.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import draft_pack as dp                                              # noqa: E402
from models.muse.gen.draft import SMALL, DraftPlan                                        # noqa: E402
from models.muse.gen.draft_shape import DraftShape, places                                # noqa: E402
from models.muse.ref.dflash import Drafter                                                # noqa: E402
from models.muse.ref.draft_engine import Engine                                           # noqa: E402
from models.muse.tests.make_inputs import random_mat                                      # noqa: E402

F32 = np.float32


def random_model(s: DraftShape, seed=1, vocab=0) -> dp.Model:
    """weights with the sizes that keep the values of all layers near 1"""
    rng = np.random.default_rng(seed)

    def mat(outs, ins, bits, gain=1.0):
        m = random_mat(rng, outs, ins, bits)
        k = F32(gain / (np.sqrt(ins) * np.sqrt((m.f32(slice(0, 64)) ** 2).mean())))
        m.S = m.S * k
        if m.M is not None: m.M = m.M * k
        return m
    n = s.vocab
    vocab = vocab or n + n // 4
    wn = lambda k: np.exp(rng.normal(0, .3, k)).astype(F32)
    layer = lambda: dp.Layer(mat(s.FF, s.D, 4), mat(s.FF, s.D, 4), mat(s.D, s.FF, 6), mat(s.heads * s.hd, s.D, 4), mat(s.heads // s.group * s.hd, s.D, 4), mat(s.heads // s.group * s.hd, s.D, 6),
                             mat(s.D, s.heads * s.hd, 4), wn(s.D), wn(s.D), wn(s.hd), wn(s.hd))
    return dp.Model(mat(s.D, s.sources * s.D, 4), wn(s.D), [layer() for _ in range(s.NL)], wn(s.D), mat(n, s.D, 5, 12.0), np.sort(rng.choice(vocab, n, False)), rng.normal(0, .8, s.D).astype(F32), 0.75)


class Weights:
    """the model under the official names, for ref/dflash.Drafter"""

    def __init__(self, M: dp.Model):
        self.m = {"encoder.fc.weight": M.fc, "lm_head.weight": M.head}
        self.v = {"encoder.output_norm_enc.weight": M.n_enc, "norm.weight": M.n_out}
        for l, L in enumerate(M.layers):
            a, b = f"layers.{l}.self_attn.", f"layers.{l}."
            self.m |= {a + f"{k}_proj.weight": getattr(L, k) for k in "qkvo"} | {b + f"mlp.{k}_proj.weight": getattr(L, k) for k in ("gate", "up", "down")}
            self.v |= {a + "q_norm.weight": L.qn, a + "k_norm.weight": L.kn, b + "input_layernorm.weight": L.n_in, b + "post_attention_layernorm.weight": L.n_ff}
        self.w = {}

    def product(self, name, x):
        if name not in self.w: self.w[name] = self.m[name].f32()
        return x @ self.w[name].T

    def scale(self, name): return self.v[name]


def reference(s: DraftShape, M: dp.Model, embeddings, window=10 ** 6) -> Drafter:
    """embeddings {token: [D]}"""
    cfg = SimpleNamespace(rms_norm_eps=1e-5, head_dim=s.hd, rope_parameters=dict(rope_theta=500000.0), sliding_window=window, num_hidden_layers=s.NL, num_attention_heads=s.heads, num_key_value_heads=s.heads // s.group,
                          mask_token_id=-1, block_size=s.PM)
    w = Weights(M)
    return Drafter(w, SimpleNamespace(embedding=lambda ids: np.stack([M.mask if t < 0 else embeddings[int(t)] for t in ids]), product=w.product), cfg)


def features(rng, s, n, base):
    """hidden vectors of the target that depend on one another: [n, sources, D]. Position 0 is like the first token of a real text: RMS 20 and one value of 3,300 in every source"""
    h = (np.einsum("nsa,sad->nsd", rng.normal(0, 1, (n, s.sources, 8)), base) + rng.normal(0, .5, (n, s.sources, s.D))).astype(F32) * np.exp2(rng.uniform(-1, 3, (1, s.sources, 1))).astype(F32)
    h[0] *= F32(20) / np.sqrt((h[0] ** 2).mean(-1, keepdims=True))
    h[0, np.arange(s.sources), rng.integers(0, s.D, s.sources)] = 3300
    return h


def rounds(s: DraftShape, n, seed):
    """(C, P) of the passes: some context first, then rounds, now and then without a block"""
    rng = np.random.default_rng(seed)
    top = min(s.PM, s.A - 2)
    out = [(top, 0)]
    for i in range(n): out.append((int(rng.integers(1, top + 1)), 0)); out[-1] = (out[-1][0], 0 if i % 5 == 4 else int(rng.integers(2, min(s.PM, s.A - out[-1][0]) + 1)))
    return out


def main():
    np.seterr(over="raise", invalid="raise")                                              # an infinity anywhere would stay in the ring
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=8); p.add_argument("--seed", type=int, default=1); p.add_argument("--shape", default="")
    a = p.parse_args()
    s = DraftShape(**{**SMALL, **{k: int(v) for k, v in (q.split("=") for q in a.shape.split(",") if q)}})
    M, z = random_model(s, a.seed), dp.Scales.same(s.NL)
    e = Engine(DraftPlan(s, places(s, [2] * (s.strips - 1)), "SIM"), M, z)
    rng = np.random.default_rng(a.seed + 7)
    base = rng.normal(0, 1, (s.sources, 8, s.D))
    h = features(rng, s, 200, base); E = rng.normal(0, 1, (200, s.D)).astype(np.float16)
    ref = reference(s, M, {i: E[i].astype(F32) * F32(M.e_rms) for i in range(200)})
    P0, worst, same, all_ = 0, 0.0, 0, 0
    for C, P in rounds(s, a.rounds, a.seed):
        for i in range(P0 if P0 == 0 else P0 + 1, P0 + C + 1): e.feed(E[i], h[i])                       # (a token's number is its position here)
        P0 += C
        got = e.run(C, P, P0, P0 - C, P0)
        if not P: print(f"positions {P0 - C} .. {P0 - 1}: context only"); continue
        ctx = ref.context(h[:P0].astype(np.float16).astype(F32))
        x = ref.hidden([(ctx, P0, P0)], P)[0, 1:]
        want = M.ids[ref.t.product("lm_head.weight", x).argmax(-1)]
        g = e.last_hidden()
        err = float(np.linalg.norm(g - x) / np.linalg.norm(x))
        worst = max(worst, err); same += int((want == got).sum()); all_ += P - 1
        print(f"anchor at {P0}, context {C}, block {P}: relative error of the last hidden state {err:.1e}, drafts {got.tolist()}, reference {want.tolist()}")
    print(f"worst {worst:.1e}; {same} of {all_} drafts equal")
    assert worst < 3e-2


if __name__ == "__main__": main()
