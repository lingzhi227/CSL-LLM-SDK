"""ref/model.py against the published code, with the checkpoint's weights.

    python models/qwen4/tests/check_reference.py --model MODEL --official modeling_qwen4_moe.py [--long 2300]

--official: the file of transformers (main, 2026-12-03). Its layer classes are executed as they are; only what they
  import from the rest of transformers is replaced (no cache, no padding).
Layers 0 (Gated DeltaNet), 1 (n-gram embedding), 2 and 3 (sparse attention), and the final mixer run on both sides;
then our cached step-by-step path against our own one-pass path.
--long: positions for the sparse-attention layer alone, more than 2,048 + 3, so that the indexer really selects.
"""
import argparse, itertools, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.config import C                                  # noqa: E402
from models.qwen4.ref import ngram                                 # noqa: E402
from models.qwen4.ref.model import HC, D, Model, Weights           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--official", required=True)
ap.add_argument("--tokens", type=int, default=96)
ap.add_argument("--long", type=int, default=0)
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)


def deco(*x, **k):  # a decorator that does nothing, with or without arguments
    return x[0] if len(x) == 1 and not k and (isinstance(x[0], type)
        or (callable(x[0]) and not isinstance(x[0], str))) else (lambda f: f)


def topk_mask(config, topk_indices, query_states, kv_length):
    m = torch.zeros(*topk_indices.shape[:-1], kv_length + 1, dtype=torch.bool)
    m.scatter_(-1, torch.where(topk_indices < 0, kv_length, topk_indices).long(), True)
    return torch.where(m[..., :kv_length], 0.0, torch.finfo(query_states.dtype).min)[:, None]


src = Path(a.official).read_text()
src = src[src.index("class Qwen4MoeTextRMSNorm(nn.Module)"):src.index("class Qwen4MoeTextModel(")]
src = src[:src.rindex("@auto_docstring")]
pre, post = src.split("class Qwen4MoePreTrainedModel(PreTrainedModel):")
post = post[post.index("class Qwen4MoeTextRotaryEmbedding"):]
src = "from __future__ import annotations\n" + pre + post
w = Weights(a.model)


class Table:  # stands for the 160 M row embedding: reads rows from the files
    def __init__(self, n, d):
        self.weight = SimpleNamespace(device=torch.device("cpu"))
        self.shape = (n, d)

    def __call__(self, ids): return w.table(ids.numpy())


NN = SimpleNamespace(**{k: getattr(nn, k) for k in dir(nn) if not k.startswith("_")})
NN.Embedding = Table
env = dict(torch=torch, nn=NN, F=F, math=math, itertools=itertools, ACT2FN=dict(silu=F.silu, sigmoid=torch.sigmoid),
    use_experts_implementation=deco, use_kernelized_func=lambda f: (lambda c: c), GradientCheckpointingLayer=nn.Module,
    use_kernel_forward_from_hub=deco, use_kernel_func_from_hub_with_fallback=deco, force_accelerate_hooks=deco,
    deprecate_kwarg=deco, dynamic_rope_update=deco, auto_docstring=deco, is_torchdynamo_exporting=lambda: False,
    build_attention_mask_from_topk=topk_mask, ROPE_INIT_FUNCTIONS={})
code = compile(src, a.official, "exec")
exec(code, env)
pick = env["select_topk_indices"]
# ReLU scores tie at 0; torch.topk then chooses arbitrarily
env["select_topk_indices"] = lambda scores, budget, deterministic=False: pick(scores, budget, True)
env["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda n, d: d)
cfg = SimpleNamespace(hidden_size=D, hc_count=HC, hc_lowrank=C.mix_rank, rms_norm_eps=C.norm_eps,
    layer_types=["indexed_attention" if C.sparse(l) else "linear_attention" for l in range(C.layers)],
    linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_conv_kernel_dim=4, hidden_act="silu", output_gate_type="sigmoid", num_attention_heads=16,
    num_key_value_heads=2, head_dim=256, attention_bias=False, attention_dropout=0.0, _attn_implementation="eager",
    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048, indexer_compress_ratio=4,
    num_experts=256, moe_intermediate_size=512, shared_expert_intermediate_size=512, num_experts_per_tok=8,
    norm_topk_prob=True, ple_layer_ids=[2], ple_embed_dim=2048, ngram_size=3, heads_per_ngram=8,
    ngram_vocab_size_base=10_000_000, make_ngram_vocab_size_divisible_by=512, seed=1234, vocab_size=C.vocab,
    eos_token_id=C.eos, ple_conv_kernel_size=4, max_position_embeddings=1 << 20,
    rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[11, 11, 10]))


def load(mod, prefix):
    mod = mod.eval()
    for n, p in mod.named_parameters(): p.data = torch.from_numpy(w.ck.f32(prefix + n)).view(p.shape)
    return mod


def same(name, x, y, tol):
    e = float((x - y).norm() / y.norm())
    m = float((x - y).abs().max() / y.abs().max())
    print(f"{'ok  ' if e < tol else 'FAIL'} {name}: relative difference {e:.1e}, largest {m:.1e}", flush=True)
    global bad
    bad += e >= tol


bad = 0
sz = [int(x) for x in w.ck.raw("layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")]
assert sz == ngram.SIZES and [int(x)
    for x in w.ck.raw("layers.1.ple.ple_embedding.ngram_heads_offsets")] == ngram.OFFSETS
assert [int(x) for x in w.ck.raw("layers.1.ple.ple_embedding.layer_multipliers")] == ngram.MULT
print("ok   hash constants equal the checkpoint's")

g = torch.Generator().manual_seed(5)
ids = torch.randint(1000, 60000, (a.tokens,), generator=g).tolist()
ids[40] = ids[41] = ids[70] = C.eos
official_rows = env["Qwen4MoeTextNGramEmbedding"](cfg, 2048, 1, 0)
keep = []
official_rows.ngram_embedding = type("T", (), dict(weight=SimpleNamespace(device=torch.device("cpu")),
    __call__=lambda s, i: (keep.append(i), torch.zeros(*i.shape, 128))[1]))()
official_rows(torch.tensor([ids]), None)
assert (keep[0][0].numpy() == ngram.rows(ids)).all() and (ngram.rows(ids[30:], ids[:30]) == ngram.rows(ids)[30:]).all()
print("ok   table rows equal the published code's, also in two parts")

m = Model(w)
T = a.tokens
rot = env["Qwen4MoeTextRotaryEmbedding"](cfg)
pos = rot(torch.zeros(1), torch.arange(T).view(1, 1, -1))
h = m.embed(ids)
st = m.new_state()
st["ids"] = list(ids)
hs = h[None].flatten(2)
for l in range(4):
    t = time.time()
    o = load(env["Qwen4MoeTextDecoderLayer"](cfg, l), f"layers.{l}.")
    ref = o(hs, position_embeddings=pos, attention_mask=torch.arange(T + 1), conv_mask=None, cache=None,
        ple_input_ids=torch.tensor([ids]))[0].view(T, HC, D)
    t1 = time.time()
    h = m.layer(l, hs[0].view(T, HC, D), st["layers"][l], ids, st, 0)
    same(f"layer {l} ({t1 - t:.0f} s, {time.time() - t1:.0f} s)", h, ref, 2e-5)
    hs = ref[None].flatten(2)
    del o
mx = load(env["Qwen4MoeTextGatedResidual"](cfg, use_combine=False), "hyper_connection_mixer.")
same("final mixer", m.mix("hyper_connection_mixer.", h, inject=False), mx(hs)[0], 2e-5)

# our cached path, one token at a time, against our one-pass path
m2, s2 = Model(w), m.new_state()
hh = []
for t, i in enumerate(ids[:24]):
    s2["ids"].append(i)
    x = m2.embed([i])
    for l in range(4): x = m2.layer(l, x, s2["layers"][l], [i], s2, t)
    hh.append(x)
s3 = m.new_state()
s3["ids"] = ids[:24]
x = m.embed(ids[:24])
for l in range(4): x = m.layer(l, x, s3["layers"][l], ids[:24], s3, 0)
same("24 cached steps of layers 0 to 3", torch.cat(hh), x, 2e-5)

if a.long:
    T = a.long
    x = torch.randn(T, D, generator=g) * .3
    o = load(env["Qwen4MoeTextAttention"](cfg, 3), "layers.3.self_attn.")
    pos = rot(torch.zeros(1), torch.arange(T).view(1, 1, -1))
    ref = o(x[None], pos, torch.arange(T + 1))[0][0]
    same(f"sparse attention alone, {T} positions", m.qsa("layers.3.self_attn.", x, {}, 0), ref, 2e-5)
print("ALL OK" if not bad else f"{bad} FAILED")
sys.exit(bad > 0)
