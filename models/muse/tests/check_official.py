"""Our numpy model and drafter against the official code (torch, transformers 5.6.2) in f32.    python -m models.muse.tests.check_official [--bf16 DIR --layers 4]

1. random target: hidden 64, 8 layers, window 8: whole text at once, in chunks and token by token; hidden states after every layer and logits
2. random drafter: hidden 64, window 16 (a block never exceeds the window), blocks of 4 to 16 after contexts of 3 to 60 positions
3. with --bf16: the first layers of the real BF16 checkpoint (converted to f32) on 48 random tokens
"""
import argparse

import numpy as np
import torch

from models.muse.ref.dflash import Drafter
from models.muse.ref.model import ArrayWeights, Model, cap, config, inv_freq, rope
from models.muse.tests import official

ap = argparse.ArgumentParser()
ap.add_argument("--bf16")
ap.add_argument("--layers", type=int, default=4)
a = ap.parse_args()


def rel(x, y): return float(np.abs(x - y).max() / np.abs(y).max())
def say(what, e, limit):
    print(f"  {what:70s} {e:.1e}  {'ok' if e < limit else 'DIFFERENT'}", flush=True)
    assert e < limit


def run_official(M, model, ids, head, c):
    """hidden states after every layer, logits"""
    h = []
    hooks = [l.register_forward_hook(lambda m, i, o: h.append(o[0].numpy().copy())) for l in model.layers]
    last = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    for k in hooks: k.remove()
    z = torch.tanh((last @ head.T) * c.output_multiplier / c.final_logit_softcapping) * c.final_logit_softcapping if head is not None else None
    return h, last.numpy(), None if z is None else z.numpy()


M, A = official.target(), official.assistant()
rng = np.random.default_rng(0)
torch.manual_seed(0)
print("rope: cos and sin of the official code for positions 0..131071")
full = M.MuseGlimmerTextConfig(**{k: v for k, v in vars(config()).items() if k not in ("model_type",)})
rot = M.MuseGlimmerTextRotaryEmbedding(full)
pos = np.arange(131072)
assert np.array_equal(inv_freq(full.rope_parameters["rope_theta"], 128), rot.inv_freq.numpy())
print("  inverse frequencies equal, bit for bit")
cs, sn = rot(torch.zeros(1), torch.arange(131072)[None])
c0, s0 = rope(full.rope_parameters["rope_theta"], 128, pos)
say("largest difference of a cos or sin", max(np.abs(c0 - cs[0, :, :64].numpy()).max(), np.abs(s0 - sn[0, :, :64].numpy()).max()), 1e-6)

print("1. random target")
cfg = M.MuseGlimmerTextConfig(vocab_size=500, hidden_size=64, intermediate_size=192, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8,
                              max_position_embeddings=512, rope_parameters={"rope_type": "default", "rope_theta": 500000.0}, pad_token_id=None, bos_token_id=0, eos_token_id=1)
cfg._attn_implementation = "eager"
tm = M.MuseGlimmerTextModel(cfg).eval().float()
for n, p in tm.named_parameters(): p.data = torch.randn_like(p) * (0.5 if "norm" in n else p.shape[-1] ** -0.5)
tm.norm.weight.data += 1
head = torch.randn(500, 64)
arrays = {n: p.numpy() for n, p in tm.named_parameters()} | {"lm_head.weight": head.numpy()}
print("  layers:", [t[:4] for t in cfg.layer_types], "rope", cfg.layer_rope_theta)
ids = rng.integers(0, 500, 60).tolist()
hs, last, z = run_official(M, tm, ids, head, cfg)
m = Model(ArrayWeights(arrays.__getitem__, cfg), cfg)
got = []
out = m.forward([(m.new(60), ids)], logits="all", on_layer=lambda l, h: got.append(h.copy()))
say("whole text: hidden states, worst layer", max(rel(x, y) for x, y in zip(got, hs)), 2e-5)
say("whole text: logits", rel(cap(out.logits, 20), z), 2e-5)
s, zs = m.new(60), []
for i in range(0, 60, 17): zs.append(m.forward([(s, ids[i:i + 17])], logits="all").logits)
say("chunks of 17", rel(cap(np.concatenate(zs), 20), z), 2e-5)
s, s2, zs = m.new(60), m.new(60), []
m.forward([(s2, ids[:9])])
for i in range(60):
    o = m.forward([(s, ids[i:i + 1])] + ([(s2, ids[9 + i:10 + i])] if i < 51 else []), features=(1, 3, 5))
    zs.append(o.logits)
say("token by token, two sequences at once", max(rel(cap(np.stack([x[0] for x in zs]), 20), z), rel(cap(np.stack([x[1] for x in zs[:51]]), 20), z[9:])), 2e-5)

print("2. random drafter")
ac = A.MuseGlimmerAssistantConfig(hidden_size=64, intermediate_size=192, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4, head_dim=16, sliding_window=16, block_size=16,
                                  mask_token_id=499, target_layer_ids=[1, 3, 5], rope_parameters={"rope_type": "default", "rope_theta": 500000.0}, max_position_embeddings=512,
                                  bos_token_id=0, eos_token_id=1, pad_token_id=2)
ac._attn_implementation = "eager"
am = A.MuseGlimmerAssistantModel(ac).eval().float()
for n, p in am.named_parameters(): p.data = 1 + torch.randn_like(p) * 0.3 if "norm" in n else torch.randn_like(p) * p.shape[-1] ** -0.5
f = m.forward([(m.new(60), ids)], features=(1, 3, 5)).features
say("features = hidden states after layers 1, 3, 5", max(rel(f[:, i], hs[l]) for i, l in enumerate((1, 3, 5))), 2e-5)
d = Drafter(ArrayWeights(lambda n: {k: v.numpy() for k, v in am.named_parameters()}[n], ac), m.w, ac)
d.w.scale = d.w.get                                              # the drafter's norms are plain RMS norms
ctx = d.context(f)
emb = arrays["embed_tokens.weight"]
for n in (4, 8, 16):
    worst, jobs, want = 0.0, [], []
    for P in (3, 8, 16, 17, 44):
        cache = A.DFlashCache(config=ac)
        cache.set_previous_accepted_tokens(P)
        noise = torch.from_numpy(emb[[ids[P]] + [499] * (n - 1)])[None]
        want.append(am(noise_embeds=noise, context_hidden_states=torch.from_numpy(f[:P].reshape(1, P, -1)), cache=cache).last_hidden_state[0].numpy())
        jobs.append((ctx, P, ids[P]))
    h = d.hidden(jobs, n)
    say(f"block of {n}: final hidden states after contexts of 3, 8, 16, 17, 44", max(rel(x, y) for x, y in zip(h, want)), 2e-5)

if a.bf16:
    print(f"3. first {a.layers} layers of the BF16 checkpoint, as f32")
    cf = config()
    wb = ArrayWeights.bf16(a.bf16, cf)
    b = Model(wb, cf, layers=range(a.layers))
    # random token ids; the official layers are built one at a time to keep the memory small
    ids = np.random.default_rng(1).integers(0, 200000, 48).tolist()
    full._attn_implementation = "eager"
    emb_t = M.MuseGlimmerTextNormedEmbedding.__new__(M.MuseGlimmerTextNormedEmbedding)
    h = M.MuseGlimmerRMSNorm(eps=cf.rms_norm_eps, with_scale=False)(torch.from_numpy(wb.embedding(ids)))[None]
    pe = rot(h, torch.arange(len(ids))[None])
    causal = torch.full((len(ids), len(ids)), torch.finfo(torch.float32).min).triu(1)[None, None]
    off = []
    for l in range(a.layers):
        with torch.device("meta"): layer = M.MuseGlimmerTextDecoderLayer(full, l)
        layer.load_state_dict({n: torch.from_numpy(wb.get(f"layers.{l}.{n}").copy()) for n, _ in layer.named_parameters()}, assign=True)
        h = layer(h, position_embeddings=pe if full.layer_rope_theta[l] else None, attention_mask=causal)
        off.append(h[0].numpy().copy())
        del layer
    got = []
    b.forward([(b.new(len(ids)), ids)], logits=None, on_layer=lambda l, x: got.append(x.copy()))
    for l in range(a.layers): say(f"hidden state after layer {l}", rel(got[l], off[l]), 2e-4)
print("all ok")
