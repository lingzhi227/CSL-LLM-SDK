"""Is ref/model.py the official model? Its golden chain against Hugging Face's code (ref/official) on a small random model, both in f64: our side in chunks, with a step back, so its caches are
checked too; theirs over the whole sequence. Two runs of positions are image tokens: random vectors, much larger than embeddings, that the official code takes as inputs_embeds.

    python -m models.inkling2_mini.tests.check_official
"""
import argparse

import torch

from ..images import FIRST, ids as image_ids, place
from ..ref.model import Model, Trace, Weights
from ..ref.official import shim
from .small import SMALL, RandomCheckpoint


def official(c, sd, ids, vector):
    hf = shim.load()
    m = hf.Inkling2LoopTextModel.__new__(hf.Inkling2LoopTextModel)
    torch.nn.Module.__init__(m)
    cfg = shim.config(c); m.config = cfg
    m.embed_tokens = hf.Inkling2LoopNormedEmbedding(c.VOCAB, c.D, None, c.EPS)
    cls = {(False, False): hf.Inkling2LoopFullDecoderLayer, (True, False): hf.Inkling2LoopSlidingDecoderLayer, (False, True): hf.Inkling2LoopFullLoopDecoderLayer, (True, True): hf.Inkling2LoopSlidingLoopDecoderLayer}
    m.layers = torch.nn.ModuleList(cls[l not in c.GLOBAL, c.looped(l)](cfg, l) for l in range(c.LAYERS))
    m.message_input = hf.Inkling2LoopMessageAttentionResidual(cfg)
    m.final_input = hf.Inkling2LoopBlockAttentionResidual(cfg)
    m.norm = hf.Inkling2LoopRMSNorm(c.D, eps=c.EPS)
    miss = m.load_state_dict(sd, strict=False)
    assert not miss.missing_keys and not miss.unexpected_keys, miss
    m.double()
    T = len(ids)
    d = torch.arange(T)[:, None] - torch.arange(T)[None]
    mask = lambda ok: torch.where(ok, 0., -torch.inf)[None, None].double()
    masks = {"full_attention": mask(d >= 0), "sliding_attention": mask((d >= 0) & (d < c.EXT)), "linear_attention": None}
    seen = []
    for l in m.layers: l.register_forward_hook(lambda mod, i, o: seen.append(o[0]))
    with torch.inference_mode():
        e = m.embed_tokens(torch.tensor([[t if t < FIRST else 0 for t in ids]]))
        for i, t in enumerate(ids):
            if t >= FIRST: e[0, i] = vector(t)
        out = m(inputs_embeds=e, attention_mask=masks, position_ids=torch.arange(T)[None], cache=None, use_cache=False)
    return torch.stack(seen), out.last_hidden_state[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=60)
    a = ap.parse_args()
    c, ck = SMALL, RandomCheckpoint(SMALL)
    ids = torch.randint(0, c.TOKENS, (a.tokens,), generator=torch.Generator().manual_seed(1)).tolist()
    pixels = 5 * torch.randn(2, 9, c.D, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    vector = lambda t: pixels[place(t)]
    ids[5:14], ids[20:29] = image_ids(0, 9), image_ids(1, 9)                             # (the first one crosses the border of our chunks)
    sd = shim.state_dict(c, ck)
    seen, last = official(c, sd, ids, vector)
    torch.Tensor.float = torch.Tensor.double                                             # our formulas in f64 as well
    w = Weights(ck, c); w.rows = lambda n, i: torch.from_numpy(ck.raw(n)[i]).double()
    for n in ck.shape: w(n); w._t[n] = w._t[n].double()
    w.vector = vector
    tr = Trace(("h", "q_clip")); r = Model(w, "golden", tr)
    w.expert = lambda l, e, k: torch.from_numpy(ck.expert(l, e, k)).double()
    mine = [r.hidden(ids[:7])]; r.hidden([3, 1, 2]); r.back(3)                           # three wrong positions, forgotten
    for x in tr.got.values(): x.pop()
    for i in range(7, len(ids), 5): mine.append(r.hidden(ids[i:i + 5]))
    mine = torch.cat(mine)
    h = torch.stack([tr.cat("h", k) for k in range(len(c.APPS) + 1)])[1:]
    starts = {k for k, (l, p) in enumerate(c.APPS) if l == c.LOOP0 and p > 0}            # a later pass starts from the state before the loop, not from the application before it
    errs = torch.tensor([((h[k] - seen[k]).norm() / seen[k].norm()).item() for k in range(len(c.APPS)) if k + 1 not in starts])
    e = ((mine - last).norm(dim=-1) / last.norm(dim=-1)).max().item()
    print(f"relative difference: first application {errs[0]:.1e}, largest {errs.max():.1e}, final hidden vector {e:.1e}")
    ok = max(e, errs.max().item()) < 1e-9
    print("OK" if ok else "DIFFERENT"); raise SystemExit(not ok)


if __name__ == "__main__": main()
