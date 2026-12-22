#!/usr/bin/env python3
"""B1, step 3 (one 40 GB card): how often does a drafter write the token that the big model wrote?

    python gpu/draft_score.py --model DIR --answers answers.json --out NAME [--hot]          -> NAME.npz, NAME.json

Every answer is read once (teacher forcing).  Under greedy decoding this is exact: inside a block the drafter continues its own tokens, which are the big model's tokens as long as they are right.
The model is applied layer by layer to all answers, so only one layer's weights are on the card at a time; GPT-OSS-120B needs 7 GB for one.  Formulas and checkpoint as in the engine's reference (models/gptoss20b/ref/model.py of this repository,
"golden": f32 sums, weights decoded exactly), matrix products with 10-bit inputs (TF32), about what the wafer's f16 activations have.

--hot: the model drafts for itself with only its most used experts per layer, chosen on the answers with use = choose by the sum of their routing weights, judged on the others:
    hot16, 24, 32, 48, 64   the four best of the experts that are there
    hot32cat                32 experts chosen for each category alone (as if the wafer were loaded for one kind of work)
    hot32skip               the model's own four; those that are not there are left out
    full                    all experts: the model against its own vLLM answers, the ceiling"""
import argparse
import json
import os
import platform
import time

import numpy as np
import torch
from safetensors import safe_open

torch.backends.cuda.matmul.allow_tf32 = True
F32, BF16 = torch.float32, torch.bfloat16
DEV = torch.device("cuda")


class Ckpt:
    def __init__(self, root):
        self.root, self.map, self.files = root, json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"], {}

    def __call__(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.root}/{f}", "pt", device="cpu")
        return self.files[f].get_tensor(name).to(DEV)


FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=DEV)
PAIR = torch.stack([FP4[torch.arange(256, device=DEV) & 15], FP4[torch.arange(256, device=DEV) >> 4]], 1)


def experts(ck, p):
    """MXFP4 -> BF16, exact: [experts, rows, 2880]"""
    b, s = ck(p + "_blocks"), ck(p + "_scales")
    out = torch.empty(b.shape[0], b.shape[1], b.shape[2] * 32, dtype=BF16, device=DEV)
    for e in range(b.shape[0]):
        out[e] = (PAIR[b[e].long()].reshape(b.shape[1], b.shape[2], 32) * torch.ldexp(torch.ones((), device=DEV), s[e].int() - 127)[:, :, None]).reshape(b.shape[1], -1).to(BF16)
    return out


class Rope:
    def __init__(self, c, T):
        import math
        d, base, r = 64, c["rope_theta"], c["rope_scaling"]
        freq = base ** (torch.arange(0, d, 2, dtype=F32) / d)
        half = d / 2
        low = half * math.log(r["original_max_position_embeddings"] / (r["beta_fast"] * 2 * math.pi)) / math.log(base)
        high = half * math.log(r["original_max_position_embeddings"] / (r["beta_slow"] * 2 * math.pi)) / math.log(base)
        mask = 1 - ((torch.arange(half, dtype=F32) - low) / (high - low)).clamp(0, 1)
        inv = 1.0 / (r["factor"] * freq) * (1 - mask) + 1.0 / freq * mask
        ang, conc = torch.arange(T, dtype=F32)[:, None] * inv[None], 0.1 * math.log(r["factor"]) + 1.0
        self.c, self.s = (ang.cos() * conc).to(DEV), (ang.sin() * conc).to(DEV)

    def __call__(self, x):                                                  # [T, n, 64], pairs (d, d + 32)
        T = x.shape[0]
        c, s, a, b = self.c[:T, None], self.s[:T, None], x[..., :32], x[..., 32:]
        return torch.cat((a * c - b * s, b * c + a * s), -1)


def attention(h, A, rope, full):
    """one sequence [T, 2880]"""
    T = h.shape[0]
    x = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-5) * A["norm"]
    q = rope((x @ A["q"].T + A["qb"]).view(T, 64, 64)); k = rope((x @ A["k"].T + A["kb"]).view(T, 8, 64)); v = (x @ A["v"].T + A["vb"]).view(T, 8, 64)
    o = torch.empty(T, 64, 64, device=DEV)
    for a in range(0, T, 1024):
        b = min(T, a + 1024)
        lo = 0 if full else max(0, a - 127)
        pos, col = torch.arange(a, b, device=DEV)[:, None], torch.arange(lo, b, device=DEV)[None]
        banned = (col > pos) if full else (col > pos) | (col <= pos - 128)
        for g in range(8):
            s = torch.matmul(q[a:b, 8 * g:8 * g + 8].transpose(0, 1), k[lo:b, g].T) * 0.125
            s.masked_fill_(banned[None], -float("inf"))
            sink = A["sinks"][8 * g:8 * g + 8][:, None, None].expand(-1, b - a, 1)
            p = torch.softmax(torch.cat((s, sink), -1), -1)[..., :-1]
            o[a:b, 8 * g:8 * g + 8] = torch.matmul(p, v[lo:b, g]).transpose(0, 1)
    return h + o.reshape(T, 4096) @ A["o"].T + A["ob"]


def moe(h, M, there=None, skip=False):
    """tokens [N, 2880]; there: mask [N, experts] or [experts] of the experts that exist.  Returns the new h, the chosen experts and their weights"""
    x = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-5) * M["norm"]
    z = x @ M["router"].T + M["routerb"]
    if there is not None and not skip:
        z = z.masked_fill(~there, -float("inf"))
    val, ids = z.topk(4, -1)
    p = torch.softmax(val, -1)
    if there is not None and skip:
        p = p * there.expand_as(z).gather(1, ids)
    out = torch.zeros_like(h)
    for e in ids.unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        gu = x[t] @ M["gu"][e].float().T + M["gub"][e]
        g, u = gu[:, 0::2].clamp(max=7.0), gu[:, 1::2].clamp(-7.0, 7.0)
        out.index_add_(0, t, ((g * torch.sigmoid(1.702 * g) * (u + 1)) @ M["down"][e].float().T + M["downb"][e]) * p[t, k][:, None])
    return h + out, ids, p


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True); a.add_argument("--answers", required=True); a.add_argument("--out", required=True); a.add_argument("--hot", action="store_true"); a.add_argument("--limit", type=int, default=0)
    a = a.parse_args()
    c, ck = json.load(open(f"{a.model}/config.json")), Ckpt(a.model)
    A = json.load(open(a.answers))["answers"]
    if a.limit:
        A = [r for i, r in enumerate(A) if i % max(1, len(A) // a.limit) == 0]
    A = [r for r in A if len(r["answer"]) > 4]
    seqs = [torch.tensor(r["prompt"] + r["answer"]) for r in A]
    judge = [i for i, r in enumerate(A) if r["use"] == "judge"]
    E, cats = c["num_local_experts"], sorted({r["category"] for r in A})
    names = ["full"] + (["hot16", "hot24", "hot32", "hot48", "hot64", "hot32cat", "hot32skip"] if a.hot else [])
    if not a.hot:
        seqs = [s if i in set(judge) else None for i, s in enumerate(seqs)]
    emb = ck("model.embed_tokens.weight")
    h = {n: {i: emb[s.to(DEV)].float().cpu() for i, s in enumerate(seqs) if s is not None and (n == "full" or i in set(judge))} for n in names}
    del emb
    rope = Rope(c, max(len(s) for s in seqs if s is not None))
    usage = np.zeros((c["num_hidden_layers"], len(cats), E))                # sum of routing weights on the choosing answers, per category
    share = {n: [] for n in names}
    t0 = time.time()
    with torch.inference_mode():
        for l in range(c["num_hidden_layers"]):
            p = f"model.layers.{l}."
            s, m = p + "self_attn.", p + "mlp."
            W = dict(norm=ck(p + "input_layernorm.weight").float(), sinks=ck(s + "sinks").float(), **{x: ck(s + f"{x}_proj.weight").float() for x in "qkvo"}, **{x + "b": ck(s + f"{x}_proj.bias").float() for x in "qkvo"})
            M = dict(norm=ck(p + "post_attention_layernorm.weight").float(), router=ck(m + "router.weight").float(), routerb=ck(m + "router.bias").float(), gu=experts(ck, m + "experts.gate_up_proj"), gub=ck(m + "experts.gate_up_proj_bias").float(),
                     down=experts(ck, m + "experts.down_proj"), downb=ck(m + "experts.down_proj_bias").float())
            full, hot, hotcat = c["layer_types"][l] == "full_attention", {}, None
            for n in names:
                if n != "full" and not hot:                                  # the sets of this layer, from what `full` has just done with the choosing answers
                    order = np.argsort(-usage[l].sum(0), kind="stable")
                    for k in (16, 24, 32, 48, 64):
                        hot[k] = torch.zeros(E, dtype=torch.bool, device=DEV); hot[k][torch.from_numpy(order[:k].copy()).to(DEV)] = True
                    hotcat = torch.zeros(len(cats), E, dtype=torch.bool, device=DEV)
                    for j in range(len(cats)):
                        hotcat[j][torch.from_numpy(np.argsort(-usage[l][j], kind="stable")[:32].copy()).to(DEV)] = True
                todo, inside, total = list(h[n]), 0.0, 0.0
                while todo:                                                  # many answers at once through the experts
                    part, size = [], 0
                    while todo and (not part or size + len(seqs[todo[0]]) <= 24000):
                        size += len(seqs[todo[0]]); part.append(todo.pop(0))
                    y = torch.cat([attention(h[n][i].to(DEV, non_blocking=True), W, rope, full) for i in part])
                    cat = torch.cat([torch.full((len(seqs[i]),), cats.index(A[i]["category"]), device=DEV) for i in part])
                    there = None if n == "full" else hotcat[cat] if n == "hot32cat" else hot[32] if n == "hot32skip" else hot[int(n[3:])]
                    y, ids, w = moe(y, M, there, n == "hot32skip")
                    if n == "full":
                        ch = torch.cat([torch.full((len(seqs[i]),), A[i]["use"] == "choose", device=DEV) for i in part])
                        usage[l] += torch.zeros(len(cats) * E, device=DEV, dtype=torch.float64).index_add_(0, (cat[ch][:, None] * E + ids[ch]).reshape(-1), w[ch].reshape(-1).double()).view(len(cats), E).cpu().numpy()
                    for i, q in zip(part, y.split([len(seqs[i]) for i in part])):
                        h[n][i] = q.cpu()
            print(f"layer {l} {time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" + (f", the 32 most used experts carry {np.sort(usage[l].sum(0))[::-1][:32].sum() / max(usage[l].sum(), 1e-9):.2f} of the weight" if a.hot else ""), flush=True)
            del W, M
        norm, head = ck("model.norm.weight").float(), ck("lm_head.weight").float()
        res, arr = {}, {}
        for n in names:
            for i in judge:
                P, S = len(A[i]["prompt"]), seqs[i]
                x = h[n][i][P - 1:-1].to(DEV)                                # the positions that write the answer's tokens
                want = S[P:].to(DEV)
                x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * norm
                rank, lead = [], []
                for q in range(0, len(x), 512):
                    z = x[q:q + 512] @ head.T
                    v = z.gather(1, want[q:q + 512, None])
                    rank.append((z > v).sum(-1)); lead.append((z.amax(-1) - v[:, 0]))
                arr[f"{n}.{i}.rank"] = torch.cat(rank).clamp(max=65535).cpu().numpy().astype(np.uint16)      # 0: the drafter's first choice is the big model's token
                arr[f"{n}.{i}.lead"] = torch.cat(lead).cpu().numpy().astype(np.float16)                      # by how much its own first choice is ahead of it
            res[n] = float(np.mean(np.concatenate([arr[f"{n}.{i}.rank"] == 0 for i in judge])))
            print(n, f"right {res[n]:.4f}", flush=True)
    arr["usage"] = usage
    np.savez_compressed(a.out + ".npz", **arr)
    json.dump(dict(what="teacher forcing of the big model's answers", model=os.path.basename(a.model.rstrip("/")), host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), seconds=round(time.time() - t0), categories=cats, right=res,
                   judged=[dict(index=i, id=A[i]["id"], category=A[i]["category"], prompt=len(A[i]["prompt"]), answer=len(A[i]["answer"])) for i in judge]), open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
