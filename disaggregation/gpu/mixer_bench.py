#!/usr/bin/env python3
"""G2, second part: what a GPU needs for an attention layer WITHOUT the KV scan: reading the projection weights, and for Qwen3.8's recurrent layers the state of every user.

The attention-FFN split (d) moves whole attention layers to the GPU, so the GPU has to read their weights for every token.  One user pays that alone, many users share it.  B users, one token each, 16 layers with their own
weights and states, recorded as CUDA graphs, BF16.  pipelined: the kernels;  handshake: a CPU starts every layer and sees it end.  Shapes from the checkpoints' config files.

    python gpu/mixer_bench.py --out mixer.json"""
import argparse
import json
import os
import platform

import torch

from scan_bench import timed_graph

KINDS = {  # name: (layers in the model, [(in, out) of the first matrices], [(in, out) of the last], heads of a recurrent state or 0)
    "qwen38_27b full attention": (16, [(5120, 14336)], [(6144, 5120)], 0),
    "qwen38_27b gated delta net": (48, [(5120, 16480)], [(6144, 5120)], 48),
    "gptoss20b attention": (24, [(2880, 5120)], [(4096, 2880)], 0),
    "deepseek_v2_lite attention": (27, [(2048, 3648), (512, 4096)], [(2048, 2048)], 0),
}


def layer(x, c, heads):
    first, last, S = c
    h = torch.matmul(x[0], first[0])
    for W in first[1:]:
        torch.matmul(x[1], W)
    if S is not None:                                                       # gated delta rule: S <- a S + b (v - S k) k^T, answer S q
        B = h.shape[0]
        k, v, q = (h[:, i * 48 * 128:(i + 1) * 48 * 128].reshape(B, 48, 128, 1).float() for i in (0, 0, 0))
        S.mul_(0.97)
        S.add_(torch.matmul(v - torch.matmul(S, k), k.transpose(-1, -2)), alpha=0.1)
        y = torch.matmul(S, q).reshape(B, 48 * 128).to(h.dtype)
    else:
        y = h[:, :last[0].shape[0]] if h.shape[1] >= last[0].shape[0] else h.new_zeros(h.shape[0], last[0].shape[0])
    return torch.matmul(y, last[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]); p.add_argument("--steps", type=int, default=40); p.add_argument("--layers", type=int, default=16)
    a = p.parse_args()
    dev = torch.device("cuda")
    out = dict(what="attention layers without the KV scan, B users, microseconds per layer, BF16, CUDA graphs", host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__,
               device=torch.cuda.get_device_name(0), rows=[])
    for name, (n, first, last, heads) in KINDS.items():
        mk = lambda i, o: torch.randn(i, o, dtype=torch.bfloat16, device=dev) / i ** 0.5
        W = [([mk(*s) for s in first], [mk(*s) for s in last]) for _ in range(a.layers)]
        weight_bytes = sum(i * o for i, o in first + last) * 2
        for B in a.batches:
            caches = [(f, l, torch.zeros(B, heads, 128, 128, device=dev) if heads else None) for f, l in W]
            x = (torch.randn(B, first[0][0], dtype=torch.bfloat16, device=dev), torch.randn(B, first[-1][0], dtype=torch.bfloat16, device=dev))
            with torch.no_grad():
                pipe, hand, pmin, hmin = timed_graph(lambda c, q: layer(q, c, heads), caches, x, a.steps, 10)
            r = dict(kind=name, layers_in_model=n, users=B, weight_bytes=weight_bytes, state_bytes_per_user=heads * 128 * 128 * 4, pipelined_us=round(pipe, 2), handshake_us=round(hand, 2))
            out["rows"].append(r)
            print(json.dumps(r), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
            del caches
        del W
        torch.cuda.empty_cache()
