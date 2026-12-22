#!/usr/bin/env python3
"""G2: how long does a GPU need for the KV scan of one full-attention layer, one new token per conversation?

This is the part that split (e) moves to the GPU: queries in, attended values out, no weights.  Three shapes: Qwen3.8-27B (4 KV heads x 6 query
heads x 256), GPT-OSS-20B (8 x 8 x 64, one sink per query head), DeepSeek-V2-Lite (latent 512 + rotary key 64, 16 heads).

Every layer has its own cache and a step walks through all of them, as a real step does: otherwise small contexts would stay in the L2 cache.
Two ways to time a layer:
  pipelined   the step's layers are queued back to back; step time / layers, from CUDA events.  The kernel itself.
  handshake   the next layer starts only after the CPU has seen the last one finish.  What a layer costs if a CPU drives every crossing;
              the difference to `pipelined` is launch and completion, NOT a network.
Each variant runs twice: `eager` (PyTorch sends one small kernel after the other from the CPU, about 10 us each) and `graph` (the same kernels recorded once
as a CUDA graph and replayed, which is how a serving engine would run them; handshake: one graph per layer).
Variants: matmul = batched matrix products (KV read once for all query heads of a group); sdpa = torch's scaled_dot_product_attention on the expanded cache.

    python gpu/scan_bench.py --out scan.json [--models ...] [--contexts ...] [--batches ...] [--device cpu --quick]
"""
import argparse
import json
import math
import os
import platform
import statistics
import time

import torch

SHAPES = {                                              # layers with a growing cache, KV heads, query heads per KV head, head dim
    "qwen38_27b": dict(kind="kv", layers=16, kvh=4, qpk=6, hd=256, sink=False),
    "gptoss20b": dict(kind="kv", layers=12, kvh=8, qpk=8, hd=64, sink=True),
    "deepseek_v2_lite": dict(kind="mla", layers=27, heads=16, lat=512, rope=64),
}


def kv_bytes(s, T, B, size):
    return B * T * size * (2 * s["kvh"] * s["hd"] if s["kind"] == "kv" else s["lat"] + s["rope"])


def alloc(s, T, B, dtype, dev):
    """Caches of all layers and the queries of one layer.  Values do not matter for the time, but they must be finite."""
    mk = lambda *shape: torch.randn(shape, dtype=dtype, device=dev)
    if s["kind"] == "kv":
        c = [(mk(B, s["kvh"], T, s["hd"]), mk(B, s["kvh"], T, s["hd"])) for _ in range(s["layers"])]
        return c, (mk(B, s["kvh"], s["qpk"], s["hd"]), torch.zeros(1, s["kvh"], s["qpk"], 1, device=dev) if s["sink"] else None)
    c = [(mk(B, T, s["lat"]), mk(B, T, s["rope"])) for _ in range(s["layers"])]
    return c, (mk(B, s["heads"], s["lat"]), mk(B, s["heads"], s["rope"]))


def scan_matmul(s, c, q):
    """Scores in the cache's 16-bit type, softmax in f32, weights rounded back."""
    if s["kind"] == "kv":
        K, V = c
        x, sink = q
        y = torch.matmul(x, K.transpose(-1, -2)).float() / math.sqrt(s["hd"])            # [B, kvh, qpk, T]
        if sink is not None:
            y = torch.cat([y, sink.expand(y.shape[0], -1, -1, -1)], -1).softmax(-1)[..., :-1]
        else:
            y = y.softmax(-1)
        return torch.matmul(y.to(K.dtype), V)
    n, k = c
    qn, qk = q
    y = (torch.matmul(qn, n.transpose(-1, -2)) + torch.matmul(qk, k.transpose(-1, -2))).float().softmax(-1)
    return torch.matmul(y.to(n.dtype), n)                                                # [B, heads, 512]: the latents are keys and values


def scan_sdpa(s, c, q):
    K, V = c
    B, kvh, T, hd = K.shape
    ex = lambda a: a[:, :, None].expand(B, kvh, s["qpk"], T, hd).reshape(B, kvh * s["qpk"], T, hd)
    return torch.nn.functional.scaled_dot_product_attention(q[0].reshape(B, kvh * s["qpk"], 1, hd), ex(K), ex(V))


VARIANTS = dict(matmul=scan_matmul, sdpa=scan_sdpa)


def timed(fn, caches, q, steps, warm, cuda):
    """Microseconds per layer: (pipelined, handshake), medians over steps."""
    pipe, hand = [], []
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for i in range(warm + steps):
        sync()
        if cuda:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for c in caches:
                fn(c, q)
            b.record()
            sync()
            t = a.elapsed_time(b) * 1e3
        else:
            t0 = time.perf_counter()
            for c in caches:
                fn(c, q)
            t = (time.perf_counter() - t0) * 1e6
        if i >= warm:
            pipe.append(t / len(caches))
    for i in range(warm + steps):
        sync()
        t0 = time.perf_counter()
        for c in caches:
            fn(c, q)
            sync()
        if i >= warm:
            hand.append((time.perf_counter() - t0) * 1e6 / len(caches))
    return statistics.median(pipe), statistics.median(hand), min(pipe), min(hand)


def timed_graph(fn, caches, q, steps, warm):
    """The same two times with the kernels recorded as CUDA graphs."""
    for c in caches[:2]:
        fn(c, q)
    torch.cuda.synchronize()
    whole, keep = torch.cuda.CUDAGraph(), []
    with torch.cuda.graph(whole):
        keep.append([fn(c, q) for c in caches])
    each = []
    for c in caches:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=whole.pool()):
            keep.append(fn(c, q))
        each.append(g)
    pipe, hand = [], []
    for i in range(warm + steps):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); whole.replay(); b.record()
        torch.cuda.synchronize()
        if i >= warm:
            pipe.append(a.elapsed_time(b) * 1e3 / len(caches))
    for i in range(warm + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for g in each:
            g.replay()
            torch.cuda.synchronize()
        if i >= warm:
            hand.append((time.perf_counter() - t0) * 1e6 / len(caches))
    return statistics.median(pipe), statistics.median(hand), min(pipe), min(hand)


def stream_read(dev, cuda, gb=4.0):
    """Bytes per second of plain reading (sum of a large f32 array): what `efficiency` is compared with, besides the data sheet."""
    x = torch.ones(int(gb * 2 ** 30 / 4) if cuda else 2 ** 22, device=dev)
    best = 1e9
    for _ in range(8):
        if cuda:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); x.sum(); b.record(); torch.cuda.synchronize()
            best = min(best, a.elapsed_time(b) / 1e3)
        else:
            t = time.perf_counter(); x.sum(); best = min(best, time.perf_counter() - t)
    return x.numel() * 4 / best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=list(SHAPES))
    p.add_argument("--contexts", type=int, nargs="+", default=[1, 128, 1024, 2048, 4096, 8192, 16384, 32768, 44352, 65536, 131072])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    p.add_argument("--dtypes", nargs="+", default=["float16"])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--modes", nargs="+", default=["eager", "graph"])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory", type=float, default=0.8, help="largest share of the card's memory for the caches")
    a = p.parse_args()
    dev, cuda = torch.device(a.device), a.device == "cuda"
    total = torch.cuda.get_device_properties(0).total_memory if cuda else 2 ** 30
    out = dict(what="KV scan of one full-attention layer, one new token per conversation; microseconds per layer", host=platform.node(),
               job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, device=torch.cuda.get_device_name(0) if cuda else "cpu", memory_bytes=total,
               steps=a.steps, plain_read_bytes_per_s=stream_read(dev, cuda), rows=[])
    if cuda:
        import subprocess
        q = "name,driver_version,clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem,power.limit"
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().split("\n")
    with torch.inference_mode():
        for m in a.models:
            s = SHAPES[m]
            for dt in a.dtypes:
                dtype = getattr(torch, dt)
                for B in a.batches:
                    for T in a.contexts:
                        n = kv_bytes(s, T, B, 2)
                        if n * s["layers"] > a.memory * total:
                            continue
                        caches, q = alloc(s, T, B, dtype, dev)
                        for v in a.variants:
                            if v == "sdpa" and (s["kind"] != "kv" or s["sink"]):
                                continue                                         # torch's function has no sink and no latent form
                            fn = lambda c, q, f=VARIANTS[v]: f(s, c, q)
                            for mode in a.modes:
                                if mode == "graph" and not cuda:
                                    continue
                                try:
                                    res = timed_graph(fn, caches, q, a.steps, 5) if mode == "graph" else timed(fn, caches, q, a.steps, 5, cuda)
                                except torch.cuda.OutOfMemoryError:
                                    torch.cuda.empty_cache()
                                    continue
                                pipe, hand, pmin, hmin = res
                                r = dict(model=m, dtype=dt, batch=B, context=T, variant=v, mode=mode, kv_bytes=n, pipelined_us=round(pipe, 2),
                                         handshake_us=round(hand, 2), pipelined_min_us=round(pmin, 2), handshake_min_us=round(hmin, 2),
                                         read_GB_per_s=round(n / pipe / 1e3, 1))
                                out["rows"].append(r)
                                print(json.dumps(r), flush=True)
                        del caches, q
                        if cuda:
                            torch.cuda.empty_cache()
                        open(a.out, "w").write(json.dumps(out, indent=1))
    print(f"plain read {out['plain_read_bytes_per_s'] / 1e9:.0f} GB/s")


if __name__ == "__main__":
    main()
