#!/usr/bin/env python3
"""S1, validation: the same load files that the simulation read (sim/load.py), sent to a real vLLM engine in real time, closed loop.

    python3 gpu/replay_vllm.py --model DIR --tp 1 --loads a.json b.json --out replay.json

The tokens are random numbers.  What the trace says is reused is reused: a call starts with the first `old` tokens of its conversation, the model's own answer included, followed by new ones, so vLLM's prefix cache finds
exactly that, if it is still there.  Every answer has the recorded length.  One engine for all loads; the cache is emptied between them."""
import argparse
import heapq
import json
import os
import platform
import random
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--loads", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=1); p.add_argument("--memory", type=float, default=0.93); p.add_argument("--max-len", type=int, required=True)
    p.add_argument("--seats", type=int, default=16); p.add_argument("--max-batched-tokens", type=int, default=4096)
    a = p.parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len, gpu_memory_utilization=a.memory, max_num_seqs=a.seats, enable_prefix_caching=True, max_num_batched_tokens=a.max_batched_tokens, seed=0)
    eng = llm.llm_engine
    out = dict(what="trace replay on a real vLLM engine, closed loop, real time", vllm=vllm.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(0), gpus=a.tp,
               model=os.path.basename(a.model.rstrip("/")), seats=a.seats, max_batched_tokens=a.max_batched_tokens, max_len=a.max_len, runs=[])
    sp = lambda n: SamplingParams(temperature=0, max_tokens=n, min_tokens=n, ignore_eos=True, detokenize=False)
    rnd = random.Random(0)
    fresh = lambda n: [rnd.randrange(1000, 100000) for _ in range(n)]
    for i in range(6):                                                     # warm: kernels, graphs, allocator
        eng.add_request(f"warm{i}", TokensPrompt(prompt_token_ids=fresh(3000 + 2000 * i)), sp(60))
    while eng.has_unfinished_requests():
        eng.step()
    for path in a.loads:
        load = json.load(open(path))
        llm.reset_prefix_cache()
        ep, until = load["episodes"], 60 * load["minutes"]
        rnd.seed(load["seed"])
        stream = [[] for _ in ep]                                          # all tokens of a conversation so far
        q, seq, live, rows = [], 0, {}, []
        for s, e in enumerate(ep):
            heapq.heappush(q, (e["start"], seq, s, 0)); seq += 1
        t0 = time.perf_counter()
        now = lambda: time.perf_counter() - t0
        while True:
            t = now()
            while q and q[0][0] <= min(t, until):
                at, _, s, i = heapq.heappop(q)
                n, old, o, gap, user = ep[s]["calls"][i]
                if "blocks" in ep[s]:                                     # calls that share prefixes: the same block number gives the same 512 tokens
                    tokens = []
                    for h in ep[s]["blocks"]:
                        g = random.Random(h)
                        tokens += [g.randrange(1000, 100000) for _ in range(512)]
                    tokens = (tokens + fresh(max(0, n - len(tokens))))[:n]
                else:
                    tokens = stream[s][:old] + fresh(n - min(old, len(stream[s])))
                rid = f"{os.path.basename(path)}:{s}:{i}"
                live[rid] = dict(sid=s, i=i, arrive=at, sent=now(), tokens=tokens, prompt=n, old=old, out=o, first=None)
                eng.add_request(rid, TokensPrompt(prompt_token_ids=tokens), sp(o))
            if not live:
                if not q or q[0][0] > until:
                    break
                time.sleep(max(0.0, min(0.05, q[0][0] - now())))
                continue
            for r in eng.step():
                c, t = live[r.request_id], now()
                if c["first"] is None and r.outputs[0].token_ids:
                    c["first"] = t
                    c["hit"] = r.num_cached_tokens or 0
                if r.finished:
                    del live[r.request_id]
                    ids = list(r.outputs[0].token_ids)
                    stream[c["sid"]] = c.pop("tokens") + ids
                    rows.append(dict(sid=c["sid"], i=c["i"], arrive=round(c["arrive"], 4), late=round(c["sent"] - c["arrive"], 4), ttft=round(c["first"] - c["arrive"], 4), total=round(t - c["arrive"], 4),
                                     tpot=round((t - c["first"]) / (len(ids) - 1), 6) if len(ids) > 1 else None, hit=c["hit"], old=c["old"], prompt=c["prompt"], out=len(ids)))
                    calls = ep[c["sid"]]["calls"]
                    if c["i"] + 1 < len(calls):
                        heapq.heappush(q, (t + calls[c["i"] + 1][3], seq, c["sid"], c["i"] + 1)); seq += 1
        out["runs"].append(dict(load=os.path.basename(path), trace=load["trace"], size=load["size"], minutes=load["minutes"], wall_s=round(now(), 1), calls=rows))
        json.dump(out, open(a.out, "w"))
        tt = sorted(x["ttft"] for x in rows)
        print("replay", path, len(rows), "calls, ttft mean", round(sum(tt) / len(tt), 3), "median", tt[len(tt) // 2], "wall", round(now(), 1), flush=True)
