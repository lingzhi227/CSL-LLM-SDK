#!/usr/bin/env python3
"""S1 inputs: what a GPU server does for several long conversations at once, vLLM engine driven step by step.

    python3 gpu/vllm_serve.py --model DIR --text ids.json --out f.json --tp 1 --write-contexts 8192 65536 --batches 1 4 8 --old 0 58112 --new 1024 9728

write: B conversations of T tokens, different texts.  All are read first; when every one of them has written 16 tokens, the time of the next --steps tokens is taken, and no prompt is being read in that time.
       ms_per_step is the time between two tokens of ONE conversation while all B write; tokens_per_s is the sum.  "does not fit" if a conversation made no progress in the window.
uneven: the same for conversations of different lengths (added after the second validation of S1, which showed that GPT-OSS is up to 15 % slower then than at the mean length)
mix:   B conversations write at T tokens while another prompt of --mix-new tokens is read from empty: the time of the engine's steps in which it does both.
read:  a conversation with `old` tokens in the cache gets `new` more.  Two ways: the engine's prefix cache (`cached` says how many tokens it really took from it), and the difference of two prompts read
       from empty, time(old + new) - time(old), which works for every model.  The time is from the request to the first token, one request at a time, median of three different texts."""
import argparse
import json
import os
import platform
import statistics
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--write-contexts", type=int, nargs="*", default=[8192, 65536])
    p.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    p.add_argument("--old", type=int, nargs="*", default=[0, 8192, 32768, 58112])
    p.add_argument("--new", type=int, nargs="*", default=[1024, 4096, 9728])
    p.add_argument("--mix-contexts", type=int, nargs="*", default=[]); p.add_argument("--mix-batches", type=int, nargs="*", default=[]); p.add_argument("--mix-new", type=int, nargs="*", default=[32768])
    p.add_argument("--uneven", nargs="*", default=[], help="conversations of different lengths that write together, e.g. 120000,8192,8192")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--memory", type=float, default=0.93)
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--max-batched-tokens", type=int, default=4096, help="tokens of one engine step; the replay uses the same value, so that the tables fit it")
    p.add_argument("--max-len", type=int, default=0)
    a = p.parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    need = max([t + 3000 for t in a.mix_contexts] + [n + 16 for n in a.mix_new if a.mix_contexts] + [t + a.steps + 400 for t in a.write_contexts] + [o + n + 16 for o in a.old for n in a.new] + [4096])
    uneven = [[int(x) for x in s.split(",")] for s in a.uneven]
    need = max([need] + [max(u) + a.steps + 400 for u in uneven])
    need = min(need, a.max_len) if a.max_len else need
    t0 = time.time()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=need, gpu_memory_utilization=a.memory, max_num_seqs=max(a.batches + a.mix_batches + [len(u) for u in uneven] + [1]) + 1, enable_prefix_caching=not a.no_prefix_cache, max_num_batched_tokens=a.max_batched_tokens, seed=0)
    eng = llm.llm_engine
    out = dict(what="a GPU server for several long conversations, vLLM stepped by hand", vllm=vllm.__version__, torch=torch.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"),
               gpu=torch.cuda.get_device_name(0), gpus=a.tp, memory_bytes=torch.cuda.get_device_properties(0).total_memory, model=os.path.basename(a.model.rstrip("/")), start_s=round(time.time() - t0, 1),
               prefix_cache=not a.no_prefix_cache, max_batched_tokens=a.max_batched_tokens, write=[], read=[], mix=[], uneven=[])
    ids = [int(x) for x in json.load(open(a.text))["prompt"]]
    count = [0]

    def text(T, k):                                                    # a different text for every k: another start, and the first 64 tokens are k's own
        r = (7919 * k + 13) % len(ids)
        x = ids[r:] + ids[:r]
        return [ids[(31 * k + i * (k + 3)) % len(ids)] for i in range(64)] + (x * (T // len(x) + 1))[:T - 64]

    def add(tokens, new):
        count[0] += 1
        eng.add_request(str(count[0]), TokensPrompt(prompt_token_ids=tokens), SamplingParams(temperature=0, max_tokens=new, min_tokens=new, ignore_eos=True, detokenize=False))
        return str(count[0])

    def save(kind, row):
        out[kind].append(row)
        print(kind, json.dumps(row), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)

    def one(tokens):                                                   # seconds to the first token, tokens taken from the cache
        t, _ = time.perf_counter(), add(tokens, 1)
        while True:
            for r in eng.step():
                if r.finished:
                    return time.perf_counter() - t, r.num_cached_tokens or 0
    k = 1000
    one(text(2048, 1)); one(text(2048, 2))                             # warm
    for u in uneven:                                                    # as `write`, but every conversation has its own length
        k += len(u)
        mine = [add(text(T, k + i), min(4000, need - T - 8)) for i, T in enumerate(sorted(u, reverse=True))]      # the longest is read first, so that the short ones do not run out of room
        have, ok = dict.fromkeys(mine, 0), True
        while min(have.values()) < 16 and ok:
            for r in eng.step():
                have[r.request_id] = len(r.outputs[0].token_ids)
            ok = not (min(have.values()) == 0 and max(have.values()) > 3000)
        if ok:
            base, t1 = dict(have), time.perf_counter()
            while max(have[i] - base[i] for i in mine) < a.steps:
                for r in eng.step():
                    have[r.request_id] = len(r.outputs[0].token_ids)
            dt, made = time.perf_counter() - t1, [have[i] - base[i] for i in mine]
            ok = min(made) > 0.8 * a.steps
        save("uneven", dict(contexts=sorted(u, reverse=True), conversations=len(u), ms_per_step=round(1e3 * dt / statistics.mean(made), 3), steps=a.steps) if ok else dict(contexts=u, error="does not fit"))
        eng.abort_request(mine)
        while eng.has_unfinished_requests():
            eng.step()
    for T in a.write_contexts:
        for B in a.batches:
            if T + a.steps + 100 > need:
                break
            k += B
            mine = [add(text(T, k + i), 4000 if T + 4000 < need else need - T - 8) for i in range(B)]
            have = dict.fromkeys(mine, 0)
            start, first_all = time.perf_counter(), None
            ok = True
            while min(have.values()) < 16:
                for r in eng.step():
                    have[r.request_id] = len(r.outputs[0].token_ids)
                if min(have.values()) == 0 and max(have.values()) > 300:
                    ok = False                                          # some conversation never starts: no room
                    break
            if ok:
                read_s = time.perf_counter() - start
                base, stamps, t1 = dict(have), [], time.perf_counter()
                last = t1
                while max(have[i] - base[i] for i in mine) < a.steps:
                    got = eng.step()
                    for r in got:
                        have[r.request_id] = len(r.outputs[0].token_ids)
                    if got:
                        stamps.append(time.perf_counter() - last); last = time.perf_counter()
                dt, made = time.perf_counter() - t1, [have[i] - base[i] for i in mine]
                ok = min(made) > 0.8 * a.steps
            eng.abort_request(mine)
            while eng.has_unfinished_requests():
                eng.step()
            save("write", dict(context=T, conversations=B, ms_per_step=round(1e3 * dt / statistics.mean(made), 3), tokens_per_s=round(sum(made) / dt, 1), steps=a.steps, read_all_s=round(read_s, 2)) if ok
                 else dict(context=T, conversations=B, error="does not fit"))
            if not ok:
                break
    for T in a.mix_contexts:
        for B in a.mix_batches:
            k += 100
            mine = [add(text(T, k + i), 2500) for i in range(B)]
            have, ok = dict.fromkeys(mine, 0), True
            while min(have.values()) < 16 and ok:
                for r in eng.step():
                    have[r.request_id] = len(r.outputs[0].token_ids)
                ok = not (min(have.values()) == 0 and max(have.values()) > 600)
            for R in a.mix_new if ok else []:
                k += 1
                for _ in range(20):                                     # quiet steps before
                    for r in eng.step():
                        have[r.request_id] = len(r.outputs[0].token_ids)
                new, t0, h0, done = add(text(R, k + 50), 1), time.perf_counter(), dict(have), False
                while not done:
                    for r in eng.step():
                        if r.request_id == new:
                            done = r.finished
                        else:
                            have[r.request_id] = len(r.outputs[0].token_ids)
                dt, n = time.perf_counter() - t0, statistics.mean(have[i] - h0[i] for i in mine)
                save("mix", dict(context=T, conversations=B, read=R, seconds=round(dt, 4), steps=round(n, 2), ms_per_step=round(1e3 * dt / max(n, 1), 2)))
            if not ok:
                save("mix", dict(context=T, conversations=B, error="does not fit"))
            eng.abort_request(mine)
            while eng.has_unfinished_requests():
                eng.step()
    k += 1000                                                          # texts that the write part has not used: its conversations may still be in the prefix cache
    for old in a.old:
        for new in a.new:
            if old + new + 2 > need:
                continue
            hit, cached, whole, short = [], [], [], []
            for rep in range(3):
                k += 1
                x = text(old + new, k)
                if old:
                    short.append(one(x[:old])[0])                       # fills the cache as well
                t, c = one(x)
                (hit if old else whole).append(t); cached.append(c)
                if old:
                    k += 1
                    whole.append(one(text(old + new, k))[0])
            m = statistics.median
            save("read", dict(old=old, new=new, from_empty_s=round(m(whole), 4), old_alone_s=round(m(short), 4) if short else 0, difference_s=round(m(whole) - (m(short) if short else 0), 4),
                              with_prefix_cache_s=round(m(hit), 4) if hit else None, cached=int(m(cached))))
