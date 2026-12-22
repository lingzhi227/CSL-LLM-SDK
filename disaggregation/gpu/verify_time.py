#!/usr/bin/env python3
"""B2: how long does GPT-OSS-120B on four A100 need to check n drafts for one user? 
    PYTHONPATH=.../gpu/wafer_draft WAFER_DRAFT=head WAFER_TEXT=long.json python3 gpu/verify_time.py --model DIR --head EAGLE-DIR --n 8 --text long.json --tp 4 --out f.json        one n per start: vLLM's graphs have a fixed number of drafts
    (WAFER_DRAFT=file:/tmp/wafer_n, no --head, several n: vLLM's slow path for guesses from the text, kept as a comparison)

vLLM, one conversation, drafts from the plugin wafer_draft: real text that does not continue this one, so every pass checks n + 1 tokens and keeps one.  The time of a pass is the time between two tokens, `--steps` of them per n."""
import argparse
import json
import os
import platform
import statistics
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--head"); p.add_argument("--text", required=True); p.add_argument("--out", required=True); p.add_argument("--tp", type=int, default=4); p.add_argument("--contexts", type=int, nargs="+", default=[1024, 32768, 100000])
    p.add_argument("--n", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]); p.add_argument("--steps", type=int, default=120); p.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8])
    a = p.parse_args()
    path = os.environ["WAFER_DRAFT"].split(":", 1)[1] if ":" in os.environ["WAFER_DRAFT"] else os.devnull
    put = lambda n: open(path, "w").write(str(n))
    put(0)
    assert not a.head or len(a.n) == 1
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    d = json.load(open(a.text))
    ids = d["prompt"] if isinstance(d, dict) else d
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=131072, gpu_memory_utilization=0.9, max_num_seqs=max(a.users) + 1, enable_prefix_caching=False, seed=0,
              speculative_config=dict(method="eagle3", model=a.head, num_speculative_tokens=a.n[0]) if a.head else dict(method="ngram", num_speculative_tokens=max(a.n), prompt_lookup_max=3, prompt_lookup_min=1))
    eng = llm.llm_engine
    out = dict(what="time of a pass that checks n drafts, all wrong", vllm=vllm.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(0), gpus=a.tp, model=os.path.basename(a.model.rstrip("/")), path="fast (eagle3)" if a.head else "slow (ngram)", rows=[])
    count = 0
    for T in a.contexts:
        for U in a.users:
            if U * T > 300000:
                continue
            put(0)
            names = []
            for u in range(U):
                count += 1
                r = (7919 * count) % len(ids)
                x = (ids[r:] + ids[:r])[:T]
                eng.add_request(str(count), TokensPrompt(prompt_token_ids=x), SamplingParams(temperature=0, max_tokens=len(a.n) * (a.steps + 40) * 2 + 400, ignore_eos=True, detokenize=False)); names.append(str(count))
            have = dict.fromkeys(names, 0)
            while min(have.values()) < 16:
                for r in eng.step():
                    have[r.request_id] = len(r.outputs[0].token_ids)
            for n in a.n:
                put(n)
                t, k = [], 0
                last, h0 = None, None
                while len(t) < a.steps:
                    got = eng.step()
                    if not got:
                        continue
                    now = time.perf_counter()
                    for r in got:
                        have[r.request_id] = len(r.outputs[0].token_ids)
                    k += 1
                    if k > 20:                                              # the passes that were on their way have another n
                        if last is not None:
                            t.append(1e3 * (now - last))
                        else:
                            h0 = dict(have)
                        last = now
                made = statistics.mean(have[x] - h0[x] for x in names) / len(t)
                t.sort()
                row = dict(context=T, users=U, drafts=n, ms_per_pass=round(t[len(t) // 2], 3), p10=round(t[len(t) // 10], 3), p90=round(t[9 * len(t) // 10], 3), tokens_per_pass=round(made, 3))
                out["rows"].append(row)
                print(json.dumps(row), flush=True)
                json.dump(out, open(a.out, "w"), indent=1)
            eng.abort_request(names)
            while eng.has_unfinished_requests():
                eng.step()
