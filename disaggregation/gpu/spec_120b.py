#!/usr/bin/env python3
"""B2: GPT-OSS-120B on four A100 with vLLM, alone and with what the GPUs can do by themselves (EAGLE-3 head, guesses from the text), on the judged prompts of B1.

    python3 gpu/spec_120b.py --model DIR --answers answers.json --method none|eagle3|ngram --k 5 [--head DIR] --tp 4 --out f.json

First every judged prompt, up to 32 at a time: tokens per pass by category (what is accepted does not depend on the batch).  Then `--single` prompts one after the other: ms per token for one user, from the first to the last token of an answer.
Greedy.  The answers are compared with those of B1: they need not be equal to the last token, since passes of several tokens round differently, and the share of equal prefixes is reported."""
import argparse
import json
import os
import platform
import statistics

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--answers", required=True); p.add_argument("--out", required=True); p.add_argument("--method", default="none"); p.add_argument("--k", type=int, default=0); p.add_argument("--head")
    p.add_argument("--tp", type=int, default=4); p.add_argument("--max-new", type=int, default=1024); p.add_argument("--max-len", type=int, default=16384); p.add_argument("--single", type=int, default=20); p.add_argument("--single-new", type=int, default=400)
    a = p.parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    A = [r for r in json.load(open(a.answers))["answers"] if r["use"] == "judge" and len(r["answer"]) > 4]
    kw = {}
    if a.method == "eagle3":
        kw = dict(speculative_config=dict(method="eagle3", model=a.head, num_speculative_tokens=a.k))
    elif a.method == "ngram":
        kw = dict(speculative_config=dict(method="ngram", num_speculative_tokens=a.k, prompt_lookup_max=3, prompt_lookup_min=1))
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len, gpu_memory_utilization=0.9, max_num_seqs=32, enable_prefix_caching=False, disable_log_stats=False, seed=0, **kw)
    out = dict(what="GPT-OSS-120B alone or with the GPUs' own speculation", vllm=vllm.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(0), gpus=a.tp, method=a.method, k=a.k, head=os.path.basename((a.head or "").rstrip("/")),
               categories={}, single=[])

    def counters():
        c = {}
        for m in llm.get_metrics():
            if "spec_decode" in m.name and hasattr(m, "value"):
                c[m.name.split(":")[-1]] = c.get(m.name.split(":")[-1], 0) + m.value
        return c

    def run(rows, new):
        b = counters()
        g = llm.generate([TokensPrompt(prompt_token_ids=r["prompt"]) for r in rows], SamplingParams(temperature=0, max_tokens=new, detokenize=False), use_tqdm=False)
        e = counters()
        return g, {k: e[k] - b.get(k, 0) for k in e}
    run(A[:4], 64)                                                          # warm
    for c in sorted({r["category"] for r in A}):
        rows = [r for r in A if r["category"] == c]
        g, d = run(rows, a.max_new)
        same = [next((i for i, (x, y) in enumerate(zip(q.outputs[0].token_ids, r["answer"])) if x != y), min(len(q.outputs[0].token_ids), len(r["answer"]))) / max(1, min(len(q.outputs[0].token_ids), len(r["answer"]))) for q, r in zip(g, rows)]
        x = dict(prompts=len(rows), tokens=sum(len(q.outputs[0].token_ids) for q in g), equal_prefix=round(statistics.mean(same), 3), **d)
        if d.get("spec_decode_num_drafts"):
            x["tokens_per_pass_with_drafts"] = round(1 + d["spec_decode_num_accepted_tokens"] / d["spec_decode_num_drafts"], 3)
        out["categories"][c] = x
        print(c, json.dumps(x), flush=True)
    step = max(1, len(A) // a.single)
    for r in A[::step][:a.single]:
        g, d = run([r], a.single_new)
        m, n = g[0].metrics, len(g[0].outputs[0].token_ids)
        if n > 20:
            out["single"].append(dict(id=r["id"], category=r["category"], prompt=len(r["prompt"]), tokens=n, ms_per_token=round(1e3 * (m.last_token_ts - m.first_token_ts) / (n - 1), 3), **d))
    v = [x["ms_per_token"] for x in out["single"]]
    out["single_ms_per_token_mean"], out["single_ms_per_token_median"] = round(statistics.mean(v), 3), round(statistics.median(v), 3)
    print("one user:", out["single_ms_per_token_mean"], "ms per token (mean of", len(v), "answers), median", out["single_ms_per_token_median"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
