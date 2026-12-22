#!/usr/bin/env python3
"""B1, step 2 (vLLM, GPT-OSS-120B on four 40 GB cards): the big model writes its greedy answers, reasoning included.       python3 gpu/draft_answers.py --model DIR --prompts prompts.json --out answers.json --tp 4"""
import argparse
import json
import os
import platform
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--prompts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=4); p.add_argument("--max-new", type=int, default=2048); p.add_argument("--max-len", type=int, default=16384)
    a = p.parse_args()
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    P = json.load(open(a.prompts))
    rows = [r for r in P["prompts"] if len(r["prompt"]) + a.max_new <= a.max_len]
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len, gpu_memory_utilization=0.92, max_num_seqs=64, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=a.max_new, detokenize=False)
    t0 = time.time()
    got = llm.generate([TokensPrompt(prompt_token_ids=r["prompt"]) for r in rows], sp)
    dt = time.time() - t0
    for r, g in zip(rows, got):
        r["answer"], r["ended"] = list(g.outputs[0].token_ids), g.outputs[0].finish_reason
    n = sum(len(r["answer"]) for r in rows)
    json.dump(dict(P, model=os.path.basename(a.model.rstrip("/")), vllm=vllm.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), cards=a.tp, max_new=a.max_new, seconds=round(dt, 1), answers=rows), open(a.out, "w"))
    print(f"{len(rows)} answers, {n} tokens in {dt:.0f} s, {n / dt:.0f} tokens/s together; ended by themselves: {sum(r['ended'] == 'stop' for r in rows)}", flush=True)
