#!/usr/bin/env python3
"""G1 with the model's own speculation: Qwen3.8-27B's draft layer (MTP) in vLLM, one conversation, real text.

    python3 gpu/spec_decode.py prompt  IN.json GPTOSS_DIR QWEN_DIR OUT.json       (login node: the long prompt of the CS-3 runs, put into Qwen's chat format)
    python3 gpu/spec_decode.py run --model DIR --text OUT.json --guesses 3 --tp 2 --out f.json --contexts 1024 8192 ...

Text matters here: how often a guess is right depends on it.  A context of T tokens is the question and the last part of the text before it.  Greedy, so the answer must not depend on the number of guesses; the tokens are kept
and compared by the analysis.  Reported: ms per token, tokens per step of the engine."""
import argparse
import json
import os
import platform
import sys
import time

if sys.argv[1] == "prompt":
    from transformers import AutoTokenizer
    a, b = AutoTokenizer.from_pretrained(sys.argv[3]), AutoTokenizer.from_pretrained(sys.argv[4])
    text = a.decode(json.load(open(sys.argv[2]))["prompt"], skip_special_tokens=True)
    head, tail = b.encode("<|im_start|>user\n"), b.encode("\n\nSummarise the main points of the text above in detail, in complete sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    body = b.encode(text)
    json.dump(dict(head=head, body=body, tail=tail, start=text[:200], end=text[-300:]), open(sys.argv[5], "w"))
    print(len(body), "tokens;", text[:150].replace("\n", " "))
    sys.exit()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd"); p.add_argument("--model", required=True); p.add_argument("--text", required=True); p.add_argument("--out", required=True); p.add_argument("--guesses", type=int, default=0)
    p.add_argument("--contexts", type=int, nargs="+", required=True); p.add_argument("--new", type=int, default=400); p.add_argument("--tp", type=int, default=2); p.add_argument("--memory", type=float, default=0.93)
    a = p.parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    d = json.load(open(a.text))
    kw = dict(speculative_config=dict(method="mtp", num_speculative_tokens=a.guesses)) if a.guesses else {}
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=max(a.contexts) + a.new + 16, gpu_memory_utilization=a.memory, max_num_seqs=2, enable_prefix_caching=False, disable_log_stats=False, seed=0, **kw)
    out = dict(what="one conversation, real text, the model's own draft layer", vllm=vllm.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(0), gpus=a.tp,
               model=os.path.basename(a.model.rstrip("/")), guesses=a.guesses, rows=[])
    sp = SamplingParams(temperature=0, max_tokens=a.new, min_tokens=a.new, ignore_eos=True, detokenize=False)

    def counters():
        c = {}
        for m in llm.get_metrics():
            if "spec_decode" in m.name and hasattr(m, "value"):
                c[m.name.split(":")[-1]] = c.get(m.name.split(":")[-1], 0) + m.value
        return c
    for T in a.contexts:
        ids = (d["head"] + d["body"][-(T - len(d["head"]) - len(d["tail"])):] + d["tail"])[-T:]
        for rep in (0, 1):
            before = counters()
            r = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)[0]
            after = counters()
        m, toks = r.metrics, list(r.outputs[0].token_ids)
        row = dict(context=T, tokens=len(toks), ms_per_token=round(1e3 * (m.last_token_ts - m.first_token_ts) / (len(toks) - 1), 4), **{k: after[k] - before.get(k, 0) for k in after}, ids=toks)
        drafts = row.get("spec_decode_num_drafts")
        if drafts:
            row["tokens_per_step"] = round(1 + row["spec_decode_num_accepted_tokens"] / drafts, 3)
        out["rows"].append(row)
        print("spec", json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
        json.dump(out, open(a.out, "w"))
