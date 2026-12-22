#!/usr/bin/env python3
"""G1: decoding with everything on the GPU (split b), vLLM.  Time per token of one conversation at a given context, and of several at once.

    python3 gpu/vllm_decode.py --model DIR --out f.json --contexts 1024 8192 --batches 1 4 [--tp 1] [--max-len 131072]

A request is `context` token ids from a real text (a repeated prompt file, rotated per request so that no two requests share a prefix) and `--new` generated tokens, EOS ignored,
greedy.  The time per token is (last token - first token) / (tokens - 1) on the engine's clock, so reading the prompt does not count; prefill is reported beside it.
Every point runs twice and the second one counts (kernels compiled, caches warm)."""
import argparse
import json
import os
import platform
import statistics
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True, help="json with a list 'prompt' of token ids of this model's tokenizer")
    p.add_argument("--vocab", type=int, default=0, help="take the ids modulo this: text of another tokenizer, good enough for times, not for answers")
    p.add_argument("--out", required=True)
    p.add_argument("--contexts", type=int, nargs="+", default=[1024, 8192, 32768])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    p.add_argument("--new", type=int, default=129)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-len", type=int, default=0)
    p.add_argument("--memory", type=float, default=0.92)
    p.add_argument("--trust", action="store_true")
    p.add_argument("--extra", default="{}", help="more engine arguments as JSON")
    a = p.parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    need = max(a.contexts) + a.new + 8
    t0 = time.time()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len or need, gpu_memory_utilization=a.memory, max_num_seqs=max(a.batches), enable_prefix_caching=False,
              disable_log_stats=False, trust_remote_code=a.trust, seed=0, **json.loads(a.extra))
    out = dict(what="decoding with everything on the GPU, vLLM", vllm=vllm.__version__, torch=torch.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"),
               gpu=torch.cuda.get_device_name(0), gpus=a.tp, memory_bytes=torch.cuda.get_device_properties(0).total_memory, model=os.path.basename(a.model.rstrip("/")),
               start_s=round(time.time() - t0, 1), extra=a.extra, rows=[])
    ids = [int(x) % a.vocab if a.vocab else int(x) for x in json.load(open(a.text))["prompt"]]
    sp = SamplingParams(temperature=0, max_tokens=a.new, min_tokens=a.new, ignore_eos=True, detokenize=False)

    def prompt(T, k):
        r = (997 * k + 13) % len(ids)
        x = (ids[r:] + ids[:r])
        return TokensPrompt(prompt_token_ids=(x * (T // len(x) + 1))[:T])
    for T in a.contexts:
        for B in a.batches:
            try:
                for rep in (0, 1):
                    r = llm.generate([prompt(T, 100 * rep + i) for i in range(B)], sp, use_tqdm=False)
            except Exception as e:                                  # pylint: disable=broad-except   (too long for the card: note it and go on)
                out["rows"].append(dict(context=T, batch=B, error=repr(e)[:300]))
                continue
            m = [x.metrics for x in r]
            g = lambda x, *n: next(getattr(x, k) for k in n if getattr(x, k, None) is not None)
            first = [g(x, "first_token_ts", "first_token_time") for x in m]
            last = [g(x, "last_token_ts", "finished_time") for x in m]
            n = [len(x.outputs[0].token_ids) for x in r]
            tpot = [(b - f) / (k - 1) for f, b, k in zip(first, last, n)]
            # with several requests the first ones wait while the others' prompts are read, so ms_per_token means something for one request only;
            # first_to_last_s: from the last first token to the last token, an upper bound for the time of `new` steps with all requests decoding
            start = max(first)
            row = dict(context=T, batch=B, tokens=n[0], ms_per_token=round(1e3 * statistics.median(tpot), 4), first_to_last_s=round(max(last) - start, 4),
                       ttft_s=round(max(getattr(x, "first_token_latency", 0) or 0 for x in m), 4))
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
    json.dump(out, open(a.out, "w"), indent=1)
