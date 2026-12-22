#!/usr/bin/env python3
"""G0 / G6: read a prompt with GPT-OSS-20B on one GPU, write the decode state for the wafer, and answer greedily on the GPU from the same state.

    python gpu/prefill_export.py --model DIR --prompts a.json b.json --out DIR --new 200
    python gpu/prefill_export.py --tiny --prompts ... --out DIR           # random tiny model on the CPU, to test the script

Arithmetic "hf-bf16": Hugging Face's implementation, experts dequantised from MXFP4 to BF16 (exact), everything in BF16, softmax in f32.  That is 42 GB of
weights, so it needs an 80 GB card: one 80 GB GPU costs the same as one 40 GB GPU and half of two.  The prompt goes through in chunks because
Hugging Face's attention for this model builds the whole score matrix.
Output per prompt: OUT/NAME/ (a State of prompt[:-1], vdd/state.py) and OUT/NAME.json with times and the GPU's own tokens."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vdd.export_hf import export                                    # noqa: E402

NAME, REVISION = "openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"


def load(a):
    from transformers import AutoModelForCausalLM, GptOssConfig, GptOssForCausalLM
    if a.tiny:
        torch.manual_seed(0)
        c = GptOssConfig(num_hidden_layers=4, hidden_size=128, intermediate_size=64, num_local_experts=4, num_experts_per_tok=2, num_attention_heads=8,
                         num_key_value_heads=2, head_dim=64, vocab_size=201088, sliding_window=128)
        return GptOssForCausalLM(c).eval().to(torch.bfloat16)
    from transformers import Mxfp4Config
    return AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager",
                                                quantization_config=Mxfp4Config(dequantize=True)).eval()


def chunk_for(T, heads, budget):
    """Positions per forward so that the f32 score matrix of one layer and its softmax stay below `budget` bytes."""
    return max(32, min(2048, int(budget / (3 * 4 * heads * max(T, 1)))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--new", type=int, default=200)
    p.add_argument("--budget", type=float, default=12e9)
    a = p.parse_args()
    from transformers import DynamicCache
    cuda = not a.tiny
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    t0 = time.monotonic()
    m = load(a)
    dev = m.device
    info = dict(host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, transformers=__import__("transformers").__version__,
                device=torch.cuda.get_device_name(0) if cuda else "cpu", memory_bytes=torch.cuda.get_device_properties(0).total_memory if cuda else 0,
                model_load_s=round(time.monotonic() - t0, 1), dtype=str(m.dtype), arithmetic="hf-bf16", attention=m.config._attn_implementation)
    print(json.dumps(info), flush=True)
    eos = {200002, 199999, 200012}                                  # the wafer's stop tokens
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in a.prompts:
        t = json.loads(Path(f).read_text())
        P = [int(x) for x in t["prompt"]]
        head, name = P[:-1], Path(f).stem
        cache = DynamicCache(config=m.config)
        ch = chunk_for(len(head), m.config.num_attention_heads, a.budget)
        with torch.inference_mode():
            sync()
            t1 = time.monotonic()
            for i in range(0, len(head), ch):
                m(torch.tensor([head[i:i + ch]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
            sync()
            t2 = time.monotonic()
            st = export(cache, head, NAME, REVISION, "hf-bf16")
            t3 = time.monotonic()
            st.save(Path(a.out) / name)
            t4 = time.monotonic()
            tok, out, gaps = P[-1], [], []
            while len(out) < a.new:
                y = m(torch.tensor([[tok]], device=dev), past_key_values=cache, use_cache=True).logits[0, -1].float()
                top = y.topk(2)
                tok = int(y.argmax())
                out.append(tok)
                gaps.append(round(float(top.values[0] - top.values[1]), 4))
                if tok in eos:
                    break
            sync()
            t5 = time.monotonic()
        rec = t.get("generated")
        same = None if rec is None else next((i for i, (x, y) in enumerate(zip(out, rec)) if x != y), min(len(out), len(rec)))
        r = dict(info, prompt=name, prompt_tokens=len(P), chunk=ch, prefill_s=round(t2 - t1, 4), to_cpu_s=round(t3 - t2, 4), save_s=round(t4 - t3, 4), state_bytes=st.nbytes,
                 decode_s=round(t5 - t4, 4), generated=out, top2_gap=gaps, equal_to_wafer_until=same,
                 peak_memory=torch.cuda.max_memory_allocated() if cuda else 0)
        Path(a.out, name + ".json").write_text(json.dumps(r))
        print(json.dumps({k: v for k, v in r.items() if k not in ("generated", "top2_gap", *info)}), flush=True)
        del cache, st


if __name__ == "__main__":
    main()
