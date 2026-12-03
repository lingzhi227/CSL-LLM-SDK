"""Greedy transcripts of the official BF16 chain on harmony prompts: the token sequences every numerics is compared on.

    python make_transcripts.py --model ~/gptoss20b/model --out ~/gptoss20b/e1/transcripts

Writes <name>.json = {prompt: ids, generated: ids, text}. First checks the known pair Hello -> ',' -> ' World'.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ref.model import Model, Weights   # noqa: E402

PROMPTS = {
    "chat_lisbon": ("low", "I have one free afternoon in Lisbon. What should I do, and in what order?", 500),
    "code_lru": ("medium", "Write a Python class implementing an LRU cache with O(1) get and put, then explain how it works.", 1200),
    "math_trains": ("high", "Two trains start 300 km apart and drive toward each other at 70 km/h and 80 km/h. A bird flies at "
                    "120 km/h back and forth between them until they meet. How far does the bird fly, and how far has it "
                    "flown when it reaches the second train for the first time?", 1200),
    "chinese_history": ("low", "请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", 600),
    "json_tool": ("medium", "Return a JSON object with the fields name, capital, population_millions and languages for "
                  "Switzerland, Japan and Brazil. Output only the JSON.", 600),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    torch.set_num_threads(14)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = Weights(a.model)
    m = Model(w, "official")
    t = time.time()
    ids = m.generate([13225], 2)
    print("Hello ->", ids, "expected [11, 5922]", f"{time.time() - t:.1f}s", flush=True)
    assert ids == [11, 5922], "the reference does not reproduce the known pair"
    for name, (effort, text, n) in PROMPTS.items():
        if a.only and name not in a.only or (out / f"{name}.json").exists():
            continue
        prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         reasoning_effort=effort)
        prompt = list(prompt if isinstance(prompt, list) else prompt["input_ids"])
        m.reset()
        t = time.time()
        gen = m.generate(prompt, n)
        s = time.time() - t
        (out / f"{name}.json").write_text(json.dumps(dict(prompt=prompt, generated=gen, text=tok.decode(gen)),
                                                     ensure_ascii=False, indent=1))
        print(name, len(prompt), "+", len(gen), f"tokens, {s / len(gen):.2f} s/token", flush=True)


if __name__ == "__main__":
    main()
