"""Greedy transcripts of the exact (f32) model on chat prompts: the token sequences every numerics and format is compared on.

    python make_transcripts.py --model MODEL --out TRANSCRIPTS
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref.model import Model, Weights   # noqa: E402

PROMPTS = {
    "chat_lisbon": ("I have one free afternoon in Lisbon. What should I do, and in what order?", 400),
    "json_tool": ("Return a JSON object with the fields name, capital, population_millions and languages for Switzerland, Japan and Brazil. Output only the JSON.", 400),
    "chinese_history": ("请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", 400),
    "code_lru": ("Write a Python class implementing an LRU cache with O(1) get and put, then explain how it works.", 700),
    "math_trains": ("Two trains start 300 km apart and drive toward each other at 70 km/h and 80 km/h. A bird flies at 120 km/h back and forth between them "
                    "until they meet. How far does the bird fly, and how far has it flown when it reaches the second train for the first time?", 600),
}


def chat(text):
    return f"User: {text}\n\nAssistant:"                              # the checkpoint's chat template for one user turn, without the BOS token


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(14)
    from tokenizers import Tokenizer
    root = Path(a.model).expanduser()
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    m = Model(Weights(root), "golden")
    print("loaded", flush=True)
    for name, (text, n) in PROMPTS.items():
        if (out / f"{name}.json").exists():
            continue
        ids = tok.encode(chat(text), add_special_tokens=False).ids
        prompt = [100000] + ids
        m.reset()
        t = time.time()
        gen = m.generate(prompt, n)
        s = time.time() - t
        (out / f"{name}.json").write_text(json.dumps(dict(prompt=prompt, generated=gen, text=tok.decode(gen)), ensure_ascii=False, indent=1))
        print(name, len(prompt), "+", len(gen), f"tokens, {s / len(gen):.2f} s/token:", tok.decode(gen)[:120].replace("\n", " "), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
