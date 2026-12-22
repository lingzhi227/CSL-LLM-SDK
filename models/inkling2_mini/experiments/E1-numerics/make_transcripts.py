"""Greedy transcripts of the exact chain (golden) on chat prompts: the token sequences every numerics is compared on.

    python models/inkling2_mini/experiments/E1-numerics/make_transcripts.py --model MODEL --out e1/transcripts [--only NAME ..] [--threads 8]

Writes <name>.json = {effort, prompt: ids, generated: ids, text}.
"""
import argparse, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.ref.checkpoint import Checkpoint   # noqa: E402
from models.inkling2_mini.ref.model import Model, Weights    # noqa: E402

PROMPTS = {                                           # name: (thinking effort, text, most new tokens)
    "chat_lisbon": (0.2, "I have one free afternoon in Lisbon. What should I do, and in what order?", 500),
    "json_tool": (0.1, "Return a JSON object with the fields name, capital, population_millions and languages for Switzerland, Japan and Brazil. Output only the JSON.", 400),
    "math_trains": (0.9, "Two trains start 300 km apart and drive toward each other at 70 km/h and 80 km/h. A bird flies at 120 km/h back and forth between them until they "
                    "meet. How far does the bird fly, and how far has it flown when it reaches the second train for the first time?", 600),
    "chinese_history": (0.2, "请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", 400),
    "code_lru": (0.2, "Write a Python class implementing an LRU cache with O(1) get and put, then explain how it works.", 600),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--out", required=True); p.add_argument("--only", nargs="*"); p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = Weights(Checkpoint(a.model))
    for name, (effort, text, n) in PROMPTS.items():
        if a.only and name not in a.only or (out / f"{name}.json").exists(): continue
        s = f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|><|content_text|>{text}<|end_message|>"           # chat_template.jinja
        prompt = tok.encode(s, add_special_tokens=False).ids
        m = Model(w, "golden"); t = time.time(); first = []

        def seen(x):
            if len(first) < 2: first.append(time.time())
            if len(first) == 2 and not seen.told: seen.told = True; print(name, f"{len(prompt)} prompt tokens {first[0] - t:.1f} s, one token {first[1] - first[0]:.2f} s", flush=True)
        seen.told = False
        gen = m.generate(prompt, n, stop=(200006,), on_token=seen)
        (out / f"{name}.json").write_text(json.dumps(dict(effort=effort, prompt=prompt, generated=gen, text=tok.decode(gen, skip_special_tokens=False)), ensure_ascii=False, indent=1))
        print(name, len(prompt), "+", len(gen), f"tokens, {(time.time() - first[0]) / max(1, len(gen) - 1):.3f} s/token", flush=True)
        print("   ", repr(tok.decode(gen, skip_special_tokens=False)[:300]), flush=True)


if __name__ == "__main__": main()
