"""Greedy transcripts of the exact chain (golden) on chat prompts: the token sequences every numerics is compared on.

    python make_transcripts.py --model MODEL --q4 Q4 --out results/transcripts

Writes <name>.json = {prompt: ids, generated: ids, text}.
"""
import argparse, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.ref.model import Model, Weights   # noqa: E402

PROMPTS = {                                           # name: (thinking, text, most new tokens)
    "chat_lisbon": (False, "I have one free afternoon in Lisbon. What should I do, and in what order?", 800),
    "code_lru": (False, "Write a Python class implementing an LRU cache with O(1) get and put, then explain how it works.", 1200),
    "math_trains": (True, "Two trains start 300 km apart and drive toward each other at 70 km/h and 80 km/h. A bird flies at 120 km/h back and forth between them until they "
                    "meet. How far does the bird fly, and how far has it flown when it reaches the second train for the first time?", 1200),
    "chinese_history": (False, "请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", 600),
    "json_tool": (False, "Return a JSON object with the fields name, capital, population_millions and languages for Switzerland, Japan and Brazil. Output only the JSON.", 600),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--q4", required=True); p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*"); p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = Model(Weights(a.model, a.q4), "golden")
    for name, (think, text, n) in PROMPTS.items():
        if a.only and name not in a.only or (out / f"{name}.json").exists(): continue
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, enable_thinking=think)
        prompt = tok(s, add_special_tokens=False)["input_ids"]
        m.reset(); t = time.time(); first = []
        gen = m.generate(prompt, n, on_token=lambda x: first.append(time.time()) if len(first) < 2 else None)
        (out / f"{name}.json").write_text(json.dumps(dict(prompt=prompt, generated=gen, text=tok.decode(gen)), ensure_ascii=False, indent=1))
        print(name, len(prompt), "+", len(gen), f"tokens, prompt {first[0] - t:.1f} s, {(time.time() - first[0]) / max(1, len(gen) - 1):.3f} s/token", flush=True)
        print("   ", repr(tok.decode(gen)[:160]), flush=True)


if __name__ == "__main__":
    main()
