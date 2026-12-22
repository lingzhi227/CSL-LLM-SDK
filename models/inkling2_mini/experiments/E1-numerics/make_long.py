"""A long text as one user message: files one after the other, cut to n tokens. -> OUT/<n>.json = {prompt: ids, files: names}

    python make_long.py --model M --out e1/long --tokens 8192 FILE ..
"""
import argparse, json
from pathlib import Path

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tokens", type=int, required=True); ap.add_argument("files", nargs="+")
a = ap.parse_args()
tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
s = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Read these files. I will ask questions about them.\n"
used = []
for f in a.files:
    s += f"\n\n===== {Path(f).name} =====\n{Path(f).read_text(errors='replace')}"; used.append(Path(f).name)
    if len(s) > 12 * a.tokens: break
ids = tok.encode(s, add_special_tokens=False).ids
print(len(ids), "tokens,", len(s), "characters", used)
assert len(ids) >= a.tokens
out = Path(a.out) / f"{a.tokens}.json"
out.write_text(json.dumps(dict(prompt=ids[:a.tokens], files=used)))
