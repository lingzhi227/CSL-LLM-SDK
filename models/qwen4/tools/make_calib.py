"""Calibration text for tools/quantize.py: local files cut into sequences of 1,024 tokens, part of them in chat format.
python make_calib.py --model M --out calib.json --n 48 FILE..   (none of these may be an evaluation text)"""
import argparse, json, random
from pathlib import Path
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--len", type=int, default=1024)
ap.add_argument("files", nargs="+")
a = ap.parse_args()
tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer-compat" / "tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
im, end = tok.token_to_id("<|im_start|>"), tok.token_to_id("<|im_end|>")
random.seed(7)
pool = []
for f in a.files:
    s = Path(f).read_text(errors="ignore")
    ids = enc(s[:400_000])
    cut = [ids[i:i + a.len] for i in range(0, len(ids) - a.len + 1, a.len)]
    random.shuffle(cut)
    k = max(1, a.n // len(a.files) + 1)
    for c in cut[:k]: pool.append((Path(f).name, c))
random.shuffle(pool)
out = []
for i, (n, c) in enumerate(pool[:a.n]):
    if i % 3 == 0:
        c = ([im] + enc("user\n") + c[:a.len // 2 - 12] + [end] + enc("\n") + [im] + enc("assistant\n")
            + [tok.token_to_id("<think>"), tok.token_to_id("</think>")] + enc("\n\n") + c[a.len // 2:])[:a.len]
    out.append(c)
Path(a.out).write_text(json.dumps(out))
print(len(out), "sequences from", sorted({n for n, _ in pool[:a.n]}))
