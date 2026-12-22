"""Mean square of every layer's MLP input per hidden dim, over calibration texts that the comparison does not use: for the format int8a.

    python energy.py --model MODEL --out energy.pt FILE.txt ..
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref.model import Model, Trace, Weights   # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=2048, help="per text")
    p.add_argument("texts", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(14)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model).expanduser() / "tokenizer.json"))
    w = Weights(a.model)
    tr = Trace(energy={})
    n = 0
    for f in a.texts:
        ids = [100000] + tok.encode(Path(f).read_text()[:40000], add_special_tokens=False).ids[:a.tokens]
        Model(w, "golden").forward(ids, tr, last_only=True)
        n += len(ids) - 1
        print(f, len(ids), flush=True)
    e = {l: v / n for l, v in tr.energy.items()}
    torch.save(e, Path(a.out).expanduser())
    for l in (0, 5, 13, 20, 26):
        s = e[l].sort(descending=True).values
        print(f"layer {l}: mean square, largest dims {[round(float(x), 1) for x in s[:4]]}, median {float(s[1024]):.3f}; predicted gain of the weighing {10 * torch.log10(2048 * e[l].sum() / e[l].sqrt().sum() ** 2):.1f} dB")
    print("DONE", n, "tokens")


if __name__ == "__main__":
    main()
