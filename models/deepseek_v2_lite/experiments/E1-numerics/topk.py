"""First choices of one chain at every step of the wafer's own answers, for putting 8-bit weight formats on the gate's yardstick.

    python topk.py --dev cuda --model MODEL --tokens walk_tokens.json service_record.jsonl --quant int8cb --out int8cb.pt

The chain is golden (f32 everywhere, ref/reader.py) with the experts' matrices in --quant (ref/formats.py). It reads the prompt and the wafer's
tokens (teacher forcing), so every chain is judged at the same steps after the same text. Saves per text the K best logits and their ids;
judge.py compares chains with golden (--quant none) by the rule of tests/gate.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref.reader import Reader                     # noqa: E402


def load(paths):
    runs = {}
    for p in map(Path, paths):
        if p.suffix == ".jsonl":                                          # the service's record (serve/main.py --record)
            runs.update({f"service {i + 1}": json.loads(x) for i, x in enumerate(p.read_text().splitlines())})
        else:
            runs.update(json.loads(p.read_text()))
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", nargs="+", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--quant", default="none")
    p.add_argument("--dev", default="cuda")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    runs = {n: r for n, r in load(a.tokens).items() if not a.only or n in a.only}
    t = time.time()
    reader = Reader(a.model, a.dev, a.quant)
    rows = reader.read([r["prompt"] + r["generated"][:-1] for r in runs.values()], [len(r["prompt"]) - 1 for r in runs.values()])
    texts = {}
    for (name, r), row in zip(runs.items(), rows):
        v, i = torch.topk(row, a.k)
        texts[name] = dict(values=v, indices=i.int(), generated=torch.tensor(r["generated"], dtype=torch.int32))
    torch.save(dict(quant=a.quant, k=a.k, texts=texts, worst=reader.worst), a.out)
    print(f"DONE {a.quant}: {len(texts)} texts, {sum(len(x['generated']) for x in texts.values())} steps, {time.time() - t:.0f} s, GPU against CPU {reader.worst}", flush=True)


if __name__ == "__main__":
    main()
