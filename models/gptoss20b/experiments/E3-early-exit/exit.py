"""E3: how early is the next token decided? After each layer, the final norm and the vocabulary head applied to the hidden vector (no
training, the checkpoint's own weights): how often is its argmax the final one? Golden chain, on the wafer's own answers.

    python exit.py --model MODEL --tokens wafer-hw-001.json --out exit.json

Why: the wafer's regions hold 6 layers each. A head at the end of region 1 or 2 could hand the driver a guess one or two region passes before
the result. The result also says how often that guess would be right when a lookup in the conversation has none, or has another one.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gptoss20b.ref.model import Model, Weights      # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tokens", required=True)
p.add_argument("--layers", type=int, nargs="+", default=[5, 11, 13, 15, 17, 19, 21, 22])
p.add_argument("--out", required=True)
a = p.parse_args()
m = Model(Weights(a.model, verbose=False), "golden")
head = m.w.head.float().T
res = {}


def top(h):
    x, _ = m._norm(h, m.w.norm)
    return torch.cat([(x[i:i + 256] @ head).argmax(-1) for i in range(0, len(x), 256)])


def lookup(full, n):
    """The token csl/lookup.csl would guess after the n known tokens full[:n], and the length of the match (0: none)."""
    for k in (3, 2, 1):
        t = full[n - k:n]
        for i in range(n - 1, k - 1, -1):
            if full[i - k:i] == t:
                return full[i], k
    return None, 0


for name, r in json.loads(Path(a.tokens).read_text()).items():
    m.reset()
    P, G = r["prompt"], r["generated"]
    got = {}
    z = m.forward(P + G[:-1], on_layer=lambda l, h: got.__setitem__(l, top(h[len(P) - 1:])) if l in a.layers else None)
    final = z[len(P) - 1:].argmax(-1)
    G_t = torch.tensor(G)
    look = [lookup(P + G, len(P) + i) for i in range(len(G))]
    lk = [k for _, k in look]
    ok = torch.tensor([x == g for (x, _), g in zip(look, G)])
    rec = dict(tokens=len(G), golden_equal=float((final == G_t).float().mean()),
               exit={l: round(float((got[l] == G_t).float().mean()), 3) for l in a.layers},
               lookup={k: dict(share=round(lk.count(k) / len(G), 3), right=round(float(ok[[i for i, x in enumerate(lk) if x == k]].float().mean()), 3) if k in lk else None)
                       for k in (3, 2, 1, 0)},
               exit_by_lookup={l: {k: round(float((got[l] == G_t)[[i for i, x in enumerate(lk) if x == k]].float().mean()), 3) for k in (3, 2, 1, 0) if k in lk}
                               for l in a.layers})
    res[name] = rec
    print(name, json.dumps(rec), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
