"""How many guesses of the drafter are right in a row? At every token of recorded answers a chain of guesses is made from there and compared with what the answer says next.

    python measure.py --model SMALL --q4 Q --drafter model.safetensors --tokens tokens.json [--texts ..] [--depth 20] [--chain golden] [--dev cuda] --out FILE

FILE: per text the generated tokens and, for every one of them, the chain of guesses that starts from it (`guess`) and how many are right before the first wrong one (`right`; the answer's end cuts it:
`left` tokens follow). --raw: the target's hidden vector before its last norm goes in, to see that the norm belongs there.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.config import G                                       # noqa: E402
from models.gemma4.ref.drafter import LAST, Drafter, keys_values         # noqa: E402
from models.gemma4.ref.model import Model, Weights, read_whole           # noqa: E402

p = argparse.ArgumentParser()
for k in ("model", "q4", "drafter", "tokens", "out"): p.add_argument("--" + k, required=True)
p.add_argument("--texts", nargs="*"); p.add_argument("--depth", type=int, default=20); p.add_argument("--chain", default="golden"); p.add_argument("--dev", default="cuda"); p.add_argument("--raw", action="store_true")
p.add_argument("--see", nargs="*", default=["0:0"], help="FAR:NEAR, so many of the last positions the drafter's full-attention layer and its window layers see (0: all); several: one record per text and pair")
p.add_argument("--heads", nargs="*", default=["own"], choices=["own", "table", "normed"], help="what chooses the guess: the drafter's own head, or the target's vocabulary table on the drafter's output (normed: after the target's last norm)")
p.add_argument("--keep", help="also write the drafter's inputs there: per text the target's last hidden vectors, keys and values of the answer and up to --before positions of the prompt (for fit.py)")
p.add_argument("--before", type=int, default=1100)
p.add_argument("--half", action="store_true"); p.add_argument("--noise", type=float, default=0.0)
a = p.parse_args()
t0 = time.time()
runs = {}
for r in json.loads(Path(a.tokens).read_text())["runs"]:
    if r["tokens"] and (not a.texts or r["text"] in a.texts): runs.setdefault(r["text"], r)
runs = list(runs.values())
w = Weights(a.model, a.q4, dev=a.dev)
m = Model(w, a.chain)
kept, kv = {}, [{} for _ in runs]


def look(j, l, h):
    """the inputs of the target's last two layers, and its last output"""
    if l in LAST.values():
        ks = [keys_values(m, l, kept[j][s:s + 8192].to(a.dev), s) for s in range(0, len(h), 8192)]
        kv[j][G.full(l)] = tuple(torch.cat(x).half().cpu() for x in zip(*ks))        # f16, as the wafer keeps them
    if l >= min(LAST.values()) - 1: kept[j] = h.clone()


ids = [r["prompt_ids"] + r["tokens"] for r in runs]
for _ in read_whole(w, [(a.chain, x, len(x) - 1) for x in ids], look=look, log=lambda l: l % 5 or print(f"layer {l}: {time.time() - t0:.0f} s", flush=True)): pass
d = Drafter(a.drafter, a.dev, a.half, a.noise)
if a.keep:
    out = []
    for j, r in enumerate(runs):
        n0 = len(r["prompt_ids"]); s = max(0, n0 - a.before)
        with torch.inference_mode(): h = m.norm(kept[j][s:].to(a.dev), w.small("norm.weight")).half().cpu()
        out.append(dict(text=r["text"], ids=ids[j], prompt=n0, start=s, h=h.clone(), kv={f: tuple(v[s:].clone() for v in kv[j][f]) for f in (False, True)}))
    torch.save(out, a.keep)
    print("kept", len(out), "texts", flush=True)
res, seen = [], {}
table = torch.cat([torch.from_numpy(w.q4.weight("embed_tokens.weight", m.num, s, min(s + 16384, G.vocab))).to(a.dev) for s in range(0, G.vocab, 16384)]).T if set(a.heads) - {"own"} else None


def embed(tokens):
    """[B, 2816], scaled; one row of the 4-bit table per token"""
    for t in set(tokens) - set(seen): seen[t] = torch.from_numpy(w.q4.weight("embed_tokens.weight", m.num, t, t + 1)[0]) * G.embed_scale
    return torch.stack([seen[t] for t in tokens]).to(a.dev)


with torch.inference_mode():
    for j, r in enumerate(runs):
        n0, T, x = len(r["prompt_ids"]), len(r["tokens"]), ids[j]
        cache = {f: tuple(v.to(a.dev).float() for v in kv[j][f]) for f in (False, True)}
        pos = torch.arange(n0, n0 + T, device=a.dev)                     # the tokens from which chains start
        for see, head in ((s, k) for s in a.see for k in a.heads):
            far, near = map(int, see.split(":"))
            h = kept[j][n0 - 1:n0 + T - 1].to(a.dev)
            h = h if a.raw else m.norm(h, w.small("norm.weight"))
            last, chains = x[n0:], []
            for _ in range(a.depth):
                z, h = d.step(embed(last), h, pos, cache, far, near)
                if head != "own": z = (h if head == "table" else m.norm(h, w.small("norm.weight"))) @ table
                last = z.argmax(-1).tolist(); chains.append(last)
            chains = list(map(list, zip(*chains)))
            right = []
            for i, c in enumerate(chains):
                k = 0
                while k < len(c) and i + 1 + k < T and c[k] == r["tokens"][i + 1 + k]: k += 1
                right.append(k)
            res.append(dict(text=r["text"], prompt=n0, see=see, head=head, tokens=r["tokens"], right=right, left=[T - 1 - i for i in range(T)], guess=chains))
            first = sum(k > 0 for k in right[:-1]) / max(1, T - 1)
            print(f"{r['text']}{f', sees {see}' if see != '0:0' else ''}{f', {head}' if head != 'own' else ''}: {T} tokens after {n0}; first guess right {first:.3f}, right in a row {sum(right[:-1]) / max(1, T - 1):.2f}; {time.time() - t0:.0f} s", flush=True)
        del cache; kv[j] = None
Path(a.out).write_text(json.dumps(res) + "\n")
for see, head in ((s, k) for s in a.see for k in a.heads):
    some = [r for r in res if (r["see"], r["head"]) == (see, head)]
    print(f"all, sees {see}, head {head}:", sum(len(r["right"]) - 1 for r in some), "chains; right at depth k, of the chains that could reach it:", " ".join(f"{sum(k >= q for r in some for k in r['right']) / max(1, sum(l >= q for r in some for l in r['left'])):.3f}" for q in range(1, a.depth + 1)))
