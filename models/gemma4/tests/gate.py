"""Token gate: the exact f32 model reads the wafer's own tokens and says at every position which token it would have chosen.

    python models/gemma4/tests/gate.py --model M --q4 Q --tokens tokens.json [--chains golden grid official] [--near 0.5] [--out gate.json]

tokens.json: tests/run_wafer.py, or the service's requests.jsonl (serve/main.py --record; request NN is line NN, counted from 00).
A token passes if it is the exact model's choice (equal), or its second choice at most 0.5 logits behind (near tie); everything else is a failure.
Chains: golden = f32 arithmetic on the published BF16 weights, the yardstick; grid = the same on code x step, what the 4-bit training defines (the wafer holds these); official = BF16 arithmetic,
for comparison: how often does the reference implementation itself differ?
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.ref.model import Model, Weights                     # noqa: E402

p = argparse.ArgumentParser()
for k in ("model", "q4"): p.add_argument("--" + k, required=True)
p.add_argument("--tokens")
p.add_argument("--chains", nargs="*", default=["golden", "grid"]); p.add_argument("--near", type=float, default=0.5); p.add_argument("--out"); p.add_argument("--threads", type=int, default=10)
p.add_argument("--texts", nargs="*", help="only these"); p.add_argument("--piece", type=int, default=2048, help="tokens read at once (memory of the attention scores)")
p.add_argument("--prompts", help="directory: the exact model's state after every long prompt is kept here (made ahead with --only-prompts DIR2, json files with `prompt`)"); p.add_argument("--only-prompts"); p.add_argument("--keep", type=int, default=16384, help="keep the state after so many tokens")
p.add_argument("--dev", default="cpu", help="cpu, or a GPU of torch (mps, cuda): chains golden and grid only, 130,000 tokens in less than an hour instead of half a day")
a = p.parse_args()
torch.set_num_threads(a.threads)
w = Weights(a.model, a.q4, dev=a.dev)


def read(chain, name, ids):
    """A model that has read all ids of a prompt but the last, from its file if there is one. A long prompt takes hours: its state is kept every `--keep` tokens, and a new start goes on from there."""
    m, k = Model(w, chain), 0
    f = Path(a.prompts) / f"{name}.{chain}.pt" if a.prompts and len(ids) > a.piece else None

    def keep():
        t = f.with_suffix(".tmp"); f.parent.mkdir(exist_ok=True)
        torch.save(dict(ids=ids, state=m.state()), t); t.rename(f)
    if f and f.exists():
        d = torch.load(f)
        if d["ids"] == ids: m.restore(d["state"]); k = m.n
    while k < len(ids) - 1:
        m.forward(ids[k:min(k + a.piece, len(ids) - 1)], want_logits=False); k = m.n
        if f:
            print(f"{name} {chain}: {k} of {len(ids) - 1} tokens, {time.strftime('%T')}", flush=True)
            if k == len(ids) - 1 or k % a.keep < a.piece: keep()
    return m


if a.only_prompts:
    for f in sorted(Path(a.only_prompts).glob("*.json"), key=lambda f: f.stat().st_size):
        if not a.texts or f.stem in a.texts:
            for c in a.chains: read(c, f.stem, json.loads(f.read_text())["prompt"])
    sys.exit()
src = Path(a.tokens)                                                    # a run's tokens.json, or a service's --record (.jsonl: one request per line)
runs = ([dict(text=f"request{k:02}", guesses=r.get("guesses"), prompt_ids=r["prompt"], tokens=r["generated"]) for k, r in enumerate(map(json.loads, src.read_text().splitlines()))]
        if src.suffix == ".jsonl" else json.loads(src.read_text())["runs"])
seen, res = {}, []
for r in runs:                                                          # guesses must not change the tokens
    same = seen.setdefault(r["text"], r["tokens"]) == r["tokens"]
    if not same: print(f"{r['text']}: the tokens with guesses {r['guesses']} are NOT those of the first run")
for r in runs:
    if seen.pop(r["text"], None) is None or (a.texts and r["text"] not in a.texts) or not r["tokens"]: continue
    ids = r["prompt_ids"] + r["tokens"]
    n0 = len(r["prompt_ids"]) - 1
    tok = torch.tensor(r["tokens"])
    rec = dict(text=r["text"], prompt=len(r["prompt_ids"]), tokens=len(tok))
    for c in a.chains:
        t0 = time.time()
        z = read(c, r["text"], r["prompt_ids"]).forward(ids[n0:-1]).cpu()
        top = z.topk(2, -1)
        gap = top.values[:, 0] - z.gather(1, tok[:, None])[:, 0]
        equal = top.indices[:, 0] == tok
        near = ~equal & (top.indices[:, 1] == tok) & (gap <= a.near)
        bad = (~equal & ~near).nonzero()[:, 0].tolist()
        rec[c] = dict(equal=int(equal.sum()), near_ties=int(near.sum()), failures=len(bad), near_gaps=[round(float(g), 3) for g in gap[near]],
                      failed=[dict(at=i, token=int(tok[i]), exact=int(top.indices[i, 0]), gap=round(float(gap[i]), 3), rank=int((z[i] > z[i, tok[i]]).sum())) for i in bad[:20]], seconds=round(time.time() - t0))
        del z
    res.append(rec)
    print(json.dumps(rec), flush=True)
tot = {c: {k: sum(r[c][k] for r in res) for k in ("equal", "near_ties", "failures")} for c in a.chains}
print(json.dumps(dict(tokens=sum(r["tokens"] for r in res), **tot)))
if a.out: Path(a.out).write_text(json.dumps(dict(total=tot, texts=res), indent=1) + "\n")
