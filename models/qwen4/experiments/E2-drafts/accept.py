"""How many of the official drafting layer's tokens would the model accept? On the model's own greedy replies
(ref/generate.py).

    python accept.py --model M --own DIR --depth 6 --out result.json

The main model runs once over every reply (teacher forcing on its own tokens, so its first choices are the reply).
From every generated position i the drafting layer makes a chain of `depth` drafts, each fed with the one before (its
own streams and its own token); its cache holds the verified positions before i. Reported: acceptance at each depth
given that the ones before were accepted, and E(k) = mean tokens per pass with k drafts.
"""
import argparse, copy, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref.model import Model, Weights                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--own", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--most", type=int, default=300)
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
m = Model(Weights(a.model))
res = {}
for f in sorted(Path(a.own).glob("*.json")):
    d = json.loads(f.read_text())
    ids = d["prompt"] + d["generated"][:a.most]
    n0 = len(d["prompt"])
    T = len(ids)
    t0 = time.time()
    st = m.new_state()
    st["ids"] = list(ids)
    h = m.embed(ids)
    for l in range(m.n_layers):
        h = m.layer(l, h, st["layers"][l], ids, st, 0)
        st["layers"][l].clear()
    # the main model's choice after every position
    top = torch.cat([m.head(h[i:i + 256]).argmax(-1) for i in range(0, T, 256)]).tolist()
    wrong = [i for i in range(n0 - 1, T - 1) if top[i] != ids[i + 1]]
    # depth 1 for all positions in one causal pass; its cache grows with it
    mt = {}
    y, z = m.draft(h[:-1], ids[1:], mt, 0)
    d1 = z.argmax(-1).tolist()
    hits = [[0, 0] for _ in range(a.depth)]
    runs = []
    for i in range(n0 - 1, T - 2):  # draft after position i, whose next token ids[i + 1] is known
        acc = 0
        cur_y, tok = y[i:i + 1], d1[i]
        for k in range(a.depth):
            if i + 2 + k >= T: break
            good = tok == ids[i + 2 + k]
            hits[k][1] += 1
            hits[k][0] += good
            if not good: break
            acc += 1
            if k + 1 < a.depth and i + 3 + k < T:
                if k == 0:  # the cache as it was after position i: only K, V and the index blocks of positions 0 .. i
                    c = dict(K=mt["K"][:i + 1].clone(), V=mt["V"][:i + 1].clone(), B=mt["B"][:(i + 1) // 4].clone(),
                        tail=mt["ik"][(i + 1) // 4 * 4:i + 1].clone())
                cur_y, z1 = m.draft(cur_y, [tok], c, i + 1 + k)
                tok = int(z1[0].argmax())
        runs.append(acc)
    n = len(runs)
    res[f.stem] = dict(positions=n, main_differs=len(wrong), accept=[round(x / max(1, y_), 3) for x, y_ in hits],
        counts=hits, E=[round(1 + sum(min(r, k) for r in runs) / n, 2) for k in range(1, a.depth + 1)], runs=runs)
    print(f"{f.stem}: {n} positions, {time.time() - t0:.0f} s, main model off its own reply at {len(wrong)}; accepted at depth 1..: {res[f.stem]['accept']}; E(k) {res[f.stem]['E']}",
        flush=True)
Path(a.out).write_text(json.dumps(res))
r = [x for v in res.values() for x in v["runs"]]
print("all:", len(r), "positions, E(k) =", [round(1 + sum(min(x, k) for x in r) / len(r), 2)
    for k in range(1, a.depth + 1)])
