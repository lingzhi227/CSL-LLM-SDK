"""Where do the wafer's layers leave the exact model? The regions' hidden vectors at the last position of some prompts (tests/run_wafer.py --probe) against the chains of ref/model.py.

    python models/gemma4/tests/score_probe.py --model M --q4 Q --probe hidden.npz [--chains golden engine] [--most 8000] [--keep DIR]

Prompts that are beginnings of one another are read once. --keep: the chains' hidden vectors at those positions are kept there. Without --probe: --prompt FILE --cuts N,N,.. compares the chains with
the first of them alone (does the wafer's arithmetic carry that far?).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.ref.model import Model, Trace, Weights              # noqa: E402

p = argparse.ArgumentParser()
for k in ("model", "q4"): p.add_argument("--" + k, required=True)
p.add_argument("--probe"); p.add_argument("--prompt"); p.add_argument("--cuts"); p.add_argument("--chains", nargs="*", default=["golden", "engine"]); p.add_argument("--keep")
p.add_argument("--most", type=int, default=1 << 20); p.add_argument("--threads", type=int, default=10); p.add_argument("--piece", type=int, default=1024); p.add_argument("--regions", type=int, default=15)
a = p.parse_args()
torch.set_num_threads(a.threads)
if a.probe:
    z = np.load(a.probe)
    got = {k: {f: z[f"{k}/{f}"] for f in ("hidden", "prompt", "token")} for k in sorted({k.rsplit("/", 1)[0] for k in z.files})}
else:
    ids = json.loads(Path(a.prompt).read_text())["prompt"]
    got = {f"{Path(a.prompt).stem}:{n}": dict(prompt=np.array(ids[:int(n)])) for n in a.cuts.split(",")}
got = {k: v for k, v in got.items() if len(v["prompt"]) <= a.most}
w = Weights(a.model, a.q4)
per = len(w.layers) // a.regions


def run(chain, ids, cuts):
    """{length: (hidden after each region at the last position, token)} for every length of cuts"""
    f = Path(a.keep) / f"{hash(tuple(ids)) & 0xFFFFFFFF:08x}.{chain}.pt" if a.keep else None
    if f and f.exists(): return torch.load(f)
    m, out, at = Model(w, chain), {}, 0
    stops = sorted({*cuts, *range(a.piece, len(ids), a.piece)})
    for n in stops:
        t0 = time.time()
        tr = Trace(keep_hidden=True); lg = m.forward(ids[at:n], tr, last_only=True)
        if n in cuts: out[n] = (torch.stack([tr.hidden[per * (r + 1) - 1][-1].clone() for r in range(a.regions)]), int(lg[-1].argmax()))
        print(f"  {chain}: {n} of {len(ids)} tokens, {time.time() - t0:.0f} s", flush=True)
        at = n
    if f: f.parent.mkdir(exist_ok=True); torch.save(out, f)
    return out


groups = []                                                            # longest first; a beginning of a longer prompt joins it
for k, v in sorted(got.items(), key=lambda q: -len(q[1]["prompt"])):
    ids = v["prompt"].tolist()
    for g in groups:
        if g[0][:len(ids)] == ids: g[1].append(k); break
    else: groups.append((ids, [k]))
dist = lambda x, y: " ".join(f"{float((x[r] - y[r]).norm() / y[r].norm()):.0e}" for r in range(len(x)))
for ids, ks in groups:
    ref = {c: run(c, ids, {len(got[k]["prompt"]) for k in ks}) for c in a.chains}
    for k in sorted(ks, key=lambda k: len(got[k]["prompt"])):
        n = len(got[k]["prompt"])
        if a.probe:
            h = torch.from_numpy(got[k]["hidden"])
            for c in a.chains: print(f"{k}: wafer token {int(got[k]['token'])}, {c} {ref[c][n][1]}; relative distance after each region: {dist(h, ref[c][n][0])}", flush=True)
        else:
            for c in a.chains[1:]: print(f"{k}: {a.chains[0]} token {ref[a.chains[0]][n][1]}, {c} {ref[c][n][1]}; relative distance after each region: {dist(ref[c][n][0], ref[a.chains[0]][n][0])}", flush=True)
