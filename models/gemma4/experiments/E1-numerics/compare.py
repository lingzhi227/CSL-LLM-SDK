"""How far are the official BF16 chain, the code * step weights and the planned wafer arithmetic from the exact f32 chain? Teacher forcing on the transcripts.

    python compare.py --model M --q4 Q --transcripts DIR --out results/compare.json [--chains official grid engine]
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.ref.model import Model, Trace, Weights       # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "q4", "transcripts", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--chains", nargs="*", default=["official", "grid", "engine"]); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--most", type=int, default=1200)
a = ap.parse_args()
torch.set_num_threads(a.threads)
w = Weights(a.model, a.q4)


def run(num, ids):
    m = Model(w, num); tr = Trace(keep_hidden=True)
    z = m.forward(ids, tr)
    return z, tr


res = {}
for f in sorted(Path(a.transcripts).glob("*.json")):
    d = json.loads(f.read_text()); ids = (d["prompt"] + d["generated"])[:a.most]; n0 = len(d["prompt"]) - 1
    t = time.time(); zg, tg = run("golden", ids)
    res[f.stem] = dict(tokens=len(ids), golden_matches=float((zg[n0:-1].argmax(-1) == torch.tensor(ids[n0 + 1:])).float().mean()))
    top2 = zg[n0:].topk(2, -1).values; margin = top2[:, 0] - top2[:, 1]
    lg = torch.log_softmax(30 * torch.tanh(zg[n0:] / 30), -1)
    print(f.stem, len(ids), f"golden {time.time() - t:.0f} s, its own tokens {res[f.stem]['golden_matches']:.4f}", flush=True)
    for c in a.chains:
        t = time.time(); z, tr = run(c, ids)
        other = z[n0:].argmax(-1) != zg[n0:].argmax(-1)
        sets = sum(int((tr.experts[l].sort(-1).values != tg.experts[l].sort(-1).values).any(-1).sum()) for l in range(30))
        lc = torch.log_softmax(30 * torch.tanh(z[n0:] / 30), -1)
        kl = (lg.exp() * (lg - lc)).sum(-1)
        rel = [(tr.hidden[l] - tg.hidden[l]).norm(dim=-1).div(tg.hidden[l].norm(dim=-1)).median().item() for l in (0, 5, 11, 17, 23, 29)]
        r = dict(positions=len(other), argmax_differs=int(other.sum()), largest_margin_lost=float(margin[other].max()) if other.any() else 0.0, kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                 expert_sets_differ=sets / (30 * len(ids)), hidden_rel_median=rel)
        res[f.stem][c] = r
        print(f"   {c:8} argmax differs {r['argmax_differs']}/{r['positions']} (margin up to {r['largest_margin_lost']:.3f}), KL {r['kl_mean']:.2e}, expert sets {r['expert_sets_differ']:.3%}, hidden {rel[-1]:.2e}  ({time.time() - t:.0f} s)", flush=True)
        del z, tr, lc
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
for c in a.chains:
    p = sum(r[c]["positions"] for r in res.values()); x = sum(r[c]["argmax_differs"] for r in res.values())
    print(f"{c:8} argmax differs {x}/{p} = {x / p:.2%}; mean KL {sum(r[c]['kl_mean'] * r[c]['positions'] for r in res.values()) / p:.2e}; expert sets {sum(r[c]['expert_sets_differ'] for r in res.values()) / len(res):.2%}")
