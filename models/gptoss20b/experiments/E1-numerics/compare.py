"""How far are the official BF16 chain and the planned engine chain from the f32 golden chain?

    python compare.py --model ~/gptoss20b/model --transcripts ~/gptoss20b/e1/transcripts --out result.json

Teacher forcing on the transcripts (one forward over prompt + generated ids per numerics). Per pair of chains:
  * router: positions x layers whose top-4 expert sets differ, the logit gap at the cut where they do, and the weight
    of the swapped expert;
  * hidden state: relative L2 distance after each layer;
  * logits: argmax disagreements with the gap between the two candidates, and mean KL(golden || chain).
The engine chain is acceptable if it is no farther from golden than the official chain is.
Also the value ranges that decide formats on the wafer (f16 limits, the softmax offset).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ref.model import Model, Trace, Weights   # noqa: E402

CHAINS = ("golden", "official", "engine")


def sets_differ(a, b):
    return (torch.sort(a, -1).values != torch.sort(b, -1).values).any(-1)


def pair(name, g, x, lg, lx, start):
    """Statistics of chain x against chain g (Trace, logits) over generated positions >= start."""
    d = dict(pair=name)
    swaps, gaps, weights, total = 0, [], [], 0
    per_layer = []
    for l, (eg, ex) in enumerate(zip(g.experts, x.experts)):
        diff = sets_differ(eg, ex)
        per_layer.append(int(diff.sum()))
        swaps += int(diff.sum()); total += diff.numel()
        for t in diff.nonzero().flatten().tolist():
            z = g.router[l][t]
            top = torch.sort(z, descending=True).values
            gaps.append(float(top[3] - top[4]))
            weights.append(float(torch.softmax(top[:4], 0)[3]))
    d["expert_set_differs"] = dict(count=swaps, of=total, rate=swaps / total, per_layer=per_layer)
    if gaps:
        q = torch.tensor(gaps)
        d["cut_gap_where_differs"] = dict(median=float(q.median()), p90=float(q.quantile(.9)), max=float(q.max()))
        d["weight_of_4th_expert_there"] = dict(mean=float(torch.tensor(weights).mean()), max=max(weights))
    d["hidden_rel_l2"] = [float(((a - b).norm(dim=-1) / a.norm(dim=-1)).mean()) for a, b in zip(g.hidden, x.hidden)]
    ag, ax = lg[start:].argmax(-1), lx[start:].argmax(-1)
    bad = (ag != ax).nonzero().flatten()
    d["argmax_differs"] = dict(count=len(bad), of=len(ag),
                               golden_margin=[round(float(lg[start + i, ag[i]] - lg[start + i, ax[i]]), 4)
                                              for i in bad.tolist()])
    pg = torch.log_softmax(lg[start:].double(), -1)
    d["kl"] = float((pg.exp() * (pg - torch.log_softmax(lx[start:].double(), -1))).sum(-1).mean())
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--transcripts", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(14)
    w = Weights(a.model)
    res = {}
    for f in sorted(Path(a.transcripts).glob("*.json")):
        tr = json.loads(f.read_text())
        ids, start = tr["prompt"] + tr["generated"][:-1], len(tr["prompt"]) - 1
        traces, logits = {}, {}
        for c in CHAINS:
            t = time.time()
            traces[c] = Trace(keep_hidden=True)
            logits[c] = Model(w, c).forward(ids, traces[c])
            print(f.stem, c, f"{len(ids)} tokens {time.time() - t:.0f}s", flush=True)
        r = dict(tokens=len(ids), generated=len(ids) - start)
        r["official_vs_golden"] = pair("official vs golden", traces["golden"], traces["official"],
                                       logits["golden"], logits["official"], start)
        r["engine_vs_golden"] = pair("engine vs golden", traces["golden"], traces["engine"],
                                     logits["golden"], logits["engine"], start)
        r["engine_vs_official"] = pair("engine vs official", traces["official"], traces["engine"],
                                       logits["official"], logits["engine"], start)
        r["transcript_token_is_argmax"] = {c: int((logits[c][start:].argmax(-1) ==
                                                   torch.tensor(tr["generated"])).sum()) for c in CHAINS}
        r["ranges_engine"] = {k: dict(min=min(v), max=max(v)) for k, v in traces["engine"].stats.items()}
        r["ranges_golden"] = {k: dict(min=min(v), max=max(v)) for k, v in traces["golden"].stats.items()}
        r["score_minus_sink_max_per_layer"] = traces["golden"].stats["score_minus_sink_max"]
        res[f.stem] = r
        Path(a.out).write_text(json.dumps(res, indent=1))
        for k in ("official_vs_golden", "engine_vs_golden", "engine_vs_official"):
            s = r[k]
            print(f"  {k}: expert sets differ {s['expert_set_differs']['rate']:.4%}, argmax "
                  f"{s['argmax_differs']['count']}/{s['argmax_differs']['of']}, KL {s['kl']:.2e}, "
                  f"last-layer rel L2 {s['hidden_rel_l2'][-1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
