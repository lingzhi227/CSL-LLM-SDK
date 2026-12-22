"""How far from the exact f32 model are (a) the official BF16 chain, (b) the 8-bit weight formats, (c) the wafer's arithmetic?

    python compare.py --model MODEL --transcripts TRANSCRIPTS --out result.json --cases golden:bfp8 official:none engine:bfp8

A case is numerics:weight format[:option=value..]. Teacher forcing on the transcripts (one forward over prompt + generated ids), always against
golden:none. Per case: router (positions x MoE layers whose top-6 sets differ), hidden state (relative L2 per layer), logits (argmax
disagreements with golden's margin, mean KL). Also the value ranges that decide formats on the wafer.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref import formats                           # noqa: E402
from models.deepseek_v2_lite.ref.model import Model, Trace, Weights       # noqa: E402


def sets_differ(a, b):
    return (torch.sort(a, -1).values != torch.sort(b, -1).values).any(-1)


def pair(g, x, lg, lx, start):
    d = {}
    diff = torch.stack([sets_differ(a, b) for a, b in zip(g["experts"], x.experts)])
    d["expert_sets_differ"] = float(diff.float().mean())
    d["hidden_rel_l2"] = [round(float(((a - b).norm(dim=-1) / a.norm(dim=-1)).mean()), 6) for a, b in zip(g["hidden"], x.hidden)]
    ag, ax = lg[start:].argmax(-1), lx[start:].argmax(-1)
    bad = (ag != ax).nonzero().flatten().tolist()
    d["argmax_differs"] = len(bad)
    d["of"] = len(ag)
    d["golden_margin_there"] = [round(float(lg[start + i, ag[i]] - lg[start + i, ax[i]]), 3) for i in bad]
    pg = torch.log_softmax(lg[start:].double(), -1)
    d["kl"] = float((pg.exp() * (pg - torch.log_softmax(lx[start:].double(), -1))).sum(-1).mean())
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--transcripts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    files = [f for f in sorted(Path(a.transcripts).expanduser().glob("*.json")) if not a.only or f.stem in a.only]
    texts = {f.stem: json.loads(f.read_text()) for f in files}
    ids = {k: t["prompt"] + t["generated"][:-1] for k, t in texts.items()}
    start = {k: len(t["prompt"]) - 1 for k, t in texts.items()}
    out = Path(a.out).expanduser()
    res = json.loads(out.read_text()) if out.exists() else {}
    cache = out.parent / "golden"
    cache.mkdir(exist_ok=True)
    quant = None
    w = None
    en = out.parent / "energy.pt"                                      # (energy.py; only the format int8a reads it)
    if en.exists():
        formats.ENERGY.update(torch.load(en))
    for case in ["golden:none"] + a.cases:
        num, fmt, *opt = case.split(":")
        if case == "golden:none" and all((cache / f"{k}.pt").exists() for k in ids):
            continue
        if fmt != quant:
            w = None; gc.collect()
            w, quant = Weights(a.model, quant=fmt), fmt
            print("weights", fmt, flush=True)
        opts = {}
        for o in opt:
            k, v = o.split("=")
            opts[k] = int(v) if v.lstrip("-").isdigit() else v
        for k in ids:
            t = time.time()
            tr = Trace(keep_hidden=True)
            lg = Model(w, num, **opts).forward(ids[k], tr)
            if case == "golden:none":
                torch.save(dict(experts=tr.experts, hidden=tr.hidden, logits=lg), cache / f"{k}.pt")
                res.setdefault("golden:none", {})[k] = dict(ranges=tr.stats, transcript_is_argmax=int((lg[start[k]:].argmax(-1) == torch.tensor(texts[k]["generated"])).sum()),
                                                            generated=len(texts[k]["generated"]))
            else:
                g = torch.load(cache / f"{k}.pt", mmap=True)
                r = pair(g, tr, g["logits"], lg, start[k])
                r["ranges"] = {n: v if isinstance(v[0], list) else dict(min=min(v), max=max(v)) for n, v in tr.stats.items()}
                res.setdefault(case, {})[k] = r
                print(f"{case:40} {k:16} sets {r['expert_sets_differ']:.3%} argmax {r['argmax_differs']}/{r['of']} KL {r['kl']:.2e} L2 last {r['hidden_rel_l2'][-1]:.4f} "
                      f"{time.time() - t:.0f}s", flush=True)
            out.write_text(json.dumps(res, indent=1))
        if case != "golden:none":
            v = list(res[case].values())
            n = sum(x["of"] for x in v)
            tot = dict(sets=sum(x["expert_sets_differ"] for x in v) / len(v), argmax=sum(x["argmax_differs"] for x in v), of=n, kl=sum(x["kl"] * x["of"] for x in v) / n)
            print(f"== {case}: sets differ {tot['sets']:.3%}, argmax {tot['argmax']}/{n} = {tot['argmax'] / n:.3%}, KL {tot['kl']:.3e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
