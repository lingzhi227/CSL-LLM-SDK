"""How far is the model with rounded weights from the exact one? Teacher forcing; every layer is read once, all chains
run through it side by side.

    python compare.py --model MODEL --texts texts.json --out result.json "e=sym5@16x4" "t=row3" ...

texts.json: {name: {"ids": [...], "from": first position that counts}}. Reports per chain: KL(exact || chain), share
of positions with another first choice, the largest margin among them.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.config import C                                  # noqa: E402
from models.qwen4.ref.checkpoint import Checkpoint                 # noqa: E402
from models.qwen4.ref.formats import Rounded                       # noqa: E402
from models.qwen4.ref.model import Model, Weights                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--fp8")
ap.add_argument("--texts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--only", nargs="*")
ap.add_argument("--threads", type=int, default=14)
ap.add_argument("--layers", type=int, default=C.layers)
ap.add_argument("chains", nargs="*")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
texts = {k: v for k, v in json.loads(Path(a.texts).read_text()).items() if not a.only or k in a.only}
fp8 = Checkpoint(a.fp8) if a.fp8 else None
names = ["exact"] + a.chains
base = Weights(a.model)
models = [Model(base)] + [Model(Rounded(base, c, fp8)) for c in a.chains]
H, S = {}, {}
for i, n in enumerate(names):
    for t, v in texts.items():
        H[i, t] = models[i].embed(v["ids"])
        S[i, t] = models[i].new_state()
        S[i, t]["ids"] = list(v["ids"])
t0 = time.time()
for l in range(a.layers):
    for i in range(len(names)):
        w, made = models[i].w, {}  # every expert is rounded once per chain and layer, not once per text
        w.expert = lambda l, e, f=type(w).expert, w=w, made=made: made[e] if e in made else made.setdefault(e,
            f(w, l, e))
        for t, v in texts.items():
            w.first_reply = v.get("from", 0)
            H[i, t] = models[i].first(l, H[i, t], S[i, t]["layers"][l], v["ids"], S[i, t], 0)
            if l == C.ple_layer and hasattr(w, "share_exact"):
                print(f"  {names[i]}: {t}: exact share of the reply's bigrams {w.share_exact[0]:.0%}, trigrams {w.share_exact[1]:.0%}",
                    flush=True)
            S[i, t]["layers"][l].clear()                          # the sequence is complete: no cache needed
        for (t, v), h in zip(texts.items(), models[i].second(l,
                torch.cat([H[i, t] for t in texts])).split([len(v["ids"]) for v in texts.values()])):
            H[i, t] = h.clone()
        made.clear()
    for m in models: m.w._c = {k: x for k, x in m.w._c.items() if not k.startswith(f"layers.{l}.")}
    rel = [max(float((H[i, t] - H[0, t]).norm(dim=-1).div(H[0, t].norm(dim=-1)).median()) for t in texts)
        for i in range(1, len(names))]
    print(f"layer {l} {time.time() - t0:.0f} s  streams off by " + " ".join(f"{x:.3f}" for x in rel), flush=True)
res = {n: {} for n in names[1:]}
for t, v in texts.items():
    f = v.get("from", 0)
    z = models[0].head(H[0, t][f:])
    lg = torch.log_softmax(z, -1)
    top = z.topk(2, -1).values
    margin = top[:, 0] - top[:, 1]
    for i, n in enumerate(names[1:], 1):
        y = models[i].head(H[i, t][f:])
        kl = (lg.exp() * (lg - torch.log_softmax(y, -1))).sum(-1)
        o = y.argmax(-1) != z.argmax(-1)
        res[n][t] = dict(positions=len(o), differs=int(o.sum()), margin=float(margin[o].max()) if o.any() else 0.0,
            kl=float(kl.mean()), kl_p99=float(kl.quantile(.99)))
    nll = -lg[:-1].gather(1, torch.tensor(v["ids"][f + 1:])[:, None]).mean()
    res.setdefault("exact_nll", {})[t] = float(nll)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print("exact model, mean negative log-likelihood per token: "
    + ", ".join(f"{t} {x:.3f}" for t, x in res["exact_nll"].items()))
print(f"{'chain':34} other first choice     mean KL   KL p99   largest margin lost")
for n in names[1:]:
    r = res[n].values()
    p = sum(x["positions"] for x in r)
    d = sum(x["differs"] for x in r)
    print(f"{n:34} {d:5}/{p} {d / p:7.2%}   {sum(x['kl'] * x['positions'] for x in r) / p:.2e}  {max(x['kl_p99'] for x in r):.2e}  {max(x['margin'] for x in r):.2f}")
