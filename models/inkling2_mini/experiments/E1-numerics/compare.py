"""How far from the exact f32 chain (golden) are the official BF16 chain, the GPU servers' quantised activations and the arithmetic planned for the wafer? Teacher forcing over texts: every chain sees the same tokens.

    python compare.py run     --model M --texts F.json .. --work DIR --chains golden official engine ..         one file per chain and text; what is there is not made again
    python compare.py report  --model M --texts F.json .. --work DIR --chains official engine .. --out compare.json

A text is {prompt: ids, generated: ids}; its positions are judged from the last prompt token on (a text without generated tokens: from --from on).
Judged on the logits after the soft cap: another first choice than golden's; how many of those are further than 0.5 below golden's best (by golden's logits); KL(golden, chain); routings with another set of experts.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402
from models.inkling2_mini.ref.model import Model, Trace, Weights       # noqa: E402

SEEN = (6, 18, 30, 42, 48)                           # applications whose input h is kept: before the loop (18 and 30 are the same state again: every pass starts from it), after the loop, at the end
SHOWN = (0, 3, 4)
H_MOST = 2000                                        # only for texts up to this length


# ---- what the GPU servers do to the inputs of the experts' products ----
E2M1_EDGES = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.]); E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])


def e4m3(x):
    """nearest E4M3 number, ties to even, saturating at 448"""
    y = x.abs().clamp(max=448)
    m = torch.exp2(torch.floor(torch.log2(y.clamp(min=2. ** -6))) - 3)
    return ((y / m).round() * m).clamp(max=448).copysign(x)


def e2m1(x):
    """nearest of 0, .5, 1, 1.5, 2, 3, 4, 6, ties to the even code, saturating"""
    a = x.abs(); k = torch.bucketize(a, E2M1_EDGES)                                                            # a tie goes to the lower code here ..
    k = k + ((k % 2 == 1) & (k < 7) & (a == E2M1_EDGES[k.clamp(max=6)]))                                        # .. which is the odd one for .75, 1.75, 3.5
    return E2M1[k].copysign(x)


def nvfp4(x):
    """vLLM's fouroversix rule: per row amax / 1536, per block of 16 an E4M3 scale for a largest code of 6 or of 4, whichever has the smaller sum of errors"""
    outer = (x.abs().amax(-1, keepdim=True) / 1536).clamp(min=1e-30)[..., None]
    b = x.unflatten(-1, (-1, 16)); top = b.abs().amax(-1, keepdim=True)
    best = None
    for code in (6., 4.):
        s = e4m3((top / outer / code).clamp(max=448)) * outer
        y = torch.where(s > 0, e2m1(b / s.clamp(min=1e-30)) * s, torch.zeros(()))
        e = (y - b).abs().sum(-1, keepdim=True)
        best = (y, e) if best is None else (torch.where(e < best[1], y, best[0]), torch.minimum(e, best[1]))
    return best[0].flatten(-2)


def mxfp8(x):
    """E4M3 with a power of two per 32 values, the largest value in the top binade"""
    b = x.unflatten(-1, (-1, 32))
    s = torch.exp2(torch.floor(torch.log2(b.abs().amax(-1, keepdim=True).clamp(min=1e-30))) - 8)
    return (e4m3(b / s) * s).flatten(-2)


class Servers(Model):
    """the official BF16 chain with the experts' exact codes and quantised inputs of both products (the routing weight does not matter for the rounding: the formats are relative to the row's largest value)"""
    def __init__(self, w, num="official", trace=None): super().__init__(w, "official", trace)

    def _times(self, jobs, l, which):
        ck = self.w.ck; form = nvfp4 if ck.is_nvfp4(l) else mxfp8
        return [self.r(torch.from_numpy(y)) for y in ck.products(l, which, [(e, form(x).contiguous().numpy()) for e, x in jobs])]


ENG = lambda **o: lambda w, tr: Model(w, "engine", tr, **o)
CHAINS = dict(
    golden=lambda w, tr: Model(w, "golden", tr), official=lambda w, tr: Model(w, "official", tr), servers=lambda w, tr: Servers(w, trace=tr), engine=ENG(),
    score16=ENG(score="f16"), acc16=ENG(acc="f16"), both16=ENG(score="f16", acc="f16"), hist16=ENG(hist="f16"), int8=ENG(old="int8"), e4m3=ENG(old="e4m3"), table=ENG(tanh="table"), both16_table=ENG(score="f16", acc="f16", tanh="table"),
    exact_x=ENG(skip=("embedding", "x", "packet")), exact_kv=ENG(skip=("matrix", "q", "k", "v", "rel", "weights", "o", "sigma")), exact_act=ENG(skip=("act", "p", "table")), exact_gate=ENG(skip=("z", "tanh")),
    exact_poly=ENG(skip=("poly",)), exact_table=ENG(skip=("table",)), **{f"exact_{k}": ENG(skip=(f"poly_{k}",)) for k in ("mix", "router", "sigma", "att")}, pairs=ENG(group=2), quads=ENG(group=4), sixteens=ENG(group=16), both16_int8=ENG(score="f16", acc="f16", old="int8"))


def text(f):
    d = json.loads(Path(f).read_text())
    return d["prompt"] + d.get("generated", []), len(d["prompt"]) - 1 if d.get("generated") else None


def run(a):
    w = Weights(Checkpoint(a.model))
    for f in a.texts:
        ids, _ = text(f); ids = ids[:a.most]; name = Path(f).stem
        for c in a.chains:
            out = Path(a.work) / c / f"{name}.npz"
            if out.exists(): continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tr = Trace(("h",) if len(ids) <= H_MOST else ()); m = CHAINS[c](w, tr); t = time.time(); hid, sets = [], []
            for i in range(0, len(ids), a.chunk):
                hid.append(m.hidden(ids[i:i + a.chunk])); sets.append(m.chosen.to(torch.uint8))
                for k in [k for k in tr.got if k[1] not in SEEN]: del tr.got[k]
                if len(ids) > 2000: print(f"   {c} {i + len(hid[-1])} {time.time() - t:.0f} s", flush=True)
            o = dict(hidden=torch.cat(hid).numpy(), ids=torch.cat(sets, 1).numpy(), seconds=time.time() - t)
            if tr.want: o["h"] = torch.stack([tr.cat("h", k) for k in SEEN]).numpy()
            if hasattr(m, "most"): o["most"] = m.most
            tmp = out.with_suffix(".part.npz"); np.savez(tmp, **o); tmp.rename(out)
            print(f"{name} {c} {len(ids)} tokens {o['seconds']:.0f} s " + (f"largest sum of a score's slice {m.most:.4g}" if hasattr(m, "most") else ""), flush=True)


def report(a):
    w = Weights(Checkpoint(a.model)); res = {}
    models = {c: CHAINS[c](w, None) for c in ["golden", *a.chains]}
    for f in a.texts:
        ids, start = text(f); name = Path(f).stem
        g = np.load(Path(a.work) / "golden" / f"{name}.npz")
        start = a.start if start is None else start
        have = {c: np.load(p) for c in a.chains if (p := Path(a.work) / c / f"{name}.npz").exists()}
        T = min(len(d["hidden"]) for d in (g, *have.values()))                                                  # (a chain may have been run over the first part of a long text only)
        n = {c: dict(far=[], diff=[], kl=[]) for c in have}; own = 0; hg = torch.from_numpy(g["hidden"][:T]); hc = {c: torch.from_numpy(d["hidden"][:T]) for c, d in have.items()}
        for i in range(start, T, 128):
            zg = models["golden"].logits(hg[i:i + 128]); lg = torch.log_softmax(zg, -1); best = zg.argmax(-1); pg = lg.exp()
            nxt = torch.tensor(ids[i + 1:i + 129])[:len(best)]; own += int((best[:len(nxt)] == nxt).sum())
            for c in have:
                zc = models[c].logits(hc[c][i:i + 128]); pick = zc.argmax(-1); r = n[c]
                r["diff"].append(pick != best); r["far"].append((zg.gather(1, best[:, None]) - zg.gather(1, pick[:, None]))[:, 0])
                r["kl"].append((pg * (lg - torch.log_softmax(zc, -1))).sum(-1))
        res[name] = dict(tokens=T, judged=T - start, golden_is_the_text=own / (T - start - 1), chains={})
        print(f"{name}: {T} tokens, {T - start} judged, golden's own tokens {own / (T - start - 1):.3f}", flush=True)
        for c, r in n.items():
            r = {k: torch.cat(v) for k, v in r.items()}; d = have[c]
            sets = (np.sort(d["ids"][:, :T], -1) != np.sort(g["ids"][:, :T], -1)).any(-1)                                     # [application, position]
            o = dict(differs=int(r["diff"].sum()), far=int((r["far"] > .5).sum()), worst=float(r["far"].max()), kl_mean=float(r["kl"].mean()), kl_max=float(r["kl"].max()), sets=float(sets[:, start:].mean()),
                     sets_by_application=[round(float(v), 4) for v in sets[:, start:].mean(1)])
            if "h" in d and "h" in g: o["h"] = [float(np.median(np.linalg.norm(d["h"][i] - g["h"][i], axis=-1) / np.linalg.norm(g["h"][i], axis=-1))) for i in SHOWN]
            if T > 3000:                                                                                        # by context
                e = [start, *(v for v in (1024, 2048, 4096, 8192, 16384) if start < v < T), T]
                o["by_context"] = [dict(to=q, n=q - p, differs=int(r["diff"][p - start:q - start].sum()), far=int((r["far"][p - start:q - start] > .5).sum()), kl_mean=float(r["kl"][p - start:q - start].mean()), sets=float(sets[:, p:q].mean())) for p, q in zip(e, e[1:])]
            if "most" in d: o["most"] = float(d["most"])
            res[name]["chains"][c] = o
            print(f"   {c:9} first choice differs {o['differs']:4} / {T - start}, {o['far']} by more than 0.5 (worst {o['worst']:.2f}); KL {o['kl_mean']:.2e}, most {o['kl_max']:.2e}; expert sets {o['sets']:.2%}"
                  + (f"; h {' '.join(f'{v:.1e}' for v in o['h'])}" if "h" in o else ""), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("\nall texts together")
    for c in a.chains:
        r = [(v["judged"], v["chains"][c]) for v in res.values() if c in v["chains"]]
        if r:
            p = sum(x for x, _ in r); s = lambda k: sum(v[k] for _, v in r); m = lambda k: sum(x * v[k] for x, v in r) / p
            print(f"{c:9} {len(r)} texts {p:6} positions: first choice differs {s('differs')} = {s('differs') / p:.2%}, by more than 0.5: {s('far')} = {s('far') / p:.2%}; KL {m('kl_mean'):.2e}, most {max(v['kl_max'] for _, v in r):.2e}; expert sets {m('sets'):.2%}")


ap = argparse.ArgumentParser()
ap.add_argument("what", choices=("run", "report"))
ap.add_argument("--model", required=True); ap.add_argument("--texts", nargs="+", required=True); ap.add_argument("--work", required=True); ap.add_argument("--chains", nargs="+", required=True)
ap.add_argument("--out"); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--chunk", type=int, default=512); ap.add_argument("--most", type=int, default=1 << 20); ap.add_argument("--from", dest="start", type=int, default=64)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dict(run=run, report=report)[a.what](a)
