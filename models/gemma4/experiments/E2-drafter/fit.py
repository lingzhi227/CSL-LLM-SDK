"""Can the target's vocabulary table choose the drafts? The drafter has a head of its own, 262,144 x 1,024. If a matrix A (2,816 x 1,024) maps the drafter's last vector x to one for which the target's table
gives the same largest token, no vocabulary PE needs the second head: table @ (A x) in place of head @ x.

    python fit.py --kept inputs.pt --drafter model.safetensors --q4 Q --model SMALL [--train long_32000 long_64000 long_130000] [--steps 3000] --out A.pt

A comes from least squares over the tokens (plain; weighted by how often a token occurs), then from training on the vectors of the training texts' prompts (cross entropy against the head's own distribution).
Judged as in measure.py, by chains of guesses on the answers of the other texts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.config import G                                       # noqa: E402
from models.gemma4.ref.drafter import Drafter                            # noqa: E402
from models.gemma4.ref.model import Model, Weights                       # noqa: E402

p = argparse.ArgumentParser()
for k in ("kept", "drafter", "q4", "model", "out"): p.add_argument("--" + k, required=True)
p.add_argument("--train", nargs="*", default=["long_32000", "long_64000", "long_130000"]); p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch", type=int, default=512)
p.add_argument("--rate", type=float, default=3e-4); p.add_argument("--dev", default="cuda"); p.add_argument("--see", type=int, default=1024); p.add_argument("--tokens")
p.add_argument("--load", help="no fitting: write the chains of this file's A and of the own head to --out, as measure.py does")
a = p.parse_args()
t0 = time.time()
say = lambda *x: print(*x, f"[{time.time() - t0:.0f} s]", flush=True)
torch.manual_seed(1)
w = Weights(a.model, a.q4, dev=a.dev); m = Model(w, "golden")
E = torch.cat([torch.from_numpy(w.q4.weight("embed_tokens.weight", m.num, s, min(s + 16384, G.vocab))).to(a.dev) for s in range(0, G.vocab, 16384)])            # [vocab, 2816]
d = Drafter(a.drafter, a.dev)
O, P = d.t["model.embed_tokens.weight"], d.t["post_projection.weight"]
kept = torch.load(a.kept)
say("loaded", [r["text"] for r in kept])


def chains(r, first, last, depth, A=None, chunk=2048):
    """chains from the positions first .. last - 1 of text r (a token there, its successor wanted). A: None for the drafter's own head. Returns guesses [n, depth] and the vectors x [n, depth, 1024]"""
    s, ids, gs, xs = r["start"], torch.tensor(r["ids"], device=a.dev), [], []
    for b in range(first, last, chunk):
        e = min(last, b + chunk)
        lo = max(0, b - s - a.see - 1)
        kv = {f: tuple(v[lo:e - s].to(a.dev).float() for v in r["kv"][f]) for f in (False, True)}
        rel = torch.arange(b, e, device=a.dev)
        h, tok, g, xx = r["h"][b - 1 - s:e - 1 - s].to(a.dev).float(), ids[b:e], [], []
        for _ in range(depth):
            x = body(d, E[tok] * G.embed_scale, h, rel, kv, s + lo)
            tok = (x @ O.T if A is None else (x @ A.T) @ E.T).argmax(-1); h = x @ P.T
            g.append(tok); xx.append(x)
        gs.append(torch.stack(g, 1)); xs.append(torch.stack(xx, 1).half().cpu())
    return torch.cat(gs), torch.cat(xs)


def body(d, e, h, pos, kv, start):
    """Drafter.step up to its last norm, for keys and values that begin at position `start`"""
    keep = d.t["model.embed_tokens.weight"], d.t["post_projection.weight"]
    d.t["model.embed_tokens.weight"] = d.t["post_projection.weight"] = torch.eye(1024, device=a.dev)
    out = d.step(e, h, pos, kv, a.see, a.see, start=start)[0]
    d.t["model.embed_tokens.weight"], d.t["post_projection.weight"] = keep
    return out


def judge(name, A):
    n = right = first = 0
    line = []
    for r in kept:
        if r["text"] in a.train: continue
        n0, T = r["prompt"], len(r["ids"]) - r["prompt"]
        g = chains(r, n0, n0 + T - 1, 14, A)[0].tolist()
        k = [next((q for q in range(14) if i + 1 + q >= T or c[q] != r["ids"][n0 + i + 1 + q]), 14) for i, c in enumerate(g)]
        n += len(k); right += sum(k); first += sum(v > 0 for v in k); line.append(f"{r['text']} {sum(v > 0 for v in k) / len(k):.3f}/{sum(k) / len(k):.2f}")
    say(f"{name}: first right {first / n:.4f}, in a row {right / n:.3f};", " ".join(line))


if a.load:
    res = []
    with torch.inference_mode():
        for head, A in (("own", None), ("fitted", torch.load(a.load)["A"].to(a.dev))):
            for r in kept:
                n0, T = r["prompt"], len(r["ids"]) - r["prompt"]
                res.append(dict(text=r["text"], prompt=n0, see=head, head=head, tokens=r["ids"][n0:], guess=chains(r, n0, n0 + T, 14, A)[0].tolist()))
            say(head)
    Path(a.out).write_text(json.dumps(res) + "\n"); print("exit 0"); sys.exit(0)
with torch.inference_mode():
    judge("own head", None)
    gram = lambda c: ((E * c[:, None]).T.double() @ E.double(), (E * c[:, None]).T.double() @ O.double())
    count = torch.zeros(G.vocab, device=a.dev)
    for r in kept:
        if r["text"] in a.train: count += torch.bincount(torch.tensor(r["ids"], device=a.dev), minlength=G.vocab).float()
    fits = {}
    for name, c in (("least squares", torch.ones(G.vocab, device=a.dev)), ("least squares, weighted", count.sqrt() + .02)):
        X, Y = gram(c)
        A = torch.linalg.solve(X + 1e-6 * X.diagonal().mean() * torch.eye(len(X), device=a.dev), Y).float()
        say(name, "relative error", float(((E @ A - O).pow(2).sum(1) * c).sum() / (O.pow(2).sum(1) * c).sum()))
        fits[name] = A; judge(name, A)
    data = []
    for r in kept:
        if r["text"] in a.train: data.append(chains(r, max(r["start"] + a.see, 1), r["prompt"], 4)[1].reshape(-1, 1024))
    data = torch.cat(data)
    say("training vectors", tuple(data.shape))
A = torch.nn.Parameter(fits["least squares, weighted"].clone().detach())
o = torch.optim.Adam([A], lr=a.rate * float(A.detach().pow(2).mean().sqrt()) * 10)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, a.steps)
tot = 0.
for i in range(a.steps):
    x = data[torch.randint(len(data), (a.batch,))].to(a.dev).float()
    with torch.no_grad(): z = torch.softmax(x @ O.T, -1)
    loss = -(z * torch.log_softmax((x @ A.T) @ E.T, -1)).sum(-1).mean() + (z * torch.log(z + 1e-9)).sum(-1).mean()
    o.zero_grad(); loss.backward(); o.step(); sch.step()
    tot += float(loss.detach())
    if i % 250 == 249: say(f"step {i + 1}: divergence {tot / 250:.4f}"); tot = 0.
    if i % 1000 == 999:
        with torch.inference_mode(): judge(f"trained, {i + 1} steps", A.detach())
torch.save(dict(A=A.detach().cpu(), **{k: v.cpu() for k, v in fits.items()}), a.out)
print("exit 0")
