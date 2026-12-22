"""Two published engines differ in the drafting layer's input norm: each residual stream by itself (llama.cpp) or all 4
x 2,048 values together (SGLang, vLLM; now ref/model.py). Which one makes the better drafts? On the model's own
replies.
python norms.py --model M --own DIR --cache FILE.npz [--positions 170] [--names ..]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref.model import HC, D, Model, Weights, rms      # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--own", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--positions", type=int, default=170)
ap.add_argument("--names", nargs="*", default=["chat_lisbon", "code_lru"])
ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)


class PerStream(Model):
    def draft_in(self, h, nxt):
        w = self.w
        e = rms(w.embed_rows(np.asarray(nxt)), w("mtp.pre_fc_norm_embedding.weight"))
        return F.linear(e, w("mtp.fc_embedding.weight"))[:,
            None] + F.linear(rms(h, w("mtp.pre_fc_norm_hidden.weight").view(HC, D)), w("mtp.fc_hidden.weight"))


w = Weights(a.model)
per, joint = PerStream(w), Model(w)
c = dict(np.load(a.cache)) if Path(a.cache).exists() else {}
tot = {}
for n in a.names:
    d = json.loads((Path(a.own) / f"{n}.json").read_text())
    ids = (d["prompt"] + d["generated"])[:a.positions]
    n0 = len(d["prompt"])
    T = len(ids)
    if n not in c:
        st = per.new_state()
        st["ids"] = list(ids)
        h = per.embed(ids)
        for l in range(per.n_layers):
            h = per.layer(l, h, st["layers"][l], ids, st, 0)
            st["layers"][l].clear()
        c[n] = h.numpy()
        np.savez(a.cache, **c)
    h = torch.from_numpy(c[n])
    print(f"{n}: rms of the four streams {[round(float(x), 2) for x in h.pow(2).mean((0, 2)).sqrt()]}", flush=True)
    for name, m in (("per stream", per), ("all together", joint)):
        mt = {}
        y, z = m.draft(h[:-1], ids[1:], mt, 0)
        d1 = z.argmax(-1).tolist()
        r = [0] * 5
        q = [0] * 5
        nll = float(-torch.log_softmax(z[n0 - 1:T - 2], -1).gather(1, torch.tensor(ids[n0 + 1:])[:, None]).mean())
        for i in range(n0 - 1, T - 6):
            st = dict(K=mt["K"][:i + 1].clone(), V=mt["V"][:i + 1].clone(), B=mt["B"][:(i + 1) // 4].clone(),
                tail=mt["ik"][(i + 1) // 4 * 4:i + 1].clone())
            cy, t = y[i:i + 1], d1[i]
            for k in range(4):
                q[k] += 1
                good = t == ids[i + 2 + k]
                r[k] += good
                if not good: break
                cy, z1 = m.draft(cy, [t], st, i + 1 + k)
                t = int(z1[0].argmax())
        E = 1 + sum(r[:4]) / q[0]
        o = tot.setdefault(name, [[0] * 4, [0] * 4])
        o[0] = [x + y_ for x, y_ in zip(o[0], r)]
        o[1] = [x + y_ for x, y_ in zip(o[1], q)]
        print(f"   {name:13} first draft's nll {nll:.3f}; right at depth 1..4: "
            + ", ".join(f"{r[k]}/{q[k]}" for k in range(4)) + f"; tokens per round with 4 drafts {E:.2f}", flush=True)
for n, (r, q) in tot.items():
    print(f"both texts, {n}: " + ", ".join(f"{x}/{y_} = {x / max(1, y_):.2f}" for x, y_ in zip(r, q))
        + f"; tokens per round {1 + sum(r) / q[0]:.2f}")
print("NORMS DONE")
