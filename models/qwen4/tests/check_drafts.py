"""The drafting layer's cache, cut back to an earlier position as experiments/E2-drafts/accept.py does: with the
verified inputs the next step must give what the pass over the whole text gives.
python models/qwen4/tests/check_drafts.py --model M --own DIR [--name chat_lisbon] [--positions 110]"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.model import Model, Weights                  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--own", required=True)
ap.add_argument("--name", default="chat_lisbon")
ap.add_argument("--positions", type=int, default=110)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
d = json.loads((Path(a.own) / f"{a.name}.json").read_text())
ids = (d["prompt"] + d["generated"])[:a.positions]
m = Model(Weights(a.model))
st = m.new_state()
st["ids"] = list(ids)
h = m.embed(ids)
for l in range(m.n_layers):
    h = m.layer(l, h, st["layers"][l], ids, st, 0)
    st["layers"][l].clear()
mt = {}
y, z = m.draft(h[:-1], ids[1:], mt, 0)
T = len(ids)
worst = 0
n0 = len(d["prompt"])
same = top = 0
cut = lambda i: dict(K=mt["K"][:i + 1].clone(), V=mt["V"][:i + 1].clone(), B=mt["B"][:(i + 1) // 4].clone(),
    tail=mt["ik"][(i + 1) // 4 * 4:i + 1].clone())
for i in range(40, T - 3):  # the cache after position i, then position i + 1 with its verified inputs
    y1, z1 = m.draft(h[i + 1:i + 2], [ids[i + 2]], cut(i), i + 1)
    e = float((y1 - y[i + 1]).norm() / y[i + 1].norm())
    worst = max(worst, e)
    same += int(z1[0].argmax() == z[i + 1].argmax())
    top += 1
print(f"cut cache, verified inputs, {top} positions: largest relative difference {worst:.1e}, same draft {same} of {top}:",
    "ok" if worst < 1e-4 else "WRONG")
# what does the second draft depend on? the streams of the drafting layer itself (as published) or those of the main
# model at the same place, and the rope position
g = [i for i in range(n0 - 1, T - 4) if int(z[i].argmax()) == ids[i + 2]]
res = {}
for name, f in dict(own_streams=lambda i: y[i:i + 1], main_streams=lambda i: h[i:i + 1],
        main_streams_next_position=lambda i: h[i + 1:i + 2]).items():
    res[name] = sum(int(m.draft(f(i), [ids[i + 2]], cut(i), i + 1)[1][0].argmax()) == ids[i + 3] for i in g) / len(g)
print(f"{len(g)} places where the first draft is right; second draft right with",
    {k: round(v, 3) for k, v in res.items()},
    "(main_streams_next_position is what a verified pass would use: the upper bound)")
