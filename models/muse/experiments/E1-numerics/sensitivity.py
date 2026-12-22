"""How much does the model itself amplify a small error at one position? Golden in f32 (no rounding of the wafer anywhere), with random noise added once to h after one layer, at one position, many times.

    python models/muse/experiments/E1-numerics/sensitivity.py GGUF TRANSCRIPTS --cases math:97,math:96,json:47,json:46,json:126,json:125 [--after 10] [--noise 0.0011] [--draws 24] [--out f.npz]

Case (text, k): the position that makes token k (prompt + golden's first k tokens have been read). K and V of the positions before it are golden's own. The noise is the same size in every dim: |noise| = --noise |h|;
0.11 % is what the wafer and the emulation have behind the first region (layer 10) at every position. Printed: the relative error of h after layers 21, 32, 43, 51 over the draws.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.ref.model import GGUFWeights, Model, rope                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("transcripts"); ap.add_argument("--cases", required=True); ap.add_argument("--after", type=int, default=10); ap.add_argument("--noise", type=float, default=0.0011)
ap.add_argument("--draws", type=int, default=24); ap.add_argument("--out")
a = ap.parse_args()
m, rng, SEEN = Model(GGUFWeights(a.gguf)), np.random.default_rng(0), (21, 32, 43, 51)
cases = sorted((n, int(k)) for n, k in (c.split(":") for c in a.cases.split(",")))
read, res = {}, {}
print(f"noise of {a.noise:.2%} after layer {a.after}, {a.draws} draws; relative error of h after layer " + ", ".join(map(str, SEEN)) + ": smallest / median / largest", flush=True)
for name, k in cases:
    z = np.load(Path(a.transcripts) / f"{name}.npz")
    ids = np.concatenate((z["prompt"], z["generated"])).tolist()
    n = len(z["prompt"]) + k - 1                                                 # the position at work; everything before it has been read
    s = read.setdefault(name, m.new(len(z["prompt"]) + max(q for t, q in cases if t == name) + 1))
    if s.n < n: m.forward([(s, ids[s.n:n])], logits=None, chunk=256)
    assert s.n == n
    f = {}
    copies = [m.new(0) for _ in range(a.draws + 1)]                              # one sequence per draw, the first without noise
    for c in copies:
        c.n, c.cap = n, s.cap
        c.k, c.v = [x[:n + 1].copy() for x in s.k], [x[:n + 1].copy() for x in s.v]
    h = np.repeat(m.embed([ids[n]]), len(copies), 0)
    rot, spans = rope(next(t for t in m.c.layer_rope_theta if t), m.c.head_dim, np.full(len(copies), n)), [(c, i, i + 1) for i, c in enumerate(copies)]
    for l in m.layers:
        h = m.layer(l, h, spans, rot)
        if l == a.after:
            e = rng.standard_normal((a.draws, h.shape[1])).astype(np.float32)
            h[1:] += e * (a.noise * np.linalg.norm(h[0]) / np.linalg.norm(e, axis=1, keepdims=True))
        if l in SEEN: f[l] = np.linalg.norm(h[1:] - h[0], axis=1) / np.linalg.norm(h[0])
    del copies
    res[name, k] = np.stack([f[l] for l in SEEN], 1)
    print(f"{name} {k}: " + "; ".join(f"{v.min():.2%} / {np.median(v):.2%} / {v.max():.2%}" for v in res[name, k].T), flush=True)
if a.out: np.savez(a.out, names=np.array([n for n, _ in res]), k=np.array([k for _, k in res]), errors=np.stack(list(res.values())), layers=np.array(SEEN), noise=a.noise, after=a.after)
