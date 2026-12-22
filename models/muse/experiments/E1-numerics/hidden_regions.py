"""Where does an isolated logit error start? The hidden vector behind every region (after layers 10, 21, 32, 43, 51, before the output norm): golden, the emulation of the wafer's roundings, and the wafer itself.

    python models/muse/experiments/E1-numerics/hidden_regions.py run GGUF TRANSCRIPTS OUT --configs golden,all,x,steps [--cases math:96-98,json:46-48,json:125-127]
    python models/muse/experiments/E1-numerics/hidden_regions.py compare OUT [--probe probe.npz]

Case (text, k): prompt + golden's first k tokens have been read; h is that of the last of them, which makes token k. OUT/<config>.npz: names, k, position, h [cases, 5, 6656] (the probe's layout, tests/probe_hidden.py).
Error of a hidden vector against golden's: |h - g| / |g|; also the length |h| / |g| - 1 and the part of the error that is not along g, because a change of length alone moves the raw logit but no choice.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulate import Wafer                                                                # noqa: E402
from models.muse.gen.shape import REGIONS                                                # noqa: E402
from models.muse.ref.model import GGUFWeights, Model                                     # noqa: E402

LAYERS = tuple(b - 1 for _, b, _ in REGIONS)


def cases(text):
    out = []
    for c in text.split(","):
        n, k = c.split(":")
        a, *b = (int(v) for v in k.split("-"))
        out += [(n, i) for i in range(a, (b or [a])[0] + 1)]
    return out


def run(a):
    w, C = GGUFWeights(a.gguf), cases(a.cases)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for config in a.configs.split(","):
        t, h, pos = time.time(), np.empty((len(C), len(LAYERS), 6656), np.float32), []
        for name in dict.fromkeys(n for n, _ in C):
            z = np.load(Path(a.transcripts) / f"{name}.npz")
            p = len(z["prompt"])
            ids = np.concatenate((z["prompt"], z["generated"]))[:p + max(k for n, k in C if n == name)].tolist()
            m = Model(w) if config == "golden" else Wafer(w, config)
            s = m.new(len(ids) if config == "golden" else 1)
            s.cap = len(ids)
            f = m.forward([(s, ids)], logits=None, features=LAYERS, chunk=a.chunk).features
            for i, (n, k) in enumerate(C):
                if n == name: h[i] = f[p + k - 1]
        for n, k in C: pos.append(len(np.load(Path(a.transcripts) / f"{n}.npz")["prompt"]) + k - 1)
        np.savez(Path(a.out) / f"{config}.npz", names=np.array([n for n, _ in C]), k=np.array([k for _, k in C]), position=np.array(pos), h=h)
        print(f"{config}: {time.time() - t:.0f} s", flush=True)


def errors(h, g):
    d = h.astype(np.float64) - g
    n = np.linalg.norm(g)
    along = d @ g / n
    return np.linalg.norm(d) / n, np.linalg.norm(h) / n - 1, np.linalg.norm(d - along / n * g) / n


def compare(a):
    O = Path(a.out)
    H = {f.stem: dict(np.load(f)) for f in O.glob("*.npz")}
    G = H.pop("golden")
    key = lambda z: {(str(n), int(k)): i for i, (n, k) in enumerate(zip(z["names"], z["k"]))}
    of = lambda z, c: z["h"][key(z)[c]].astype(np.float64)
    order = [c for c in ("all", *sorted(set(H) - {"all"})) if c in H]
    pairs = [(f"{c} - golden", H[c], G) for c in order]
    if a.probe:
        W = dict(np.load(a.probe))
        print(f"Probe: {len(W['k'])} cases, finite {bool(np.isfinite(W['h']).all())}, both runs of every case the same bits: {bool(np.all(W['same']))}\n")
        for (n, k), i in key(W).items():
            if (n, k) in key(G): assert int(G["position"][key(G)[n, k]]) == int(W["position"][i]), (n, k)
        pairs = [("WAFER - golden", W, G)] + pairs + ([("WAFER - all", W, H["all"])] if "all" in H else [])
    C = sorted(key(G), key=lambda c: (c[0], c[1]))
    line = lambda c: print("| " + " | ".join(c) + " |")
    for what, f in (("relative error |a - b| / |b|", lambda e: f"{e[0]:.2%}"), ("length |a| / |b| - 1", lambda e: f"{e[1]:+.2%}")):
        print(f"### {what}\n")
        line(["text, token", "pair"] + [f"after layer {l}" for l in LAYERS]); line(["---"] * (2 + len(LAYERS)))
        for c in C:
            for label, x, y in pairs:
                if c in key(x) and c in key(y): line([f"{c[0]} {c[1]}", label] + [f(errors(of(x, c)[r], of(y, c)[r])) for r in range(len(LAYERS))])
        print()
    src = W if a.probe else H["all"]
    print("### The first region in which a position leaves its neighbours (error more than 3 times that of both)\n")
    err = lambda c: np.array([errors(of(src, c)[r], of(G, c)[r])[0] for r in range(len(LAYERS))])
    for n, k in C:
        if (n, k - 1) not in C or (n, k + 1) not in C: continue
        e, left, right = err((n, k)), err((n, k - 1)), err((n, k + 1))
        out = np.flatnonzero(e > 3 * np.maximum(left, right))
        if not len(out): print(f"{n} {k}: in no region; error {[f'{v:.2%}' for v in e]}, neighbours {[f'{v:.2%}' for v in left]} and {[f'{v:.2%}' for v in right]}\n"); continue
        r = int(out[0])
        g, d = of(G, (n, k))[r], of(src, (n, k))[r] - of(G, (n, k))[r]
        o = np.argsort(-np.abs(d))[:10]
        print(f"{n} {k}: region {r}, layers {LAYERS[r - 1] + 1 if r else 0} to {LAYERS[r]}. Error {e[r]:.2%} (region before {e[r - 1] if r else 0:.2%}; neighbours here {left[r]:.2%} and {right[r]:.2%}). "
              f"The ten dims hold {np.sum(d[o] ** 2) / np.sum(d ** 2):.0%} of the squared error; rms of h {np.sqrt((g * g).mean()):.2f}, of the error {np.sqrt((d * d).mean()):.3f}\n")
        others = [(c, H[c]) for c in order]
        line(["dim", "golden", "wafer" if a.probe else "all"] + ([c for c, _ in others] if a.probe else [])); line(["---"] * (3 + (len(others) if a.probe else 0)))
        for q in o: line([str(q), f"{g[q]:.3f}", f"{g[q] + d[q]:.3f}"] + ([f"{of(z, (n, k))[r, q]:.3f}" for _, z in others] if a.probe else []))
        if a.probe and "all" in H:
            x = of(H["all"], (n, k))[r] - g
            print(f"\nDirection of the wafer's error against the emulation's: cosine {x @ d / np.linalg.norm(x) / np.linalg.norm(d):+.2f}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    s = sub.add_parser("run")
    for n in ("gguf", "transcripts", "out"): s.add_argument(n)
    s.add_argument("--configs", default="golden,all"); s.add_argument("--cases", default="math:96-98,json:125-127,json:46-48"); s.add_argument("--chunk", type=int, default=256)
    s = sub.add_parser("compare"); s.add_argument("out"); s.add_argument("--probe")
    a = ap.parse_args()
    globals()[a.what](a)
