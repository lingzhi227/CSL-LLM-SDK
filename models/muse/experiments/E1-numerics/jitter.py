"""Are the wafer's isolated errors what its roundings do by chance? The emulation (`all`) of a whole text several times, each time with a tiny random change of the embeddings, so that all roundings fall differently.

    python models/muse/experiments/E1-numerics/jitter.py run GGUF TRANSCRIPTS GOLDEN_DIR OUT.npz --text json --new 256 --draws 5
    python models/muse/experiments/E1-numerics/jitter.py table OUT.npz [--wafer out.json --text json] [--at 47,126]

Draw 0 has no jitter. For every generated token: error of h behind the last layer against golden, and the logit difference as tests/gate.py reports it (raw head sum with golden's norm factor, official units before the
cap), so that the wafer's own logits can stand beside it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulate import Wafer                                                        # noqa: E402
from models.muse.ref.model import F32, GGUFWeights, Model                        # noqa: E402


class Jitter(Wafer):
    def __init__(self, w, seed, size=1e-4):
        super().__init__(w, "all")
        self.rng, self.size = np.random.default_rng(seed), size if seed else 0.0

    def embed(self, ids):
        h = super().embed(ids)
        return h + (self.size * self.rng.standard_normal(h.shape)).astype(F32) if self.size else h


def run(a):
    w, z = GGUFWeights(a.gguf), np.load(Path(a.transcripts) / f"{a.text}.npz")
    p, tok = len(z["prompt"]), z["generated"][:a.new]
    ids = np.concatenate((z["prompt"], tok[:-1])).tolist()
    g, gm = np.asarray(np.load(Path(a.golden) / f"{a.text}.npy", mmap_mode="r")[p - 1:len(ids)]), Model(w)
    norm = np.sqrt((g * g).mean(-1) + F32(gm.c.rms_norm_eps))
    own = np.concatenate([gm.logits(g[i:i + 64])[np.arange(len(g[i:i + 64])), tok[i:i + 64]] for i in range(0, len(g), 64)])
    err, d = [], []
    for seed in range(a.draws):
        t, m = time.time(), Jitter(w, seed)
        s = m.new(1); s.cap = len(ids)
        h = m.forward([(s, ids)], logits=None).hidden[p - 1:]
        err.append(np.linalg.norm(h - g, axis=1) / np.linalg.norm(g, axis=1))
        x = m.f16(h * w.scale("norm.weight") * F32(2.0 ** -m.XS), "head")
        raw = np.concatenate([m.product("lm_head.weight", x[i:i + 64])[np.arange(len(x[i:i + 64])), tok[i:i + 64]] for i in range(0, len(x), 64)])
        d.append(raw * F32(2.0 ** m.XS) / norm * gm.c.output_multiplier - own)
        np.savez(a.out, text=a.text, prompt=p, error=np.stack(err), d=np.stack(d), own=own)
        print(f"draw {seed}: {time.time() - t:.0f} s; error of h: median {np.median(err[-1]):.2%}, 99 % {np.quantile(err[-1], .99):.1%}, largest {err[-1].max():.1%} at token {err[-1].argmax()}; tokens above 5 %: {np.flatnonzero(err[-1] > .05).tolist()}; "
              f"|logit difference|: median {np.median(np.abs(d[-1])):.3f}, 99 % {np.quantile(np.abs(d[-1]), .99):.2f}, largest {np.abs(d[-1]).max():.2f} at token {np.abs(d[-1]).argmax()}", flush=True)


def table(a):
    z = np.load(a.out)
    rows = {f"emulation, draw {i}": v for i, v in enumerate(z["d"])}
    if a.wafer:
        r = next(r for r in json.loads(Path(a.wafer).read_text()) if r["name"] == str(z["text"]))
        g = json.loads(Path(a.wafer).with_name("gate.json").read_text())
        rows = {"WAFER": np.array(next(x for x in g["runs"] if x["name"] == r["name"] and "logit_difference" in x)["logit_difference"]["all"])} | rows
    at = [int(v) for v in a.at.split(",")] if a.at else []
    line = lambda c: print("| " + " | ".join(c) + " |")
    line(["source", "median |d|", "90 %", "99 %", "largest (token)", "tokens above 0.3", "above 0.5", "above 1"] + [f"d at token {t}" for t in at]); line(["---"] * (8 + len(at)))
    for k, d in rows.items():
        x = np.abs(d)
        line([k, f"{np.median(x):.3f}", f"{np.quantile(x, .9):.3f}", f"{np.quantile(x, .99):.2f}", f"{x.max():.2f} ({x.argmax()})", *(str((x > v).sum()) for v in (.3, .5, 1)), *(f"{d[t]:+.2f}" for t in at)])
    if at:
        print("\nError of h behind the last layer at these tokens, over the draws: " + "; ".join(f"token {t}: {', '.join(f'{v:.1%}' for v in z['error'][:, t])}" for t in at))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    s = sub.add_parser("run")
    for n in ("gguf", "transcripts", "golden", "out"): s.add_argument(n)
    s.add_argument("--text", required=True); s.add_argument("--new", type=int, default=256); s.add_argument("--draws", type=int, default=5)
    s = sub.add_parser("table"); s.add_argument("out"); s.add_argument("--wafer"); s.add_argument("--at")
    a = ap.parse_args()
    globals()[a.what](a)
