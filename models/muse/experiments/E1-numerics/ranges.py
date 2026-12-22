"""Ranges of every value the wafer sends or stores, from the golden model (f32) on real text, per layer.

    python models/muse/experiments/E1-numerics/ranges.py run GGUF TRANSCRIPTS OUT.json --only code,json,chinese [--prompts prompts.json: names only found there are taken as bare prompts]
    python models/muse/experiments/E1-numerics/ranges.py table OUT.json [OUT2.json ...]

Teacher forcing of whole texts, position 0 (the begin-of-text token) included. Values are collected in histograms with 16 bins per factor of two, so a quantile is the upper edge of its bin (at most 4 % too high);
maxima are exact, with the position where they occur.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.ref.model import F32, GGUFWeights, Model, rms, rotate, sigmoid, silu, softmax          # noqa: E402

LOG2E = np.log2(np.e)


class Hist:
    """|x| of many values: 16 bins per octave, exact maximum and its position"""

    def __init__(self): self.h, self.max, self.at = np.zeros(4096, np.int64), 0.0, -1

    def add(self, x, pos):
        """x [positions, ...]"""
        a = np.abs(np.ascontiguousarray(x, F32)).reshape(len(x), -1)
        self.h += np.bincount((a.view(np.uint32) >> 19).reshape(-1), minlength=4096)
        m = a.max(1)
        i = int(m.argmax())
        if m[i] > self.max: self.max, self.at = float(m[i]), int(pos[i])

    @staticmethod
    def edge(i): return float(np.array((i + 1) << 19, np.uint32).view(F32))

    def quantile(self, q):
        c = np.cumsum(self.h)
        return self.edge(int(np.searchsorted(c, q * c[-1])))

    def above(self, x):
        """share of values above x, a power of two"""
        i = int(np.array(x, F32).view(np.uint32) >> 19)
        return float(self.h[i:].sum() / self.h.sum())

    def dump(self): return dict(max=self.max, at=self.at, n=int(self.h.sum()), bins={int(i): int(self.h[i]) for i in np.flatnonzero(self.h)})


class Traced(Model):
    """Model.layer and Model.attend with recorders; the arithmetic is unchanged (checked against Model in `run`)"""

    def __init__(self, w):
        super().__init__(w)
        self.hist, self.range = {}, {}

    def rec(self, l, what, x): self.hist.setdefault((l, what), Hist()).add(x, self.pos)

    def lohi(self, l, what, v):
        """smallest and largest of one value per position (or per position and head), with positions"""
        v = np.asarray(v).reshape(len(self.pos), -1)
        a, b = v.min(1), v.max(1)
        i, j = int(a.argmin()), int(b.argmax())
        r = self.range.setdefault((l, what), [np.inf, -1, -np.inf, -1])
        if a[i] < r[0]: r[:2] = float(a[i]), int(self.pos[i])
        if b[j] > r[2]: r[2:] = float(b[j]), int(self.pos[j])

    def attend(self, l, s, q, k, v):
        c, T, n = self.c, q.shape[0], s.n
        local = c.layer_types[l] == "sliding_attention"
        s.k[l][n:n + T], s.v[l][n:n + T] = k, v
        g, per = c.num_key_value_heads, c.num_attention_heads // c.num_key_value_heads
        o = np.empty_like(q)
        hi_y, lo_y, top_y = np.full(T, -np.inf), np.full(T, np.inf), np.full((T, c.num_attention_heads), np.inf)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            lo, hi = max(0, n + t0 - c.sliding_window + 1) if local else 0, n + t1
            pos, col = np.arange(n + t0, hi)[:, None], np.arange(lo, hi)[None]
            ban = col > pos
            if local: ban |= col <= pos - c.sliding_window
            for i in range(g):
                z = q[t0:t1, per * i:per * (i + 1)].reshape(-1, c.head_dim) @ s.k[l][lo:hi, i].T
                z *= F32(c.head_dim ** -0.5)
                zz = z.reshape(t1 - t0, per, -1)
                m = np.broadcast_to(ban[:, None], zz.shape)
                zz[m] = np.inf
                lo_y[t0:t1] = np.minimum(lo_y[t0:t1], zz.min((1, 2)))
                zz[m] = -np.inf
                top_y[t0:t1, per * i:per * (i + 1)] = zz.max(2)
                o[t0:t1, per * i:per * (i + 1)] = (softmax(z) @ s.v[l][lo:hi, i]).reshape(t1 - t0, per, -1)
        self.lohi(l, "score, all visible slots (log2)", np.stack([lo_y, top_y.max(1)], 1) * LOG2E)
        self.lohi(l, "largest score of a query (log2)", top_y * LOG2E)
        return o

    def layer(self, l, h, spans, rot):
        c, w, p = self.c, self.w, f"layers.{l}."
        a, R = p + "self_attn.", h.shape[0]
        (s, _, _), = spans
        self.pos = np.arange(s.n, s.n + R)
        one = lambda x: np.sqrt((x * x).mean(-1))
        pre = w.scale(p + "input_layernorm.weight")
        self.rec(l, "x attention", h * pre); self.lohi(l, "rms h attention", one(h))
        x = rms(h, c.rms_norm_eps) * pre
        q, k, v = (w.product(a + f"{n}_proj.weight", x).reshape(R, -1, c.head_dim) for n in "qkv")
        for n, t in (("q", q), ("k", k), ("v", v)):
            self.rec(l, n, t)
            if n != "v": self.lohi(l, f"rms {n} per head", one(t))
        q, k = rms(q, c.rms_norm_eps) * w.qk_scale(l), rms(k, c.rms_norm_eps)
        if c.layer_rope_theta[l]: q, k = rotate(q, *rot), rotate(k, *rot)
        o = self.attend(l, s, q, k, v).reshape(R, -1)
        g = w.product(a + "gate_proj.weight", x)
        self.rec(l, "o before gate", o); self.rec(l, "gate input attention", g)
        o = o * sigmoid(g)
        self.rec(l, "o after gate", o)
        y = w.product(a + "o_proj.weight", o)
        self.lohi(l, "rms output attention", one(y))
        h = h + rms(y, c.post_norm_eps) * w.scale(p + "post_attention_layernorm.weight")
        pre = w.scale(p + "pre_feedforward_layernorm.weight")
        self.rec(l, "x mlp", h * pre); self.lohi(l, "rms h mlp", one(h))
        x = rms(h, c.rms_norm_eps) * pre
        g, u = w.product(p + "mlp.gate_proj.weight", x), w.product(p + "mlp.up_proj.weight", x)
        act = silu(g) * u
        self.rec(l, "gate input mlp", g); self.rec(l, "u", u); self.rec(l, "activation", act)
        y = w.product(p + "mlp.down_proj.weight", act)
        self.lohi(l, "rms output mlp", one(y))
        h = h + rms(y, c.post_norm_eps) * w.scale(p + "post_feedforward_layernorm.weight")
        self.rec(l, "h after layer", h)
        return h


def run(a):
    m = Traced(GGUFWeights(a.gguf))
    prompts = json.loads(Path(a.prompts).read_text()) if a.prompts else {}
    seen = {}
    for name in a.only.split(","):
        f, t = Path(a.transcripts) / f"{name}.npz", time.time()
        if f.exists() and not a.bare:
            z = np.load(f)
            ids = np.concatenate((z["prompt"], z["generated"][:-1])).tolist()
        else: ids = prompts[name]["ids"]
        o = m.forward([(m.new(len(ids)), ids)], logits=None, chunk=a.chunk)
        seen[name] = len(ids)
        if a.check:
            b = Model(m.w)
            e = np.abs(b.forward([(b.new(len(ids)), ids)], logits=None, chunk=a.chunk).hidden - o.hidden).max()
            print(f"{name}: traced against Model: largest difference {e}", flush=True)
            assert e == 0
        print(f"{name}: {len(ids)} positions in {time.time() - t:.0f} s", flush=True)
        Path(a.out).write_text(json.dumps(dict(texts=seen, hist={f"{l}|{k}": h.dump() for (l, k), h in m.hist.items()}, range={f"{l}|{k}": r for (l, k), r in m.range.items()})))


def merge(files):
    texts, hist, rng = {}, {}, {}
    for f in files:
        d = json.loads(Path(f).read_text())
        texts.update(d["texts"])
        for k, v in d["hist"].items():
            l, n = k.split("|")
            h = hist.setdefault((n, int(l)), Hist())
            for i, c in v["bins"].items(): h.h[int(i)] += c
            if v["max"] > h.max: h.max, h.at = v["max"], v["at"]
        for k, v in d["range"].items():
            l, n = k.split("|")
            r = rng.setdefault((n, int(l)), list(v))
            if v[0] < r[0]: r[:2] = v[:2]
            if v[2] > r[2]: r[2:] = v[2:]
    return texts, hist, rng


def table(a):
    texts, H, R = merge(a.files)
    layers = sorted({l for _, l in H})
    f = lambda x: f"{x:.3g}" if abs(x) < 1e5 else f"{x:.2e}"
    line = lambda c: print("| " + " | ".join(c) + " |")
    head = lambda c: (line(c), line(["---"] * len(c)))
    print("Texts: " + ", ".join(f"{k} ({v} positions)" for k, v in texts.items()) + "\n")
    print("### Over all layers\n")
    head(["value", "largest", "layer", "position", "99.99 % (worst layer)", "median (lowest layer)", "1 % (lowest layer)"])
    for n in dict.fromkeys(n for n, _ in H):
        L = max(layers, key=lambda l: H[n, l].max)
        line([n, f(H[n, L].max), str(L), str(H[n, L].at), f(max(H[n, l].quantile(.9999) for l in layers)), f(min(H[n, l].quantile(.5) for l in layers)), f(min(H[n, l].quantile(.01) for l in layers))])
    print()
    head(["one value per position (and head)", "smallest", "layer", "position", "largest", "layer", "position"])
    for n in dict.fromkeys(n for n, _ in R):
        i, j = min(layers, key=lambda l: R[n, l][0]), max(layers, key=lambda l: R[n, l][2])
        line([n, f(R[n, i][0]), str(i), str(R[n, i][1]), f(R[n, j][2]), str(j), str(R[n, j][3])])
    print("\n### Gates beyond the table (|g| > 16), share of the values\n")
    for n in ("gate input mlp", "gate input attention"):
        s = [H[n, l].above(16.0) for l in layers]
        print(f"* {n}: {sum(H[n, l].h[int(np.array(16, F32).view(np.uint32) >> 19):].sum() for l in layers)} of {sum(int(H[n, l].h.sum()) for l in layers)} values, worst layer {int(np.argmax(s))} with {max(s):.2e}")
    print("\n### Per layer: largest / 99.99 % quantile\n")
    names = list(dict.fromkeys(n for n, _ in H))
    head(["layer"] + names)
    for l in layers: line([str(l)] + [f"{f(H[n, l].max)} / {f(H[n, l].quantile(.9999))}" for n in names])
    print("\n### Per layer: smallest .. largest of one value per position (and head)\n")
    names = list(dict.fromkeys(n for n, _ in R))
    head(["layer"] + names)
    for l in layers: line([str(l)] + [f"{f(R[n, l][0])} .. {f(R[n, l][2])}" for n in names])


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="what")
s = sub.add_parser("run")
s.add_argument("gguf"); s.add_argument("transcripts"); s.add_argument("out"); s.add_argument("--only", required=True); s.add_argument("--prompts"); s.add_argument("--chunk", type=int, default=256)
s.add_argument("--bare", action="store_true", help="prompts only"); s.add_argument("--check", action="store_true")
s = sub.add_parser("table"); s.add_argument("files", nargs="+")
a = ap.parse_args()
globals()[a.what](a)
