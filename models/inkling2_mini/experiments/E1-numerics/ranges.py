"""Value ranges along the exact chain on real text: what goes through f16 or through an exponent window on the wafer, per layer application and per stretch of the context; and what the choice of the 8 experts depends on.

    python ranges.py --model M --texts F.json .. --out DIR [--chunk 256] [--most N] [--work DIR]          -> DIR/ranges_<text>.json, written again after every 2,048 positions
    --work: also what compare.py wants from the golden chain (texts longer than 2,000 tokens)

Per quantity and application: largest magnitude, smallest and largest value, rms, and the exponents (2^e <= |x|) below which 0.1 %, 1 % and 50 % of the non-zero values lie. Per quantity and stretch of the context
(0 - 1K - 2K - 4K - 8K - 16K - 32K): smallest and largest value over the applications.

Names: h, h_mid (the sum before attention / experts), states (normalised), w_h (experts' norm weight times the raw sum: the router's packet), x_att, x_exp, x_head (w u, before the norm factor), r_att, r_exp (those factors),
z, fg (gates), q_raw, rel_raw, k_conv, v_conv (before clips and norm) and len_* (length of a head's vector), fv = 1 / rms(v), bias, score (largest of a query, bias included), sink, l (log2 of sum exp over the positions),
o_raw, sigma (gate logits), o, attn_total, attn_out (before and after the convolution), router, p, g, u, act, act_p, mlp_total, mlp_out, logits.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402
from models.inkling2_mini.ref.engine import Engine                     # noqa: E402
from models.inkling2_mini.ref.model import Model, Weights, rms         # noqa: E402

EDGES = (0, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
NOHIST = {"bias", "score", "l"}
E0 = 64                                                                 # bin of 2^0


class Stats:
    """a trace that keeps no tensors"""
    def __init__(self, w, apps):
        self.w, self.apps, self.m, self.s, self.ctx, self.r = w, apps, None, {}, {}, {}
        self.eng = Engine(w)

    def add(self, name, a, x):
        x = x.detach().float(); lo, hi = float(x.amin()), float(x.amax())
        s = self.s.setdefault((name, a), dict(lo=lo, hi=hi, sq=0., n=0, hist=np.zeros(128, np.int64)))
        s["lo"], s["hi"] = min(s["lo"], lo), max(s["hi"], hi)
        c = self.ctx.setdefault((name, self.b), [lo, hi, a, a])
        if lo < c[0]: c[0], c[2] = lo, a
        if hi > c[1]: c[1], c[3] = hi, a
        if name not in NOHIST:
            if x.numel() > 300_000: x = x.reshape(-1)[::13]             # (a sample is enough for what is not an extreme)
            s["sq"] += float(x.double().square().sum()); s["n"] += x.numel()
            e = torch.frexp(x)[1][x != 0] - 1 + E0                      # 2^(e - E0) <= |x|
            s["hist"] += np.bincount(e.clamp(0, 127).numpy().reshape(-1), minlength=128)

    def log(self, name, a, x):
        if name in ("p_attn", "p_mlp", "p_out", "ids"): return
        x = x() if callable(x) else x
        if name == "h": self.a = a
        if name == "h" and a == 0: self.b = sum(self.m.t >= e for e in EDGES) - 1                                # (chunks do not cross the edges)
        if name == "gate_up": self.add("g", a, x[:, 0::2]); self.add("u", a, x[:, 1::2]); return
        if name in ("k_conv", "q_raw", "rel_raw"): self.add("len_" + name[0], a, x.norm(dim=-1))
        if name == "v_conv": self.add("fv", a, 1 / x.square().mean(-1).sqrt())
        if name == "bias": x = x.amin().reshape(1) if -x.amin() > x.amax() else x.amax().reshape(1)
        if name == "router": self.routing(a, x)
        if name == "h_mid": self.add("w_h", a, self.w(f"layers.{self.apps[a][0]}.mlp_norm.weight") * x)
        self.add(name, a, x)

    def routing(self, a, z):
        """how the choice depends on the last bits: the wafer's scores (polynomial, then without the low 7 bits) against exact ones (f64)"""
        bias = self.w(f"layers.{self.apps[a][0]}.mlp.gate.bias")
        s64 = torch.sigmoid(z.double()) + bias.double(); top = s64.topk(9, -1)
        exact = top.indices[:, :8].sort(-1).values
        gap = (top.values[:, 7] - top.values[:, 8])
        r = self.r.setdefault(a, dict(n=0, gap=np.zeros(40, np.int64), f32=0, key=0, poly=0, wafer=0, key1=0, wafer1=0, s_top=0., s_top_min=9., many=0, z8=[9e9, -9e9], ninth=[9e9, -9e9]))
        same = lambda i: int((i.sort(-1).values != exact).any(-1).sum())
        s32 = torch.sigmoid(z) + bias
        cut = lambda s: (((s.view(torch.int32) & -128) | (127 - torch.arange(128, dtype=torch.int32))).view(torch.float32)).topk(8, -1).indices
        ids, sw = self.eng.choose(z, bias)
        # the same key made from -(1 - s - bias) = -(1 / (1 + e^z) - bias): finer where scores are near 1
        near = -(self.eng.sigmoid(-z) - bias)
        tag = lambda s: ((s.view(torch.int32) & -128) | torch.arange(128, dtype=torch.int32)).view(torch.float32).topk(8, -1).indices       # (negative numbers: more low bits are smaller)
        r["n"] += len(z); r["f32"] += same(s32.topk(8, -1).indices); r["key"] += same(cut(s32)); r["poly"] += same(sw.topk(8, -1).indices); r["wafer"] += same(ids)
        r["key1"] += same(tag(-(torch.sigmoid(-z) - bias))); r["wafer1"] += same(tag(near))
        r["gap"] += np.bincount((-torch.log2(gap.clamp(min=2. ** -39))).floor().clamp(0, 39).long().numpy(), minlength=40)
        s = torch.sigmoid(z); r["s_top"] = max(r["s_top"], float(s.max())); r["s_top_min"] = min(r["s_top_min"], float(s.amax(-1).min())); r["many"] += int(((s > 1 - 2. ** -10).sum(-1) >= 9).sum())
        z8 = z.gather(1, top.indices[:, 7:8]); r["z8"] = [min(r["z8"][0], float(z8.min())), max(r["z8"][1], float(z8.max()))]
        r["ninth"] = [min(r["ninth"][0], float(top.values[:, 8].min())), max(r["ninth"][1], float(top.values[:, 8].max()))]


def result(st, t):
    q = {}
    for (name, a), s in sorted(st.s.items(), key=lambda v: v[0][1]):
        o = q.setdefault(name, dict(max=[], lo=[], hi=[]))
        o["max"].append(max(-s["lo"], s["hi"])); o["lo"].append(s["lo"]); o["hi"].append(s["hi"])
        if s["n"]:
            c = np.cumsum(s["hist"]) / max(1, s["hist"].sum())
            o.setdefault("rms", []).append(math.sqrt(s["sq"] / s["n"])); o.setdefault("exp", []).append([int(np.searchsorted(c, v)) - E0 for v in (.001, .01, .5)])
            o["hist"] = o.get("hist", 0) + s["hist"]
        if name in ("z", "fg"): o.setdefault("applications", []).append(a)
    for o in q.values():
        if "hist" in o: nz = np.nonzero(o["hist"])[0]; o["hist"] = dict(first=int(nz[0]) - E0, n=o["hist"][nz[0]:nz[-1] + 1].tolist())
    short = lambda v: float(f"{v:.4g}") if isinstance(v, float) else [short(x) for x in v] if isinstance(v, list) else v
    q = {k: {i: short(v) for i, v in o.items()} for k, o in q.items()}
    ctx = {}
    for (name, b), c in sorted(st.ctx.items(), key=lambda v: v[0][1]): ctx.setdefault(name, {})[f"{EDGES[b]}-{EDGES[b + 1]}"] = short(list(c))
    routing = {a: {k: (v.tolist() if isinstance(v, np.ndarray) else short(v)) for k, v in r.items()} for a, r in st.r.items()}
    return dict(tokens=t, quantities=q, context=ctx, routing=routing)


def show(d):
    print(f"{'':10} {'smallest':>10} {'largest':>10}  {'application':>11}   exponents of the 0.1 %, 1 %, 50 % quantile (lowest application)")
    for k, o in d["quantities"].items():
        i = int(np.argmax(o["max"])); e = [min(v[j] for v in o["exp"]) for j in range(3)] if "exp" in o else ""
        print(f"{k:10} {min(o['lo']):10.4g} {max(o['hi']):10.4g}  {i:11}   {e}")
    n = sum(r["n"] for r in d["routing"].values()); s = lambda k: sum(r[k] for r in d["routing"].values())
    print(f"routing, {n} choices: another set with f32 sigmoids {s('f32')}, with the cut key {s('key')}, with the polynomial {s('poly')}, both {s('wafer')}; key of 1 - s: {s('key1')}, with the polynomial {s('wafer1')}; "
          f"largest sigmoid {max(r['s_top'] for r in d['routing'].values()):.6f}, positions with 9 sigmoids above 1 - 2^-10: {s('many')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--texts", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=10); ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--most", type=int, default=1 << 20); ap.add_argument("--work")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    w = Weights(Checkpoint(a.model)); Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in a.texts:
        d = json.loads(Path(f).read_text()); ids = (d["prompt"] + d.get("generated", []))[:a.most]; name = Path(f).stem; out = Path(a.out) / f"ranges_{name}.json"
        st = Stats(w, w.cfg.APPS); m = Model(w, "golden", st); st.m = m; t = time.time()
        mix = m.mix
        def seen(states, h, query):                                     # the finished states as they go along the rows (f16 without a weight in the gates)
            if m.t == 0 or st.a % 6 == 0: st.add("states", st.a, torch.stack([*states, rms(h, 1e-6)]))
            return mix(states, h, query)
        m.mix = seen; hid, sets = [], []
        for i in range(0, len(ids), a.chunk):
            x = m.hidden(ids[i:i + a.chunk]); m.logits(x[-64:])
            if a.work and len(ids) > 2000: hid.append(x); sets.append(m.chosen.to(torch.uint8))
            done = i + len(ids[i:i + a.chunk])
            if done % 2048 == 0 or done == len(ids): out.write_text(json.dumps(result(st, done)) + "\n"); print(name, done, f"{time.time() - t:.0f} s", flush=True)
        show(result(st, len(ids)))
        if hid: g = Path(a.work) / "golden"; g.mkdir(parents=True, exist_ok=True); np.savez(g / f"{name}.npz", hidden=torch.cat(hid).numpy(), ids=torch.cat(sets, 1).numpy(), seconds=time.time() - t)


if __name__ == "__main__": main()
