#!/usr/bin/env python3
"""How large the numbers are that a region turns into f16, layer by layer, on texts with the chat's control tokens; from
it the powers of two of the mixes' streams (gen/pack.py: prepare's `shift`).

    OMP_NUM_THREADS=10 nice python models/qwen4/tools/region_ranges.py --model M --texts texts.json --out
      models/qwen4/gen/ranges.json [--tokens 4000]
(texts.json: tools/range_texts.py)

A mix sends h (1 + w) 2^shift as f16 and multiplies it with weights below 1 in f16. Its largest number has to stay
below 65,504, or the whole reply is lost (NaN); its small ones lose digits below 2^-14. The largest number cannot be
known from texts: behind several <|endoftext|> the model itself makes streams a hundred times larger than any chat
does. The smallest streams can: they are those of ordinary tokens. So shift is the lowest power of two that keeps the
smallest rms of a stream at 2^SMALL or more (an f16's error is then at most 2^-17 of that rms; csl/router.csl counts
the streams below it), and all the rest is room above. ROOM is the least there has to be over the largest number seen.
A cell multiplies silu(gate), the up sum, p and its tile's scale in f16, one after the other. `up`: the up sums come
times 2^-up, so that silu(gate) up has ROOM as well (0 in most layers); gen/pack.prepare chooses the tile scales' power
of two from `act`, ROOM times the largest activation silu(gate) up p seen here, and takes both powers back behind.
ranges.json: per layer [mix A, mix B] largest |h (1 + w)|, the smallest rms of a stream in a position, the largest
|x|, |argument of the up gates|, |silu of the down sums|; `shift`; where the largest came from;
`moe`: largest |gate or up sum|, |silu(gate) up|, |silu(gate) up p|; `gdn`: largest |output of the convolution| (GDN
layers). The last layer has a third mix, the final mixer; `draft`: the drafting layer (its two mixes and its final
mixer, on the streams behind the last layer and the next tokens).
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.model import C, D, HC, Model, Weights, rms          # noqa: E402

SMALL = -8
ROOM = 16
TOP = 65504                                                             # the largest f16


def shift(big, small):
    k = math.ceil(SMALL - math.log2(small))
    assert big * ROOM * 2.0 ** k < TOP, f"no shift for streams from {small} to {big}"
    return k


def of_experts(moe):
    """a record's fields for gen/pack.prepare from the largest |gate or up sum|, |silu(gate) up|, |silu(gate) up p|"""
    return dict(act=ROOM * moe[2], up=max(0, math.ceil(math.log2(ROOM * moe[1] / TOP))), moe=moe)


class Watch(Model):
    """the exact model; every mix of a layer leaves its ranges in self.seen[prefix]"""
    def __init__(self, w):
        super().__init__(w)
        self.seen, self.conv, self.act = {}, 0.0, None

    def mix(self, p, h, inject=True):
        k = 1 + self.w(p + "hc_norm.weight").view(HC, D)
        big = (h * k).abs().amax((1, 2))
        small = h.pow(2).mean(-1).sqrt().amin(1)
        n = rms(h, self.w(p + "hc_norm.weight").view(HC, D))
        u = F.silu(F.linear(n.flatten(1), self.w(p + "input_mix_weight_down.weight")) / HC)
        a = F.linear(u, self.w(p + "input_mix_weight_up.weight"))
        r = super().mix(p, h, inject)
        x = r[0] if inject else r
        self.seen.setdefault(p, []).append(torch.stack([big, small, x.abs().amax(1), a.abs().amax(1), u.abs().amax(1)],
            1))
        return r

    def gdn(self, p, x, st):
        q = F.linear(x, self.w(p + "in_proj_qkv.weight"))
        past = st.get("conv", torch.zeros(C.gdn_conv - 1, q.shape[1]))
        f = torch.cat([past, q])
        c = self.w(p + "conv1d.weight").view(-1, C.gdn_conv)
        self.conv = max(self.conv, float(sum(f[i:i + len(x)] * c[:, i] for i in range(C.gdn_conv)).abs().max()))
        return super().gdn(p, x, st)

    def moe(self, l, p, x):
        w = self.w
        pr, ids = torch.softmax(F.linear(x, w(p + "gate.weight")), -1).topk(C.top_k, -1)
        pr = pr / pr.sum(-1, keepdim=True)
        top = torch.zeros(3)
        def look(g, u, x, p):
            g, u = F.linear(x, g), F.linear(x, u)
            a = (F.silu(g) * u).abs().amax(1)
            top.copy_(torch.maximum(top, torch.stack([torch.maximum(g.abs().max(), u.abs().max()), a.max(),
                (a * p).max()])))
        look(w(p + "shared_expert.gate_proj.weight"), w(p + "shared_expert.up_proj.weight"), x,
            torch.sigmoid(F.linear(x, w(p + "shared_expert_gate.weight")))[:, 0])
        for e in ids.unique().tolist():
            t, r = torch.where(ids == e)
            g, u, _ = w.expert(l, e)
            look(g, u, x[t], pr[t, r])
        self.act = top.tolist()
        return super().moe(l, p, x)


def put(m, rec, prefixes, T):
    """the ranges m.seen has for these mixes into rec; T: the texts' tokens in the order of the rows"""
    flat = [(n, k, t) for n, ids in T.items() for k, t in enumerate(ids)]
    for p in prefixes:
        v = torch.cat(m.seen[p])
        i = int(v[:, 0].argmax())
        rec["mix"].append([float(v[:, 0].max()), float(v[:, 1].min()), *(float(x) for x in v[:, 2:].amax(0))])
        rec["shift"].append(shift(float(v[:, 0].max()), float(v[:, 1].min())))
        rec.setdefault("where", []).append(flat[i])


def text(o):
    """one line per layer, three digits"""
    d3 = lambda x: float(f"{x:.3g}")
    short = lambda r: dict(r, mix=[[d3(x) for x in m] for m in r["mix"]], moe=[d3(x) for x in r["moe"]],
        act=d3(r["act"]), gdn=d3(r["gdn"]))
    d = {k: v for k, v in o.items() if k != "draft"}
    tail = f',\n"draft": {json.dumps(short(o["draft"]))}' if "draft" in o else ""
    return json.dumps(dict(d, layers=[]))[:-2] + "\n" + ",\n".join(json.dumps(short(r))
        for r in o["layers"]) + "\n]" + tail + "}\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=4000)
    p.add_argument("--layers", type=int, default=C.layers)
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    t0 = time.time()
    T = {n: v["ids"][:a.tokens] for n, v in json.loads(Path(a.texts).read_text()).items()}
    m = Watch(Weights(a.model))
    st = {n: m.new_state() for n in T}
    h = {n: m.embed(i) for n, i in T.items()}
    for n, i in T.items(): st[n]["ids"] = list(i)
    out = dict(texts=list(T), tokens=a.tokens, fields=["largest |h (1 + w)|", "smallest rms of a stream", "largest |x|",
        "largest |argument of the up gates|", "largest |silu of the down sums|"], layers=[])
    for l in range(a.layers):
        m.seen, m.conv = {}, 0.0
        h = {n: m.first(l, h[n], st[n]["layers"][l], T[n], st[n], 0) for n in T}
        names = list(T)
        cut = [len(h[n]) for n in names]
        y = m.second(l, torch.cat([h[n] for n in names]))
        h = dict(zip(names, y.split(cut)))
        rec = dict(layer=l, kind="sparse" if C.sparse(l) else "gdn", mix=[], shift=[], **of_experts(m.act), gdn=m.conv)
        if l == C.layers - 1: m.mix("hyper_connection_mixer.", torch.cat([h[n] for n in names]), inject=False)
        put(m, rec, [f"layers.{l}.{q}" for q in ("attn_hyper_connection.", "mlp_hyper_connection.")]
            + (["hyper_connection_mixer."] if l == C.layers - 1 else []), {n: T[n] for n in names})
        out["layers"].append(rec)
        Path(a.out).write_text(text(out))
        print(f"{time.time() - t0:6.0f} s  {json.dumps(rec)}", flush=True)
    if a.layers == C.layers:  # the drafting layer: position k of a text with the token k + 1 (the last one has none)
        m.seen, ys, acts = {}, [], []
        Td = {n: T[n][:-1] for n in names}
        for n in names:
            ys.append(m.draft(h[n][:-1], T[n][1:], {})[0])
            acts.append(m.act)
        top = [max(x[i] for x in acts) for i in range(3)]
        rec = dict(layer=-1, kind="draft", mix=[], shift=[], **of_experts(top), gdn=0.0)
        m.mix("mtp.hyper_connection_mixer.", torch.cat(ys), inject=False)
        put(m, rec, [f"mtp.layers.0.{q}" for q in ("attn_hyper_connection.", "mlp_hyper_connection.")]
            + ["mtp.hyper_connection_mixer."], Td)
        out["draft"] = rec
        Path(a.out).write_text(text(out))
        print(f"{time.time() - t0:6.0f} s  {json.dumps(rec)}", flush=True)
