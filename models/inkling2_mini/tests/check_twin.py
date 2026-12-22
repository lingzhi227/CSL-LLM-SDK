"""Does the region's twin (ref/region_engine.py, production size, real weights) compute the model? Expert blocks of some layers, ungated and gated, against ref/model.py on real states.

    python -m models.inkling2_mini.tests.check_twin MODEL_DIR TRANSCRIPT.json [--layers 0,7,21] [--tokens 12]           (host; about 4 GB)
"""
import argparse
import json

import numpy as np
import torch

from models.inkling2_mini.host.arith import F32
from ..config import MINI as M
from ..gen import real
from ..gen.region import RegionPlan
from ..ref import region_engine as ref
from ..ref.checkpoint import Checkpoint
from ..ref.model import Model, Trace, Weights, rms

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("transcript"); p.add_argument("--layers", default="0,7,21"); p.add_argument("--tokens", type=int, default=12)
a = p.parse_args()
layers = [int(v) for v in a.layers.split(",")]
ck = Checkpoint(a.model)
t = json.loads(open(a.transcript).read())
ids = (t["prompt"] + t["generated"])[:a.tokens]


class Keep(Model):
    """keeps what an expert block starts from and what it gives, for every application"""
    def layer(self, i, l, h, states, messages):
        self.msg = messages
        self.before[i] = [s.clone() for s in states]
        r = super().layer(i, l, h, states, messages)
        self.after[i] = (r, [s.clone() for s in states])
        return r

    def message_source(self, blocks):
        self.blocks = [b.clone() for b in blocks]
        f = super().message_source(blocks)
        f.blocks = self.blocks
        return f

    def mix(self, states, h, query):
        self.last_mix = ([s.clone() for s in states], h.clone())
        return super().mix(states, h, query)

    def experts(self, x, l, i):
        self.seen[i] = (*self.last_mix, None if self.msg is None else self.msg.blocks)
        return super().experts(x, l, i)


m = Keep(Weights(ck), "golden", Trace(("ids", "mlp_out")))
m.before, m.after, m.seen = {}, {}, {}
m.hidden(ids)
for l in layers:
    L, sc = real.experts(ck, l), real.scales(l)
    for i, (k, ps) in enumerate(M.APPS):
        if k != l: continue
        plan = RegionPlan(288, 144, "m", gates=M.looped(l), model="CS3", fmt=L.fmt, kf=1 / (sc.fg))
        states, h, blocks = m.seen[i]
        hist, worst = {}, 0.0
        for pos in range(len(ids)):
            S = np.zeros((6, M.D), F32)
            for j, s in enumerate(states): S[j] = s[pos].numpy()
            if blocks: S[3], S[4] = (b[pos].numpy() for b in blocks)
            S[5] = h[pos].numpy()
            G = np.zeros((6, 8), F32); G[:, :6] = S @ S.T
            e, _, _, r = ref.visit(plan, [L], [sc], [real.control(l)[1] & 7], S, pos | ps << 20, G, hist, None)
            want = m.after[i][0][pos].numpy()
            same = set(r[0]["ids"].tolist()) == set(m.tr.got["ids", i][0][pos].tolist())
            d = np.linalg.norm(e[5].reshape(-1) - want) / np.linalg.norm(m.tr.got["mlp_out", i][0][pos].numpy())
            worst = max(worst, d if same else 0)
            if not same or pos == len(ids) - 1:
                print(f"layer {l} pass {ps} position {pos}: {'the same 8 experts' if same else 'another expert: ' + str(sorted(r[0]['ids'].tolist())) + ' ' + str(sorted(m.tr.got['ids', i][0][pos].tolist()))}, error / block's output {d:.1e} (largest so far {worst:.1e}); largest activation {np.abs(r[0]['act']).max():.3g}, total {np.abs(r[0]['total']).max():.3g}", flush=True)
