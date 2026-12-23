#!/usr/bin/env python3
"""The emulator (ref/region_engine.py, the wafer's arithmetic at full size) against the exact f32 model (ref/model.py, golden) on the first layers of a
real text: attention blocks against the checkpoint's weights, MLP blocks against the same 8-bit weights. Needs torch; 3 layers take about 4 GB and a
few minutes. The inputs of every block are golden's, so errors do not add up.

    python models/deepseek_v2_lite/tests/check_engine.py --model MODEL --layers 3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.gen import pack                          # noqa: E402
from models.deepseek_v2_lite.gen.region import RegionPlan              # noqa: E402
from models.deepseek_v2_lite.ref import region_engine as ref           # noqa: E402
from models.deepseek_v2_lite.ref.checkpoint import Checkpoint          # noqa: E402
from models.deepseek_v2_lite.ref.model import Model, Trace, Weights    # noqa: E402

# "Write a Python function that returns the n-th Fibonacci number." as a user turn (any ids of real text do)
TOKENS = [100000, 5726, 25, 18108, 245, 13934, 1157, 344, 7578, 254, 313, 12, 392, 70061, 19080, 1604, 13, 185, 185, 77398, 25]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--layers", type=int, default=3)
p.add_argument("--positions", type=int, default=6, help="MLP blocks: the first and the last positions of the text")
p.add_argument("--what", default="am", help="block kinds")
p.add_argument("--threads", type=int, default=3)
a = p.parse_args()
torch.set_num_threads(a.threads)
root = Path(a.model).expanduser()
T = len(TOKENS)
rel = lambda u, v: float(np.linalg.norm(u - v) / np.linalg.norm(v))
w = Weights(root, layers=range(a.layers))
m, tr = Model(w, "golden"), Trace()
before, between, moe32 = [], [], []
with torch.inference_mode():
    h = w.embed[torch.tensor(TOKENS)].float()
    for l in range(a.layers):
        before.append(h)
        between.append(m.attention(l, h, tr))
        h = m.moe(l, between[-1], tr)
        moe32.append(h - between[-1])
del w, m
ck = Checkpoint(root)
worst = {}
pad = lambda v: np.pad(v.numpy(), (0, 2))
if "a" in a.what:
    plan = RegionPlan(352, 410, "a", "CS3", R=4, segs=((0, 4, 0, 377, 2),), margin=12)
    for l in range(a.layers):
        L = pack.load_attn(ck, l)
        cache = [ref.Cache(plan, T)]
        for t in range(T):
            new, rec = ref.attn_block(plan, L, pad(before[l][t]), ref.bands(plan, [L], cache, t)[0])
            d, g = (rec["total"] * L.cb).reshape(-1)[:2048], (between[l][t] - before[l][t]).numpy()
            e = dict(kind="a", layer=l, position=t, to_golden=round(rel(d, g), 6), largest_packet=float(np.abs(rec["packet"]).max()))
            worst["attention_to_golden"] = max(worst.get("attention_to_golden", 0), e["to_golden"])
            print(json.dumps(e), flush=True)
if "m" in a.what:
    w = Weights(root, layers=range(a.layers), quant="int8cb")
    m = Model(w, "golden")
    with torch.inference_mode():
        moe8 = []
        for l in range(a.layers):
            t8 = Trace()
            moe8.append((m.moe(l, between[l], t8) - between[l], t8))
    del w, m
    plan = RegionPlan(352, 410, "m", "CS3")
    for l in range(a.layers):
        L = pack.load_moe(ck, l)
        for t in sorted({0, 1, 2, *range(T - a.positions + 3, T)}):
            new, rec = ref.moe_block(plan, L, pad(between[l][t]))
            d = (rec["total"] * L.cb).reshape(-1)[:2048]
            g8, g = moe8[l][0][t].numpy(), moe32[l][t].numpy()
            e = dict(kind="m", layer=l, position=t, to_golden_int8cb=round(rel(d, g8), 6), int8cb_to_golden=round(rel(g8, g), 6), to_golden=round(rel(d, g), 6),
                     largest_packet=float(np.abs(rec["packet"]).max()), largest_act=moe8[l][1].stats["act_absmax"][0])
            if l:
                e["ids_equal"] = [int(v) for v in rec["ids"]] == moe8[l][1].experts[0][t].tolist()
                z = moe8[l][1].router[0][t]
                e["p_error"] = float(np.abs(rec["p"] / torch.softmax(z, -1)[torch.tensor(rec["ids"])].numpy() - 1).max())
                worst["ids_differ"] = worst.get("ids_differ", 0) + (not e["ids_equal"])
            worst["mlp_to_golden_int8cb"] = max(worst.get("mlp_to_golden_int8cb", 0), e["to_golden_int8cb"])
            worst["int8cb_to_golden"] = max(worst.get("int8cb_to_golden", 0), e["int8cb_to_golden"])
            print(json.dumps(e), flush=True)
print(json.dumps(dict(layers=a.layers, worst=worst)))
