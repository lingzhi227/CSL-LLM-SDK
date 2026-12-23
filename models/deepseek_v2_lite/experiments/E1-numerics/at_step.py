"""The CPU reference (ref/model.py) with the int8cb weights at chosen steps of a service record: does the wafer's planned rounding
(numerics="engine") choose the wafer's token where the exact formulas on the same weights (numerics="golden") do not?

    python at_step.py MODEL record.jsonl 7:6 8:298        (service number : step; evidence/gate.json, own_weights_note)
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref.model import Model, Weights   # noqa: E402

torch.set_num_threads(8)
model, rec = sys.argv[1], [json.loads(x) for x in open(sys.argv[2])]
want = [tuple(map(int, a.split(":"))) for a in sys.argv[3:]]
t0 = time.time()
W = Weights(model, quant="int8cb")
print(f"weights {time.time() - t0:.0f} s", flush=True)
for num in ("golden", "engine"):
    for n, step in want:
        r = rec[n - 1]
        P, gen = len(r["prompt"]), r["generated"]
        m = Model(W, numerics=num)
        t0 = time.time()
        logits = m.forward(r["prompt"] + gen[:step])
        l = logits[P - 1 + step]
        v, i = l.topk(4)
        wafer = gen[step]
        print(f"{num:7} service {n} step {step} (context {P + step}): wafer {wafer} at {float(v[0] - l[wafer]):.4f} below the first; "
              f"top {[(int(a), round(float(b), 4)) for a, b in zip(i, v)]}  {time.time() - t0:.0f} s", flush=True)
