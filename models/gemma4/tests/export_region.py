#!/usr/bin/env python3
"""What a full-size region is tested with on the CS-3: its packed weights, and for the first positions of a real text the hidden vectors that go in, the twin's results and the exact model's.

    python models/gemma4/tests/export_region.py --plan hw/gemma4-region/plan.json --model M --q4 Q --transcript T.json --passes 24 --out DIR          (torch; region 0 = layers 0 and 1)

DIR/data.npz (gen/pack.region_data), DIR/expect.npz: h_in, h_out (bit for bit what the wafer must give), h_exact, and of the last feed-forward block ids, r, total.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen import pack                                     # noqa: E402
from models.gemma4.gen.region import plan_from_json                    # noqa: E402
from models.gemma4.ref import region_engine as ref                     # noqa: E402
from models.gemma4.ref.model import Model, Trace, Weights              # noqa: E402
from models.gemma4.tests.make_inputs import load_blocks                # noqa: E402

p = argparse.ArgumentParser()
for k in ("plan", "model", "q4", "transcript", "out"): p.add_argument("--" + k, required=True)
p.add_argument("--passes", type=int, default=24); p.add_argument("--layer0", type=int, default=0)
a = p.parse_args()
plan = plan_from_json(json.loads(Path(a.plan).read_text()))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
w = Weights(a.model, a.q4, layers=range(a.layer0, a.layer0 + plan.LM))
t0 = time.time()
blocks = load_blocks(w.ck, w.q4, plan.blocks, a.layer0, plan.W, plan.H)
print(f"blocks read, {time.time() - t0:.0f} s", flush=True)
np.savez(out / "data.npz", **pack.region_data(plan, blocks))
print(f"data.npz {(out / 'data.npz').stat().st_size / 2**30:.2f} GiB, {time.time() - t0:.0f} s", flush=True)
d = json.loads(Path(a.transcript).read_text()); ids = (d["prompt"] + d["generated"])[:a.passes]
assert a.layer0 == 0, "a later region needs the hidden vectors of the layers before it"
h_in = w.q4.weight("embed_tokens.weight", "engine_b")[ids] if False else np.concatenate([w.q4.weight("embed_tokens.weight", "engine_b", t, t + 1) for t in ids]) * np.float32(53.0)
exact = Model(w, "golden"); tr = Trace(keep_hidden=True); exact.forward(ids, tr, want_logits=False)
eng = Model(w, "engine"); te = Trace(keep_hidden=True); eng.forward(ids, te, want_logits=False)
caches = ref.empty_caches(blocks, a.passes)
res = dict(tokens=np.array(ids), h_in=h_in, h_out=[], ids=[], r=[], total=[])
for t in range(a.passes):
    h, recs = ref.run_region(plan, blocks, h_in[t].copy(), t, caches)
    g, e = tr.hidden[-1][t].numpy(), te.hidden[-1][t].numpy()
    rel = lambda v: float(np.linalg.norm(v - g) / np.linalg.norm(g))
    print(f"position {t}: twin {rel(h):.2e} from the exact model, torch's engine chain {rel(e):.2e}   ({time.time() - t0:.0f} s)", flush=True)
    res["h_out"].append(h); res["ids"].append(recs[-1]["ids"]); res["r"].append(recs[-1]["r"]); res["total"].append(recs[-1]["total"])
np.savez(out / "expect.npz", h_exact=tr.hidden[-1].numpy(), **{k: np.asarray(v) for k, v in res.items()})
