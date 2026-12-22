#!/usr/bin/env python
"""The whole model's layers on the CS-3 without the vocabulary: the host feeds the embeddings of a text that the reference model has written, takes the last mixing's u and makes the logits.
How many of the text's tokens would the wafer have chosen? (framework/tools/alcf_job.py adds --mode hw --artifact)

    ... --test "models/inkling2_mini/tests/run_layers.py --dir hw/inkling2_mini-layers --packed PACKED --model MODEL --texts DIR --wave 6"

--texts: files {prompt: [ids], generated: [ids]} of experiments/E1-numerics/make_transcripts.py; --limit: positions per text.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                       # noqa: E402
from models.inkling2_mini.config import MINI as M                             # noqa: E402
from models.inkling2_mini.gen.wafer import plan_from_json                     # noqa: E402
from models.inkling2_mini.host.wafer import WaferOnDevice                     # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--packed", required=True); p.add_argument("--model", required=True); p.add_argument("--texts", required=True); p.add_argument("--wave", type=int, default=6)
p.add_argument("--limit", type=int, default=1000); p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--only", default="")
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
ck = Checkpoint(a.model)
rms = lambda x: x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
texts = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.texts).glob("*.json")) if a.only in f.stem}
log("reading the vocabulary")
f32 = lambda x: (np.asarray(x).astype(np.uint32) << 16).view(np.float32)
embed, en, nw, head = ck.raw("embed.weight"), ck.f32("embed_norm.weight"), ck.f32("norm.weight"), f32(ck.raw("unembed.weight")[:M.TOKENS])
dev = Device(a.artifact, a.mode)
wf, res = WaferOnDevice(dev, w), {}
try:
    wf.load(a.packed, ck)
    wf.start()
    log("loaded")
    for name, t in texts.items():
        ids = (t["prompt"] + t["generated"])[:a.limit]
        first, hit, close, bad, n, waves = len(t["prompt"]), 0, 0, [], 0, []
        for k in range(0, len(ids) - 1, a.wave):
            part = ids[k:min(k + a.wave, len(ids) - 1)]
            got = wf.wave(en * rms(f32(embed[part])), k)                       # (a text begins at position 0 again: nothing is left of the one before)
            if got is None: sys.exit("STALL")
            waves.append(wf.cycles)
            z = (nw * rms(got[:, 5])) @ head.T
            for i in range(len(part)):
                if k + i + 1 < first: continue
                want, best = ids[k + i + 1], int(z[i].argmax())
                n += 1; hit += best == want
                d = float(30 * np.tanh(z[i, best] / 30) - 30 * np.tanh(z[i, want] / 30))
                close += best != want and d <= .5
                if best != want: bad.append((k + i, want, best, round(d, 3)))
        res[name] = dict(tokens=n, same=hit, within_half=close, others=bad, cycles_first_position=int(np.median(waves)))
        log(f"{name}: {hit} of {n} tokens the same, {close} more within 0.5; others {[b for b in bad if b[3] > .5]}; cycles source to sink {int(np.median(waves))}")
finally: dev.stop()
(Path(a.dir) / "result-layers.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: {q: v for q, v in r.items() if q != "others"} for k, r in res.items()}))
