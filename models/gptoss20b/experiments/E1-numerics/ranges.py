"""Range of h * scale (the A-phase input before the norm factor) per norm, golden chain, over the transcripts.

    python ranges.py --model ~/gptoss20b/model --transcripts ~/gptoss20b/e1/transcripts --out ranges.json

Per layer and norm (0 attention, 1 MoE) and for the final norm: largest |h s|, rms of h s per position (min, median, max
over positions), positions that exceed the f16 maximum, and which positions / channels hold the largest values.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ref.model import Model, Weights   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--transcripts", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(14)
w = Weights(a.model, verbose=False)
acc = {}


class Probe(Model):
    def _norm(self, h, scale):
        key = next((f"{l:02}.{n}" for l, L in self.w.layers.items() for n, s in ((0, L.norm1), (1, L.norm2)) if s is scale),
                   "final")
        x = (h * scale).abs()
        rms = (x * x).mean(-1).sqrt()
        m, at = x.max(-1)
        acc.setdefault(key, []).append((m, at, rms, self._factor(h)[:, 0], (x > 65504).sum(-1)))
        return super()._norm(h, scale)


for f in sorted(Path(a.transcripts).glob("*.json")):
    t = json.loads(f.read_text())
    Probe(w, "golden").forward(t["prompt"] + t["generated"][:-1])
    print(f.stem, flush=True)
out = {}
for k, v in sorted(acc.items()):
    m, at, rms, r, over = (torch.cat([x[i] for x in v]) for i in range(5))
    first = torch.cat([torch.arange(len(x[0])) for x in v])
    top = m.topk(3).indices
    rest = m[first > 0]                                           # without the first token of each text
    out[k] = dict(max=float(m.max()), max_without_first_token=float(rest.max()), p999=float(rest.quantile(.999)),
                  positions_over_f16=int((over > 0).sum()), positions=len(m),
                  rms_min=float(rms.min()), rms_median=float(rms.median()), rms_max=float(rms.max()),
                  factor_min=float(r.min()), factor_max=float(r.max()),
                  top_positions=[int(first[i]) for i in top], top_channels=[int(at[i]) for i in top])
    o = out[k]
    print(k, f"max {o['max']:.0f} (pos>0: {o['max_without_first_token']:.0f}, p99.9 {o['p999']:.0f}) over f16: {o['positions_over_f16']}"
          f"/{o['positions']}; rms {o['rms_min']:.1f} / {o['rms_median']:.1f} / {o['rms_max']:.1f}; factor {o['factor_min']:.2e} .. "
          f"{o['factor_max']:.2e}; top pos {o['top_positions']} ch {o['top_channels']}", flush=True)
Path(a.out).write_text(json.dumps(out, indent=1))
