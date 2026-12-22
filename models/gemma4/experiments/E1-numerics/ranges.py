"""Value ranges along the exact chain, on real text: what fits in f16, and by how much.

    python ranges.py --model M --q4 Q --transcripts DIR --out results/ranges.json
"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.ref import model as M                 # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "q4", "transcripts", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--threads", type=int, default=10); ap.add_argument("--most", type=int, default=600)
a = ap.parse_args()
torch.set_num_threads(a.threads)
w = M.Weights(a.model, a.q4)
res = {}
for f in sorted(Path(a.transcripts).glob("*.json")):
    d = json.loads(f.read_text()); ids = (d["prompt"] + d["generated"])[:a.most]
    m = M.Model(w, "golden"); tr = M.Trace(ranges=True)
    # ranges of the engine's fabric inputs: h * w, not multiplied by the norm factor
    rec = {}
    def note(key, l, t): rec.setdefault(key, [[] for _ in range(30)])[l].append((float(t.abs().max()), float((t * t).mean(-1).sqrt().min()), float((t * t).mean(-1).sqrt().max())))
    att, ff = m.attention, m.feed_forward
    def attention(l, h, tr, _a=att):
        note("x_attn", l, h * w.small(f"layers.{l}.input_layernorm.weight")); note("h_in", l, h); return _a(l, h, tr)
    def feed_forward(l, h, tr, force=None, _f=ff):
        p = f"layers.{l}."
        note("h_mid", l, h); note("x_dense", l, h * w.small(p + "pre_feedforward_layernorm.weight")); note("x_moe", l, h * w.small(p + "pre_feedforward_layernorm_2.weight")); return _f(l, h, tr, force)
    m.attention, m.feed_forward = attention, feed_forward
    h = m.forward(ids, tr, want_logits=False)
    note("x_head", 29, h * w.small("norm.weight"))
    res[f.stem] = dict(tokens=len(ids), stats=tr.stats, x={k: [v[0] if v else None for v in r] for k, r in rec.items()})
    print(f.stem, len(ids), flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print("\nlargest |value| over all texts and layers, and the spread of the rms over positions (largest / smallest)")
for k in next(iter(res.values()))["x"]:
    mx = max(v[0] for r in res.values() for v in r["x"][k] if v); lo = min(v[1] for r in res.values() for v in r["x"][k] if v); hi = max(v[2] for r in res.values() for v in r["x"][k] if v)
    print(f"  {k:9} |max| {mx:10.4g}   rms {lo:9.4g} .. {hi:9.4g}")
for k in next(iter(res.values()))["stats"]:
    v = [x for r in res.values() for x in r["stats"][k]]
    print(f"  {k:18} {min(v):10.4g} .. {max(v):10.4g}")
