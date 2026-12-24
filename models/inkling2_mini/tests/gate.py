#!/usr/bin/env python
"""The token gate: are the tokens that the wafer has generated the reference's?

    python models/inkling2_mini/tests/gate.py MODEL_DIR RESULTS.json .. [--chunk 256] [--out gate.json]           on a machine with torch, CPU
    python .../gate.py host:inkling/model RESULTS.json .. --dev mps [--half] [--out gate.json]                    on a GPU, layer by layer over whole texts (ref/far.py), for long ones; the weights may be on another machine

RESULTS: {name: {prompt: ids, generated: ids}} as tests/run_model.py writes them, or one such text, or the chat service's --record file (.jsonl, one request per line). The reference (ref/model.py, golden chain: exact weights, f32) reads every text as it stands; a generated token passes if it is
the reference's first choice for its place, or within 0.5 of it in the logits (after the soft cap). Reported as well: how many are the first choice itself.

--images DIR: the pictures that image tokens in the texts mean, files named by the picture's number (images.Files; for the service's record: RECORD.images). The reference makes their vectors itself, with the exact encoder, whatever the
wafer was given.

Leads: if a text has the wafer's `logits` (per token its own and the runner-up's), the wafer's lead of the token over all others is compared with the reference's. The wafer's logits carry a factor that changes with the position
(it leaves out the last norm's division), so only their ratio counts: lead = (1 - runner-up / own) x the reference's logit of the token, before the soft cap. The verdicts do not depend on it; it shows errors that no token shows.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini import images                                # noqa: E402
from models.inkling2_mini.ref import far, vision                        # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402
from models.inkling2_mini.ref.model import Model, Weights              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("results", nargs="+"); p.add_argument("--chunk", type=int, default=256); p.add_argument("--out", default=""); p.add_argument("--chain", default="golden"); p.add_argument("--only", default="")
p.add_argument("--dev", default="", help="a GPU of torch: ref/far.py"); p.add_argument("--half", action="store_true", help="with --dev: finished states in f16, for the longest texts"); p.add_argument("--limit", type=float, default=3, help="with --dev mps: GB of the GPU's tensors and caches; the process takes more than twice that (13 GB were seen at 6), so 3 for a computer that somebody works on")
p.add_argument("--old8", action="store_true", help="with --dev: full layers see keys and values at distance >= EXT as the wafer's old pool holds them, 8-bit codes (ref/far.py OLD8)")
p.add_argument("--images", default=""); p.add_argument("--stored", action="store_true", help="--images holds the exact vectors, NUMBER.npy (bench_images.py encode): take them"); p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
if a.threads: torch.set_num_threads(a.threads)
texts = {}
for f in a.results:
    if f.endswith(".jsonl"):                                            # the chat service's --record file: one request per line
        texts |= {f"{Path(f).stem}/{i}": json.loads(line) for i, line in enumerate(Path(f).read_text().splitlines()) if line.strip()}
        continue
    d = json.loads(Path(f).read_text())
    texts |= {Path(f).stem: d} if "prompt" in d else {f"{Path(f).stem}/{k}": v for k, v in d.items()}
texts = {k: v for k, v in texts.items() if any(o in k for o in a.only.split(","))}
t0, rep = time.time(), {}


def pictures(ck, dev="cpu"):
    """(id) -> the vector that an image token stands for"""
    if not a.images: return None
    if a.stored: return images.Files(Path(a.images)).vector
    e = vision.Encoder(ck, "golden", dev)

    def encode(data):
        t, (r, c) = images.prepare(images.read(data))
        return e.encode(t, r, c).cpu().numpy()
    return images.Files(Path(a.images), encode, ready=False).vector


def judge(z, at, ids):
    """z: logits for the token behind position `at` and the following ones"""
    want = torch.tensor(ids[at + 1:at + 1 + len(z)])
    top, best = z.max(-1)
    d = top - z.gather(1, want[:, None])[:, 0]
    same = best == want
    raw = torch.atanh((z.double() / w.cfg.LCAP).clamp(-1 + 1e-12, 1 - 1e-12)) * w.cfg.LCAP                       # before the soft cap
    own = raw.gather(1, want[:, None])[:, 0]
    leads.extend(torch.stack([own, own - raw.scatter(1, want[:, None], -torch.inf).max(-1)[0]], 1).tolist())
    bad = [dict(position=at + i, token=int(want[i]), reference=int(best[i]), below=round(float(d[i]), 3)) for i in torch.nonzero(~same & (d > .5))[:, 0].tolist()]
    others.extend(dict(token_no=at + i + 1 - first, reference=int(best[i])) for i in torch.nonzero(~same)[:1, 0].tolist())
    return int(same.sum()), int((~same & (d <= .5)).sum()), bad


def on_cpu(ids, first):
    m = Model(w, a.chain)
    for k in range(0, len(ids) - 1, a.chunk):
        part = ids[k:min(k + a.chunk, len(ids) - 1)]
        x = m.hidden(part)
        s = max(0, first - 1 - k)                                      # the first position whose answer was generated
        if s < len(part): yield judge(m.logits(x[s:]), k + s, ids)


if a.dev:
    if a.dev == "mps": torch.mps.set_per_process_memory_fraction(a.limit * 2 ** 30 / torch.mps.recommended_max_memory())
    far.OLD8 = a.old8
    f = a.model + "/model-00001-of-00001.safetensors"
    w = far.FarWeights(far.FarFile(f), a.dev, ahead=not a.half)
    w.vector = pictures(far.FarFile(f, vision.PREFIX), a.dev)
    x = far.run(w, {k: (v["prompt"] + v["generated"])[:-1] for k, v in texts.items()}, {k: len(v["prompt"]) - 1 for k, v in texts.items()}, a.half)
else: w = Weights(Checkpoint(a.model)); w.vector = pictures(Checkpoint(a.model, prefix=vision.PREFIX))


def compare(own):
    """own: the wafer's [logit, runner-up's] per token; leads: the reference's [logit, lead]"""
    rows = [(k, (1 - y / x) * z, l) for k, ((x, y), (z, l)) in enumerate(zip(own, leads)) if x > 0 and z > 0]           # (index, wafer's lead, reference's)
    d = torch.tensor([abs(q[1] - q[2]) for q in rows], dtype=torch.float64)
    worst = sorted(rows, key=lambda q: -abs(q[1] - q[2]))[:5]
    return dict(compared=len(rows), median=round(float(d.median()), 3), p99=round(float(d.quantile(.99)), 3), over_half=int((d > .5).sum()), worst=[dict(token_no=k, wafer=round(x, 2), reference=round(y, 2)) for k, x, y in worst])


for name, t in texts.items():
    leads, others = [], []
    ids, first = t["prompt"] + t["generated"], len(t["prompt"])
    parts = [judge(far.logits(w, x[name]), first - 1, ids)] if a.dev else list(on_cpu(ids, first))
    same, close, bad, n = sum(q[0] for q in parts), sum(q[1] for q in parts), sum((q[2] for q in parts), []), len(ids) - first
    rep[name] = dict(prompt=first, tokens=n, first_choice=same, within_half=close, failed=len(bad), failures=bad[:20], first_other=others[0] if others else None)          # first_other: up to there the answer is the reference's own (tests/answer.py --gated)
    if t.get("logits"): rep[name].update(leads=compare(t["logits"]), reference=leads); print(f"    leads: {rep[name]['leads']}", flush=True)
    print(f"{name}: prompt {first}, {n} tokens: {same} first choices, {close} within 0.5, {len(bad)} failed {bad[:3]}  ({time.time() - t0:.0f} s)", flush=True)
n = {k: sum(r[k] for r in rep.values()) for k in ("tokens", "first_choice", "within_half", "failed")}
print(json.dumps(n))
if a.out: Path(a.out).write_text(json.dumps(dict(all=n, texts=rep), indent=1) + "\n")
