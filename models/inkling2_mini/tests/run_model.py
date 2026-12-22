#!/usr/bin/env python
"""The whole model on the CS-3 (gen/wafer.py --strip): prompts in, greedy tokens out; speeds. tests/gate.py then judges the tokens.  (framework/tools/alcf_job.py adds --mode hw --artifact)

    ... --test "models/inkling2_mini/tests/run_model.py --dir hw/inkling2_mini --packed PACKED --model MODEL --texts DIR --new 256 --guesses 0,7 --out tokens.json"

--texts: {prompt: ids, generated: ids} files (experiments/E1-numerics/make_transcripts.py); their prompts are used, and --lengths N,.. of --long FILE.json's text as prompts of these many tokens. --new: tokens per answer.
--guesses: each prompt is answered once per number (0: plain). A plain answer and one with guesses must be the same.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                       # noqa: E402
from models.inkling2_mini.gen.wafer import plan_from_json                     # noqa: E402
from models.inkling2_mini.host import engine                                  # noqa: E402
from models.inkling2_mini.host.wafer import WaferOnDevice                     # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--packed", required=True); p.add_argument("--model", required=True); p.add_argument("--texts", default=""); p.add_argument("--long", default=""); p.add_argument("--lengths", default="")
p.add_argument("--new", type=int, default=256); p.add_argument("--guesses", default="0,7"); p.add_argument("--wave", type=int, default=6); p.add_argument("--only", default=""); p.add_argument("--out", default="tokens.json")
p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--limit", type=float, default=600)
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
ck = Checkpoint(a.model)
prompts = {f.stem: json.loads(f.read_text())["prompt"] for f in sorted(Path(a.texts).glob("*.json")) if a.only in f.stem} if a.texts else {}
if a.long:
    d = json.loads(Path(a.long).read_text())
    ids = d["prompt"] + d.get("generated", [])
    prompts |= {f"long{n}": ids[:n] for n in (int(v) for v in a.lengths.split(","))}
eos = json.loads((Path(a.model) / "generation_config.json").read_text())["eos_token_id"]
stops = tuple(eos) if isinstance(eos, list) else (eos,)
dev, out, rows = Device(a.artifact, a.mode), {}, []
try:
    wf, s = WaferOnDevice(dev, w), engine.Strip(dev, w.vocab)
    wf.load(a.packed, ck)
    engine.Tables(ck).load_to(s)
    wf.start()
    log("loaded")
    for name, ids in prompts.items():
        for g in (int(v) for v in a.guesses.split(",")):
            e = engine.Engine(s, 1 << 18, wave=a.wave, guesses=g)
            t = time.time()
            tokens, tsc, first = e.turn(ids, a.new, stops[:4])
            d = np.diff(tsc) & 0xFFFFFFFF
            speed = engine.CLOCK * len(d) / max(1, int(d.sum()))
            r = dict(text=name, prompt=len(ids), tokens=len(tokens), guesses=g, fed=e.guesses[0], right=e.guesses[1], prompt_tokens_per_s=round(engine.CLOCK * len(ids) / max(1, first)), tokens_per_s=round(speed, 1), seconds=round(time.time() - t, 2))
            if name in out and out[name]["generated"] != tokens: r["differs_from_plain_at"] = next(i for i, (x, y) in enumerate(zip(tokens, out[name]["generated"] + [None])) if x != y)
            out.setdefault(name, dict(prompt=ids, generated=tokens))
            rows.append(r); log(json.dumps(r))
            Path(a.out).write_text(json.dumps(out) + "\n")
finally: dev.stop()
Path(a.out).with_suffix(".speeds.json").write_text(json.dumps(rows, indent=1) + "\n")
print(json.dumps(rows))
