#!/usr/bin/env python3
"""The whole model on a CS-3: greedy generation on harmony prompts given as token ids (the ALCF node has no tokenizer).

    framework/tools/alcf_job.py adds --mode hw --artifact:
    run_wafer.py --dir hw/gptoss20b --model MODEL --prompts DIR_OF_TRANSCRIPTS --new 500 --out tokens.json

DIR holds the transcripts of experiments/E1-numerics (prompt ids and the official BF16 chain's greedy ids). The wafer's tokens
are compared with those for information only: the gate is against the exact model on the wafer's own tokens
(tests/gate.py on a machine with torch). Cycles come from the driver's TSC stamps.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gptoss20b.config import GPTOSS20B as C                    # noqa: E402
from models.gptoss20b.gen.wafer import plan_from_json                # noqa: E402
from models.gptoss20b.host.device import Device, Engine, log         # noqa: E402
from models.gptoss20b.ref.checkpoint import Checkpoint               # noqa: E402
from models.gptoss20b.tests.make_inputs import load_blocks           # noqa: E402

CLOCK = 749e6                                                        # TSC ticks per second (cerebras-wse3-probes FINDINGS.md)
p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--model", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--only", nargs="*")
p.add_argument("--new", type=int, default=500)
p.add_argument("--out", default="tokens.json")
p.add_argument("--stamps", help="write region 0's and 3's stage time stamps after each prompt to this npz")
p.add_argument("--mode", default="hw")
p.add_argument("--artifact")
a = p.parse_args()
wafer = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
ck = Checkpoint(a.model)
first = [sum(b.count("m") for b in wafer.args["blocks"][:k]) for k in range(4)]
dev = Device(a.artifact, a.mode)
res, stamps = {}, {}
try:
    e = Engine(dev, wafer, lambda k: load_blocks(ck, wafer.args["blocks"][k], first[k], wafer.args["W"], wafer.args["H"]))
    e.load()
    log("model loaded")
    for f in sorted(Path(a.prompts).glob("*.json")):
        if a.only and f.stem not in a.only:
            continue
        tr = json.loads(f.read_text())
        e.new_conversation()
        toks, tsc, _ = e.turn(tr["prompt"], a.new, C.eos, poll_s=0.02)
        step = np.diff(tsc) & 0xFFFFFFFF
        r = res[f.stem] = dict(prompt=tr["prompt"], generated=toks, stopped=toks[-1] in C.eos)
        if "generated" in tr:
            r["equal_to_official_until"] = next((i for i, (x, y) in enumerate(zip(toks, tr["generated"])) if x != y), min(len(toks), len(tr["generated"])))
        if len(step):
            r["cycles_per_token"] = dict(median=float(np.median(step)), first=int(step[0]), last=int(step[-1]), largest=int(step.max()))
            r["tokens_per_s"] = round(CLOCK / float(np.mean(step)), 1)
        r["guesses"] = dict(fed=e.guesses[0], right=e.guesses[1])
        r["prompt_parts"] = [dict(tokens=n, cycles=c, tokens_per_s=round(CLOCK * n / c, 1)) for n, c in e.parts]
        log(f"{f.stem}: {len(tr['prompt'])} + {len(toks)} tokens, {r.get('tokens_per_s')} tok/s, prompt "
            f"{CLOCK * len(tr['prompt']) / sum(c for _, c in e.parts):.0f} tok/s, equal to the official chain for "
            f"{r.get('equal_to_official_until', '-')} tokens, first ids {toks[:8]}")
        r["overflows"] = e.overflows()
        Path(a.out).write_text(json.dumps(res) + "\n")
        if a.stamps:
            stamps.update({f"{f.stem}.{k}.{role}": v for k in (0, 3) for role, v in e.regions[k].stage_stamps().items()})
            np.savez_compressed(a.stamps, **stamps)
finally:
    dev.stop()
print(json.dumps({k: {x: y for x, y in v.items() if x not in ("prompt", "generated")} for k, v in res.items()}, indent=1))
