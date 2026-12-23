#!/usr/bin/env python3
"""The whole model on a CS-3: greedy generation on prompts given as token ids (the ALCF node has no tokenizer).

    framework/tools/alcf_job.py adds --mode hw --artifact:
    run_wafer.py --dir hw/deepseek_v2_lite --packed PACKED --prompts DIR_OF_TRANSCRIPTS --new 500 --out tokens.json
    run_wafer.py --dir hw/deepseek_v2_lite --packed PACKED --prompts models/deepseek_v2_lite/evidence/wafer-hw-006/tokens.json --new 700 --out tokens.json

PACKED: the weights in the wafer's layout (host/packed.py). --prompts: a directory of transcripts of experiments/E1-numerics (prompt ids and the exact model's greedy ids),
or the tokens.json of an earlier run, whose prompts are read again. No prompt stops the run before a CS-3 is asked for. The wafer's tokens
are compared with the transcripts' for information only: the gate is against the exact model on the wafer's own tokens
(tests/gate.py on a machine with torch). Cycles come from the driver's TSC stamps. Every prompt is decoded twice from the same state: plainly, and
with the lookup column's guesses; the tokens must be the same.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.config import DSV2LITE as C                    # noqa: E402
from models.deepseek_v2_lite.gen.wafer import plan_from_json                # noqa: E402
from models.deepseek_v2_lite.host.device import Device, Engine, Stall, log         # noqa: E402
from models.deepseek_v2_lite.host import score_bias                         # noqa: E402
from models.deepseek_v2_lite.host import packed                              # noqa: E402

CLOCK = 749e6                                                        # TSC ticks per second (cerebras-wse3-probes FINDINGS.md)
p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--packed", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--only", nargs="*")
p.add_argument("--new", type=int, default=500)
p.add_argument("--out", default="tokens.json")
p.add_argument("--stamps", help="write region 0's and 3's stage time stamps after each prompt to this npz")
p.add_argument("--calibrate", help="first measure the heads' score ranges on all prompts, set the biases (host/score_bias.py) and write them to this file")
p.add_argument("--mode", default="hw")
p.add_argument("--artifact")
a = p.parse_args()


def transcripts(where):
    """[(name, {prompt[, generated]})] in name order: the *.json transcripts of a directory, or the prompts of an earlier run's tokens.json."""
    w = Path(where)
    if w.is_file():
        return sorted((k, dict(prompt=v["prompt"])) for k, v in json.loads(w.read_text()).items())
    return [(f.stem, json.loads(f.read_text())) for f in sorted(w.glob("*.json"))]


prompts = [(n, tr) for n, tr in transcripts(a.prompts) if not a.only or n in a.only]
if not prompts:
    sys.exit(f"no prompts in {a.prompts}" + (f" named {a.only}" if a.only else ""))
log(f"{len(prompts)} prompts: " + ", ".join(f"{n} ({len(tr['prompt'])} tokens)" for n, tr in prompts))
wafer = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
weights = packed.Packed(a.packed, wafer)
dev = Device(a.artifact, a.mode)
res, stamps, seen = {}, {}, {}
try:
    e = Engine(dev, wafer, weights.region)
    e.load()
    log("model loaded")
    if a.calibrate:
        texts = [(n, tr["prompt"]) for n, tr in prompts]
        texts = [(n, t[:-1]) for n, t in sorted(texts, key=lambda x: -len(x[1]))]
        np.savez_compressed(Path(a.calibrate).with_name("early_scores.npz"), **score_bias.early(e, texts))
        log("scores of the first positions recorded")
        c = score_bias.calibrate(e, texts, log)
        score_bias.save(Path(a.calibrate), c)
        e.put_bias(c["bias"])
        log(f"biases set: {np.min(c['bias'])} .. {np.max(c['bias'])}")
    for name, tr in prompts:
        e.new_conversation()
        e.parts = []
        e.feed(tr["prompt"][:-1])                                    # the prompt is read once; both ways of decoding start from it
        e.checkpoint()
        r = res[name] = dict(prompt=tr["prompt"], prompt_parts=[dict(tokens=n, cycles=c, tokens_per_s=round(CLOCK * n / c, 1)) for n, c in e.parts])
        prompt_s = sum(c for _, c in e.parts) / CLOCK
        r["overflows_prompt"] = e.overflows()
        seen[name] = e.seen(clear=True)
        for mode, g in (("plain", 0), ("guesses", 3)):
            e.driver.max_guesses = g
            toks, tsc, _ = e.turn(tr["prompt"][-1:], a.new, C.eos, poll_s=0.02)
            step = np.diff(tsc) & 0xFFFFFFFF
            d = r[mode] = dict(generated=toks, stopped=toks[-1] in C.eos, guesses=dict(fed=e.guesses[0], right=e.guesses[1]))
            if len(step):
                d["cycles_per_token"] = dict(median=float(np.median(step)), first=int(step[0]), last=int(step[-1]), largest=int(step.max()))
                d["tokens_per_s"] = round(CLOCK / float(np.mean(step)), 1)
            if mode == "plain":
                r["generated"] = toks                                # what the gate judges
                if "generated" in tr:
                    r["equal_to_golden_until"] = next((i for i, (x, y) in enumerate(zip(toks, tr["generated"])) if x != y), min(len(toks), len(tr["generated"])))
                e.restore()
        r["guessed_tokens_equal_plain"] = r["plain"]["generated"] == r["guesses"]["generated"]
        r["overflows"] = e.overflows()
        log(f"{name}: {len(tr['prompt'])} + {len(r['generated'])} tokens, plain {r['plain'].get('tokens_per_s')} tok/s, with guesses {r['guesses'].get('tokens_per_s')} "
            f"({e.guesses[1]} of {e.guesses[0]} right, same tokens: {r['guessed_tokens_equal_plain']}), prompt {len(tr['prompt']) / prompt_s if prompt_s else 0:.0f} tok/s, equal to the exact "
            f"model for {r.get('equal_to_golden_until', '-')} tokens, overflows {r['overflows']}, first ids {r['generated'][:8]}")
        Path(a.out).write_text(json.dumps(res) + "\n")
        np.savez_compressed(Path(a.out).with_name("seen.npz"), **seen)       # per prompt [layer, 2, head]: least and largest log2 of l while it was read, bias included
        if a.stamps:
            stamps.update({f"{name}.{k}.{role}": v for k in (0, 3) for role, v in e.regions[k].stage_stamps().items()})
            np.savez_compressed(a.stamps, **stamps)
except Stall as x:
    log(f"FATAL stall: {x}")
    e.save_state(Path(a.out).resolve().parent / "stall")
    raise
finally:
    dev.stop()
short = lambda v: {x: ({p: q for p, q in y.items() if p != "generated"} if isinstance(y, dict) else y) for x, y in v.items() if x not in ("prompt", "generated")}
print(json.dumps({k: short(v) for k, v in res.items()}, indent=1))
