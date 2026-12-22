#!/usr/bin/env cs_python
"""Four-region wafer in the closed loop, simulator (small shapes): tokens against the emulator, cycles per token.

    cs_python models/deepseek_v2_lite/tests/test_wafer.py --dir build/ring --inputs build/in-ring.pkl --prompt 5,17,300,3,9 --new 8
The prompt runs through the regions as a pipeline: the driver sends the next prompt token as soon as region 0 is free.
Cases (--cases): plain     two conversations, each from position 0
                 parts     the prompt in parts of 2 tokens
                 back      remember the position before the last prompt token; two answers from there, then another continuation
                 right     every guess is right (the lookup column's memory is overwritten with the answer)
                 wrong     every third guess is wrong
                 modes     as tests/run_wafer.py: from one checkpoint without guesses, with guesses (right ones are planted), without again
The tokens must be the emulator's in every case; the guesses only change the speed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.gen.wafer import plan_from_json                # noqa: E402
from models.deepseek_v2_lite.host.device import Device, Engine, log         # noqa: E402
from models.deepseek_v2_lite.ref import region_engine as ref             # noqa: E402
from models.deepseek_v2_lite.tests import make_inputs                   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--inputs", required=True)
p.add_argument("--prompt", default="5,17,300,3,9")
p.add_argument("--new", type=int, default=8)
p.add_argument("--cases", default="plain")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--poll", type=float, default=1.0, help="seconds between polls")
p.add_argument("--trace", action="store_true")
a = p.parse_args()
d = Path(a.dir)
wafer = plan_from_json(json.loads((d / "plan.json").read_text()))
blocks = make_inputs.read(a.inputs)
V = blocks[0][0].w.shape[0]
dev = Device(d / "out", "sim", a.threads, a.trace)
res = dict(blocks=wafer.args["blocks"], turns=[])


def want(prompt):
    k = tuple(prompt)
    if k not in memo:
        memo[k] = ref.generate(wafer.regions, blocks, list(prompt), a.new)[0]
    return memo[k]


def run(case, prompt, fed=0, plant=None):
    """One turn whose first `fed` prompt tokens are in already."""
    if plant is not None:                                            # positions 0 .. of the lookup column
        L = wafer.look
        assert len(plant) <= L.size and len(prompt) > len(plant)
        words = np.zeros(L.size + 3, np.uint32)
        words[2:2 + len(plant)] = plant
        e.driver.put("look", words, wafer.regions[0].look_x, wafer.regions[0].YC, 1, 1)
    got, tsc, _ = e.turn(prompt[fed:], a.new, poll_s=a.poll, trace=True)
    rec = dict(case=case, prompt=prompt, device=got, emulator=want(prompt), guesses=e.guesses,
               cycles_per_token=[int(v) for v in np.diff(tsc) & 0xFFFFFFFF], prompt_parts=e.parts)
    log(json.dumps(rec))
    res["turns"].append(rec)


memo = {}
P0 = [int(v) % V for v in a.prompt.split(",")]
P1 = [(v + 7) % V for v in P0]
try:
    e = Engine(dev, wafer, blocks)
    e.load()
    for case in a.cases.split(","):
        e.new_conversation()
        if case == "plain":
            run(case, P0)
            e.new_conversation()
            run(case, P1)
        elif case == "parts":
            part, e.part = e.part, 2
            run(case, P0)
            e.part = part
        elif case == "back":
            e.feed(P1[:-1])
            e.checkpoint()
            run(case, P1, len(P1) - 1)
            e.restore()
            run(case, P1, len(P1) - 1)
            e.restore()
            run(case, P1[:-1] + P0[:2], len(P1) - 1)
        elif case == "modes":
            long = (P0 + P1) * 2
            plant = [long[-1], *want(long)[:-1]]
            e.feed(long[:-1])
            e.checkpoint()
            most = e.driver.max_guesses
            for k, g in enumerate((0, most, 0)):
                e.driver.max_guesses = g
                run(f"{case}, {g} guesses at most", long, len(long) - 1, plant)
                if g == 0 and e.guesses[0]:
                    res["fed_without_leave"] = e.guesses
                if k < 2:
                    e.restore()
            e.driver.max_guesses = most
        else:
            long = (P0 + P1) * 2                                      # room for the planted answer before its last token
            G = want(long)
            e.feed(long[:-1])
            plant = [long[-1], *G[:-1]]
            if case == "wrong":
                plant = [(v + 1) % V if i % 3 == 2 else v for i, v in enumerate(plant)]
            run(case, long, len(long) - 1, plant)
finally:
    dev.stop()
res["exact"] = all(t["device"] == t["emulator"] for t in res["turns"]) and "fed_without_leave" not in res
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
