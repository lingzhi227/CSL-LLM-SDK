#!/usr/bin/env cs_python
"""The vocabulary strip alone in a closed loop (gen/strip.py alone, csl/stub.csl): turns of tokens, with and without guesses, against the twin.

    cs_python models/gemma4/tests/test_strip.py --dir build/strip --new 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.strip import SCALE, alone                  # noqa: E402
from models.gemma4.host.device import Device, Strip, log          # noqa: E402
from models.gemma4.ref import strip_engine as ref                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--new", type=int, default=20); p.add_argument("--threads", type=int, default=8); p.add_argument("--vocab", type=int, default=0); p.add_argument("--wait", type=float, default=400, help="seconds a turn may take")
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
plan = alone(j["H"], j["nt"], j["height"], tuple(int(v) for v in j["look"].split(":")) if j["look"] else None, j["model"])
HID, V = 16 * plan.H, a.vocab or plan.tokens - 5
rng = np.random.default_rng(5)
table = rng.normal(0, 0.02, (plan.tokens, HID)).astype(np.float16)
table[V:] = table[0]
wn = rng.normal(0, 1, HID).astype(np.float32)
F = np.float32


def twin(tokens, n):
    """tokens so far -> the next n"""
    out = []
    t = tokens[-1]
    while len(out) < n: t = ref.next_token(plan, table, ref.head_input(ref.embed(table, t, SCALE), wn)); out.append(int(t))
    return out


def state():
    """Who has done what: the time stamps of the PEs' last step"""
    U = np.uint32
    t = dev.get("stats", plan.x0, 0, plan.TC, plan.height, 8, U)
    for k, n in enumerate(("head packet in", "products done", "id in")): print(n, "last at TSC", int(t[:, :, k].min()), "..", int(t[:, :, k].max()))
    for k, n in ((4, "head packets"), (5, "logits out"), (6, "ids"), (7, "embeddings")): print(n, t[:, :, k].tolist())
    q = [dev.get("stats", plan.XP, y0, 1, n, 8, U)[:, 0] for y0, n in ((0, plan.yd), (plan.yd + 1, plan.height - 1 - plan.yd))]
    for k, n in ((4, "logits in"), (5, "sent")): print(n, [v[:, k].tolist() for v in q])
    if plan.look: print("lookup tokens", dev.get("look", plan.XL, plan.yd, 1, plan.look[0], min(plan.look[1], 12), U)[:, 0].tolist())
    try: dev.stop()
    except Exception as e: print("stop:", e)                          # pylint: disable=broad-except
    from cerebras.sdk.debug.debug_util import debug_util              # pylint: disable=import-error,no-name-in-module
    u = debug_util(str(d / "out"))
    for v, ty in (("running", "u2"), ("id_busy", "u2"), ("halves", "u2"), ("stale", "u4"), ("fed", "u4"), ("asked", "u2"), ("have_answer", "u2"), ("from_n", "u4"), ("from_s", "u4"), ("answer", "u4"), ("word4", "u4")):
        try: print("driver", v, np.ravel(u.get_symbol(plan.XP + 4, plan.yd + 1, v, np.dtype(ty))).tolist())
        except Exception as e: print("driver", v, str(e)[:80])        # pylint: disable=broad-except
    sys.stdout.flush(); import os; os._exit(1)
    print("stubs' h", [dev.get("h", 0, y, 1, 1, 17)[0, 0, :2].tolist() for y in plan.first[1]], flush=True)


dev = Device(d / "out", "sim", a.threads)
ok = True
res = []
try:
    s = Strip(dev, plan)
    s.load(lambda lo, hi: table[lo:hi])
    for i, y in enumerate(plan.first[1]): dev.put("wn", wn[16 * i:16 * i + 16], 0, y, 1, 1)
    dev.launch("f_init", 0)
    log("loaded")
    pos = 0
    for prompt, guesses, stops in (([3, 1, 4, 1, 5], 0, ()), ([9, 2, 6], 0, ()), ([7], 6, ()), ([11, 12], 6, "last")):
        want = twin(prompt, a.new)
        if stops == "last": stops = (want[a.new // 2],); want = want[:want.index(stops[0]) + 1]
        s.start_turn(prompt, a.new, stops, guesses)
        t0 = time.time()
        while not (c := s.counters())[2]:
            if time.time() - t0 > a.wait: log(f"no end: counters {c.tolist()}"); state(); sys.exit(1)
            time.sleep(0.05)
        got = s.read_log(int(c[1]))
        tag = int(dev.get("h", 0, plan.first[1][plan.tag_i], 1, 1, 17, np.uint32)[0, 0, 16])
        same = [int(v) for v in got[:, 0]] == want
        fed = len(prompt) + len(want) - 1
        ok &= same and tag >= pos + fed - 1 and (guesses > 0 or tag == pos + fed - 1) and int(c[6]) == pos
        dt = np.diff(got[:, 1].astype(np.int64))
        res.append(dict(prompt=len(prompt), guesses=guesses, tokens=len(want), same=same, last_tag=tag, fed_guesses=int(c[4]), right=int(c[5]), cycles_per_token=int(np.median(dt)) if len(dt) else 0, position=int(c[6])))
        log(json.dumps(res[-1]))
        if not same: log(f"got {got[:, 0].tolist()}\nwant {want}")
        pos += fed
finally: dev.stop()
print(json.dumps(dict(exact=bool(ok), turns=res), indent=1))
sys.exit(not ok)
