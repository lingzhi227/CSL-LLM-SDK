#!/usr/bin/env python3
"""The drafter's array alone, at full size, with the real drafter on real steps: chains of five guesses against the reference, and the time line of a step. For the CS-3.

    python3 models/gemma4/gen/drafter.py --cols 64 --rows 128 --lanes 44 --west 20 --slots 16:16 --model CS3 --out hw/drafter
    run_drafter.py --dir hw/drafter --drafter drafter.npz --chains chains.npz --mode hw --artifact A          (chains.npz: tests/check_drafter.py --export)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.drafter import BITS, plan_from_json               # noqa: E402
from models.gemma4.host.device import Device, log                        # noqa: E402
from models.gemma4.host.drafter import SHAPE as S, DrafterArray, Packed  # noqa: E402

p = argparse.ArgumentParser()
for k in ("dir", "drafter", "chains"): p.add_argument("--" + k, required=True)
p.add_argument("--chains-run", type=int, default=0, help="only so many of them"); p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--threads", type=int, default=8); p.add_argument("--out", default="drafter.json")
a = p.parse_args()
plan = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
assert (plan.cols, plan.rows, plan.lanes) == (S.COLS, S.ROWS, S.LANES)
U32, F16 = np.uint32, np.float16
z, w = np.load(a.chains), Packed(a.drafter)
head = lambda lo, hi: (lambda c, s: c.astype(np.float32) * np.repeat(s, 32, 1))(*w.own(lo, hi))
table = np.concatenate([head(k, min(k + 32768, len(w.own_steps))) for k in range(0, len(w.own_steps), 32768)])
xs, cy = plan.RW, plan.cell_y                                            # stubs (gen/drafter.py, alone)
stub = dict(id=(xs, plan.yx + 1), e=(xs, 1), h=(xs, 1 + cy[S.ROWS - S.LANES]))
lanes = lambda v: np.ascontiguousarray(v.reshape(S.LANES, 64).astype(F16)).view(U32)
rel = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2)) / np.sqrt(np.mean(np.square(v))))
dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, a.threads)
res, n_h, bad = [], 0, 0


def feed(**d):
    for k, (x, y) in stub.items():
        n = S.LANES if k in "eh" else 1
        dev.put("sn", np.full((n, 1), k in d, U32), x, y, 1, n)
        if k in d: dev.put("sx", d[k].reshape(n, -1), x, y, 1, n)
    dev.launch("f_init", 5)


def times(name):
    """The PEs' own time stamps of the last step (their clocks differ): all of them to a file, and the length of the step"""
    np.savez(Path(a.out).with_name(name + ".npz"), cells=arr.get_cells("stats", 110, U32), relays=arr.get_relays("stats", 28, U32), hidden=arr.get_hidden("stats", 36, U32))
    r = arr.get_relays("stats", 28, U32).astype(np.int64)
    c = int(np.median(r[:, 27] - r[:, 0] & 0xFFFFFFFF)); log(f"{name}: {c} cycles from the first sums to the last"); return c


def step(k, i):
    global n_h                                                           # pylint: disable=global-statement
    pos, d = int(z[f"pos{k}"]), dict(e=lanes(z[f"e{k}{i}"]))
    which = n_h % 8
    if i == 0: d["h"] = lanes(z[f"h{k}"]).reshape(S.LANES, -1)[::-1]; n_h += 1
    feed(id=np.array([1 << BITS["draft"] | (i == 0) << BITS["start"] | which << BITS["which"] | 1, pos if i == 0 else pos + i], U32), **d)
    dev.launch("f_run")


try:
    arr = DrafterArray(dev, plan, S, at=(0, 1))
    arr.load(w)
    dev.launch("f_init", 0)
    log("drafter loaded")
    for k in range(a.chains_run or sum(f.startswith("pos") for f in z)):
        pos, got = int(z[f"pos{k}"]), []
        kv = {f: tuple(z[f"{c}{int(f)}{k}"] for c in "KV") for f in (False, True)}
        arr.put_kv(kv, pos, pos - len(kv[False][0]))
        for i in range(len(z[f"guesses{k}"])):
            step(k, i)
            x = arr.get_hidden("dbg", 9 * 16).reshape(S.COLS, 9, 16).transpose(1, 0, 2).reshape(9, -1)
            y = dev.get("sv", *stub["h"], 1, S.LANES, 32, F16)[::-1].reshape(S.LANES, 64)[:, :24].astype(np.float32).ravel()[:S.D]
            g = int((table @ y).argmax()); got.append(g)
            errs = [rel(x[r], z[f"x{k}{i}"][r]) for r in range(9)]
            res.append(dict(position=pos, step=i, errors=errs, guess=g, reference=int(z[f"guesses{k}"][i])))
            log(json.dumps({**res[-1], "errors": [round(v, 4) for v in errs]}))
        same = got == z[f"guesses{k}"].tolist(); bad += not same
        log(f"chain at {pos}: {got}, {'the reference' if same else 'NOT the reference ' + str(z[f'guesses{k}'].tolist())}")
    t = [times("times")]
    arr.controls(unpack=False)                                           # what the unpacking of the weights costs: steps that skip it (their numbers mean nothing)
    for i in range(3): step(0, i)
    t.append(times("times_no_unpacking"))
finally:
    dev.stop()
Path(a.out).write_text(json.dumps(dict(steps=res, cycles=t)) + "\n")
print("PASS" if not bad else f"{bad} chains differ")
